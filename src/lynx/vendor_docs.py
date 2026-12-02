"""The docs of the code a source calls from outside, tied to the lines that
call it.

A webdoc or PDF source keeps its pages as markdown (`<storage>/<name>/
_dump/*.md`, the page's URL in its header). Each page is read once for the
API names it describes: its URL's last part (`ScriptReference/Physics.
Raycast.html`, `api/system.io.file.readalltext`, `#os.walk`), its headings,
and a dotted name opening a line of it. A page that says, near its top, that
what it describes is obsolete or deprecated is marked so, with the line that
says it.

The code side reads the dotted references a line makes (`Physics.Raycast(`,
`File.ReadAllText(`, `requests.get(`, `Camera.main`): the last two parts,
in any case, name an API, and when the docs have a page for it the line is
tied to that page. A call on a variable (`rb.AddForce(`) names no type; its
member is tied only when one page alone describes a member of that name,
and says so.

What uses it: the file hook names the docs of what a file calls and the
calls its vendor's docs call deprecated, describe_symbol does the same for
a symbol, and doc_drift lists every deprecated use in the source.
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

_DEPRECATED = re.compile(r"\b(obsolete|deprecated)\b", re.I)
# The page's own API said deprecated: a note that starts with the word, an
# attribute in its signature, or "<this> is deprecated" with no other API
# named before it. "Replaces the deprecated X" and "unlike the obsolete X"
# speak of another API; "the parameter p is deprecated", of a parameter.
_STARTS_DEPRECATED = re.compile(r"^[\W_]*(?:note|warning|caution|important)?[\W_]*(?:deprecated|obsolete)\b", re.I)
_ATTRIBUTE = re.compile(r"\[(?:System\.)?Obsolete\b|@[Dd]eprecated\b|\bObsoleteAttribute\b")
_IS_DEPRECATED = re.compile(r"\b(?:is|are|was|were|has been|have been|now|became|becomes|marked)\s+(?:now\s+)?"
                            r"(?:as\s+)?(?:deprecated|obsolete)\b", re.I)
# A note that deprecates a whole module or package, whatever it describes.
_WHOLE = re.compile(r"\b(?:module|package|library|namespace)\s+(?:is|are|has been|was)\s+(?:now\s+)?"
                    r"(?:deprecated|obsolete)\b", re.I)
_OTHER_API = re.compile(r"\b(?:replaces?|replaced|instead of|unlike|rather than|in place of|supersedes?|successor)\b"
                        r"|\bparameters?\b|\barguments?\b|\boverloads?\b", re.I)
_MANY_NAMES = 5        # a page of more APIs (a module's page) is not deprecated as a whole
_HEAD_CHARS = 1500
_REF = re.compile(r"(?<![\w.$])([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*){1,4})")
_COMMENT = ("//", "#", "/*", "*", "--", ";")
_SKIP_HEADS = {"self", "this", "base", "super", "cls", "me", "it"}
_CACHE: dict = {}


def _keys(name: str) -> list:
    """The lookup keys of a dotted API name: its last two and last three
    parts, lower case (a namespace written or not)."""
    parts = [p for p in name.split(".") if p]
    out = []
    for k in (2, 3):
        if len(parts) >= k:
            out.append(".".join(parts[-k:]).lower())
    return out


def _names_on_page(url: str, text: str) -> set:
    names = set()
    path = (url or "").split("?", 1)[0]
    frag = path.split("#", 1)[1] if "#" in path else ""
    last = path.split("#", 1)[0].rstrip("/").rsplit("/", 1)[-1]
    last = re.sub(r"\.(html?|aspx|php|md)$", "", last, flags=re.I)
    for cand in (last, frag):
        if cand.count(".") >= 1 and re.fullmatch(r"[\w.\-]+", cand):
            names.add(cand.replace("-", "_"))
    # MDN and others: `.../Document/querySelector`, a type then its member.
    segs = path.split("#", 1)[0].rstrip("/").split("/")
    if len(segs) >= 2 and re.fullmatch(r"[A-Z]\w*", segs[-2]) and re.fullmatch(r"[A-Za-z_]\w*", segs[-1]):
        names.add(f"{segs[-2]}.{segs[-1]}")
    for line in text.splitlines()[:400]:
        s = line.strip()
        m = re.match(r"^#+\s*([A-Za-z_]\w*):\s*([A-Za-z_]\w*)\b", s)  # "# Document: querySelector() method"
        if m:
            names.add(f"{m.group(1)}.{m.group(2)}")
        if s.startswith("#"):
            for m in re.finditer(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+", s):
                names.add(m.group(0))
        else:
            m = re.match(r"^`?([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)\s*\(", s)
            if m:
                names.add(m.group(1))
    return names


def _deprecation(top: str, names: list, title: str) -> tuple:
    """(the page's API is deprecated, the note that says so, only some of
    its forms are) from the start of a page."""
    own = {w.lower() for n in names for w in n.split(".")} | {w.lower() for w in re.findall(r"\w+", title or "")}
    leaves = {n.split(".")[-1].lower() for n in names}  # the page's own APIs, not their namespaces
    partly_note = ""
    for m in _DEPRECATED.finditer(top):
        line_start = top.rfind("\n", 0, m.start()) + 1
        line_end = top.find("\n", m.end())
        line = top[line_start:line_end if line_end != -1 else None]
        note = " ".join(line.split())[:200]
        cut = max(line.rfind(". ", 0, m.start() - line_start), -1) + 1
        stop = line.find(". ", m.end() - line_start)
        sentence = line[cut:stop + 1 if stop != -1 else None]
        if re.search(r"\boverloads?\b|\bsignatures?\b|\bsome of\b", sentence, re.I):
            # "These overloads are obsolete": some of its forms, not the API; a
            # use may be one of the forms that stay.
            partly_note = partly_note or note
            continue
        if _ATTRIBUTE.search(line) or _STARTS_DEPRECATED.match(sentence):
            return True, note, False
        said = _IS_DEPRECATED.search(sentence)
        if not said:
            continue
        before = sentence[:said.start()]
        if _OTHER_API.search(before):
            continue
        others = [m2 for m2 in re.finditer(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+|\b[A-Z][a-z]+[A-Z]\w*", before)
                  if m2.group().split(".")[-1].lower() not in own]
        rest = before
        for o in reversed(others):  # the page's own name, apart from the others'
            rest = rest[:o.start()] + " " + rest[o.end():]
        named = {w.lower() for w in re.findall(r"\w+", rest)} & leaves
        if others and not named:
            continue  # "Object.FindObjectOfType is deprecated" on another API's page
        return True, note, False  # "WebRequest, ... and WebClient are obsolete" on WebClient's page
    return False, partly_note, bool(partly_note)


def read_pages(dump_dir: Path) -> list:
    """The pages of one docs source: url, title, the API names it describes,
    and the line that calls it deprecated, if any."""
    out = []
    for p in sorted(Path(dump_dir).glob("**/*.md")):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        url = ""
        body = text
        if text.startswith("---"):
            head, _, body = text[3:].partition("\n---")
            m = re.search(r"^url:\s*(\S+)", head, re.M)
            url = m.group(1) if m else ""
        title = next((ln.lstrip("# ").strip() for ln in body.splitlines() if ln.strip().startswith("#")), "")
        names = sorted(_names_on_page(url, body))
        dep, note, partly = _deprecation(body[:_HEAD_CHARS], names, title)
        if dep and len(names) > _MANY_NAMES and not _WHOLE.search(note):
            dep, partly = False, True  # one function of a module's page, not the page
        out.append({"url": url, "file": str(p), "title": title or p.stem, "names": names,
                    "deprecated": dep, "partly": partly, "note": note})
    return out


class Index:
    """API name -> the pages that describe it, over every docs dump given."""

    def __init__(self, pages: list):
        self.pages = pages
        self.by_key: dict = defaultdict(list)
        self.by_member: dict = defaultdict(set)
        for i, page in enumerate(pages):
            for name in page["names"]:
                for k in _keys(name):
                    if i not in self.by_key[k]:
                        self.by_key[k].append(i)
                if "." in name:
                    # member, as written -> the Type.member keys that have it
                    self.by_member[name.rsplit(".", 1)[-1]].add(".".join(name.split(".")[-2:]).lower())

    def __bool__(self) -> bool:
        return bool(self.pages)

    def lookup(self, ref: str) -> tuple:
        """(pages, how) for a dotted reference of the code: by its type and
        member, or by its member alone when one API of the docs has it."""
        for k in reversed(_keys(ref)):
            if k in self.by_key:
                return [self.pages[i] for i in self.by_key[k]], "name"
        # A call on a variable (`rb.AddForce`) names no type: its member, as
        # written, when one API of the docs has it. A capitalized head is a
        # type, and another type's member of the same name is not this one.
        head, member = ref.split(".", 1)[0], ref.rsplit(".", 1)[-1]
        if not head[:1].islower():
            return [], None
        owners = self.by_member.get(member) or set()
        if len(owners) == 1 and len(member) >= 5:
            k = next(iter(owners))
            return [self.pages[i] for i in self.by_key.get(k, ())], "member"
        return [], None


def dump_dirs(storage_root) -> list:
    """The `_dump` folders of the docs sources kept under a storage root."""
    root = Path(storage_root)
    if not root.is_dir():
        return []
    return sorted(d for d in root.glob("*/_dump") if d.is_dir())


def index_for(dirs: Iterable) -> Index:
    """The index of some dump folders, read again only when one changed."""
    dirs = [Path(d) for d in dirs]
    stamp = []
    for d in dirs:
        try:
            files = list(d.glob("**/*.md"))
            stamp.append((str(d), len(files), max((f.stat().st_mtime for f in files), default=0)))
        except OSError:
            stamp.append((str(d), 0, 0))
    key = tuple(stamp)
    got = _CACHE.get(key)
    if got is None:
        pages = []
        for d in dirs:
            pages += read_pages(d)
        got = _CACHE[key] = Index(pages)
        if len(_CACHE) > 8:
            _CACHE.pop(next(iter(_CACHE)))
    return got


def refs_in(text: str, first: int = 1, last: Optional[int] = None) -> list:
    """(line, dotted reference) of the lines of a text from `first` to
    `last`, comment lines and string literals left out, `self.x` too."""
    out = []
    for i, line in enumerate(text.splitlines(), 1):
        if i < first or (last is not None and i > last):
            continue
        s = line.strip()
        if not s or s.startswith(_COMMENT):
            continue
        code = re.sub(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'", '""', line)
        code = re.sub(r"//.*$|(?<=\s)#.*$", "", code)  # a comment at the end of the line
        # C++ and Rust `::`, C++ and PHP `->`, PHP's `$name`: as dots and names.
        code = re.sub(r"\$(?=[A-Za-z_])", "", code.replace("::", ".").replace("->", "."))
        for m in _REF.finditer(code):
            ref = m.group(1)
            if ref.split(".", 1)[0] in _SKIP_HEADS:
                continue
            out.append((i, ref))
    return out


def links(text: str, index: Index, first: int = 1, last: Optional[int] = None) -> list:
    """The docs pages the references of some lines are tied to: one entry
    per API, with the lines that use it."""
    if not index:
        return []
    found: dict = {}
    for line, ref in refs_in(text, first, last):
        pages, how = index.lookup(ref)
        if not pages:
            continue
        page = sorted(pages, key=lambda p: (not p["deprecated"], len(p["names"]), p["url"]))[0]
        api = ref if how == "name" else ref.rsplit(".", 1)[-1]
        key = (page["url"] or page["file"], api.rsplit(".", 1)[-1].lower(), how)  # a guess stays apart
        got = found.setdefault(key, {"api": api, "url": page["url"], "title": page["title"],
                                     "deprecated": page["deprecated"], "note": page["note"], "how": how,
                                     "lines": []})
        if line not in got["lines"]:
            got["lines"].append(line)
    return sorted(found.values(), key=lambda x: (not x["deprecated"], -len(x["lines"]), x["api"]))


def deprecated_uses(root: str, rels: Iterable, index: Index, limit: int = 200) -> list:
    """Every use, in the files given, of an API its docs call deprecated."""
    out = []
    if not index or not any(p["deprecated"] for p in index.pages):
        return out
    for rel in rels:
        try:
            text = Path(root, rel).read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for link in links(text, index):
            # A use tied by its member's name alone is a guess: no claim of drift on it.
            if link["deprecated"] and link["how"] == "name":
                out.append({"file": rel, "line": link["lines"][0], "uses": len(link["lines"]), "api": link["api"],
                            "url": link["url"], "note": link["note"]})
                if len(out) >= limit:
                    return out
    return out


def line_for(found: list, limit: int = 4) -> list:
    """The file hook's lines: the docs of what it calls, and what of it the
    docs call deprecated."""
    out = []
    dep = [x for x in found if x["deprecated"]]
    if dep:
        out.append("Deprecated by its vendor's docs: " + "; ".join(
            f"{x['api']} (line {x['lines'][0]}): {x['note'] or x['title']}" + (f" {x['url']}" if x["url"] else "")
            for x in dep[:limit]) + ".")
    rest = [x for x in found if not x["deprecated"]][:limit]
    if rest:
        out.append("Docs for what it calls: " + ", ".join(
            f"{x['api']} {x['url'] or x['title']}" + (" (by member name)" if x["how"] == "member" else "")
            for x in rest) + ".")
    return out
