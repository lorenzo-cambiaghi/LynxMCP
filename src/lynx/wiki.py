"""A wiki of a codebase, built from the code with no model: a page for each
folder and each file.

A file's page: what it is for (its module docstring, or the comment that
opens it), its public symbols with their signatures and the first line of
their docs, the files it uses and the files that use it, who wrote it, how
it ranks among the hotspots, the tests that reach it, the decisions that
govern it and its latest commits. A folder's page: what it is for (its
README, or its package docstring), its folders and files, the parts of the
source it uses and that use it, who wrote it, its hotspots, its decisions
and its latest commits.

The pages are data (a dict), rendered as Markdown for `lynx wiki` and as a
page of LynxManager; `lynx wiki --export DIR` writes one Markdown file per
page, linked to each other.
"""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

PURPOSE_CHARS = 500
MAX_SYMBOLS = 30
MAX_LINKS = 8
_PRIVATE = re.compile(r"\b(private|internal|protected)\b")
_PUBLIC_WORD = {"c_sharp": re.compile(r"\bpublic\b"), "java": re.compile(r"\bpublic\b"),
                "swift": re.compile(r"\b(public|open)\b"), "rust": re.compile(r"\bpub\b(?!\s*\()")}


def references(n: int) -> str:
    """`1 reference`, `2 references`: a page's count of the links between two files."""
    return f"{n} reference" + ("" if n == 1 else "s")


def is_public(lang: str, name: str, prefix: str, in_interface: bool = False) -> bool:
    """Whether a symbol is part of what a file offers, by its language's
    rule, read from what its signature says before its name (a parameter
    called `private` is no modifier). C# and Java default to private or
    package scope, Swift to internal, Rust to private: they need the word
    (an interface's members are public); Go exports a capital; Python, Ruby
    and GDScript hide a leading underscore; C hides `static`; the others
    are public unless a modifier says otherwise."""
    if name.startswith("_") or name.startswith("#"):
        return False
    if lang == "go":
        return name[:1].isupper()
    if lang in _PUBLIC_WORD:
        # An interface's members are public unless one says otherwise (C# 8).
        return (in_interface and not _PRIVATE.search(prefix)) or bool(_PUBLIC_WORD[lang].search(prefix))
    if lang == "c":
        return not re.search(r"\bstatic\b", prefix)
    return not _PRIVATE.search(prefix)


def _prefix(sig: str, name: str) -> str:
    """What a signature says before the symbol's name."""
    m = re.search(rf"(?<![\w$#]){re.escape(name)}(?![\w$])", sig)
    return sig[:m.start()] if m else sig.split("(", 1)[0]


# ----------------------------------------------------------------------
# what a file or a folder is for
# ----------------------------------------------------------------------

def _first_paragraph(text: str) -> str:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    para = next((p for p in paras if not p.startswith(("#", "!", "[", "<", "|", "```"))), "")
    return " ".join(para.split())[:PURPOSE_CHARS]


def purpose_of_file(lines: list) -> str:
    """The module docstring, or the comment block that opens the file (a
    `///` summary, a `/** */` block, `#` or `//` lines), first paragraph."""
    i = 0
    while i < len(lines) and (not lines[i].strip() or lines[i].startswith(("#!", "# -*-", "# coding"))):
        i += 1
    head = "\n".join(lines[i:i + 60])
    m = re.match(r'\s*[rbuRBU]?("""|\'\'\')(.*?)\1', head, re.S)
    if m:
        return _first_paragraph(m.group(2))
    m = re.match(r"\s*/\*\*?(.*?)\*/", head, re.S)
    if m:
        return _first_paragraph(re.sub(r"^\s*\* ?", "", m.group(1), flags=re.M))
    block = []
    for line in lines[i:i + 60]:
        s = line.strip()
        if s.startswith(("///", "//", "##", "#", "--")) and not s.startswith(("#include", "#region", "#pragma", "#if")):
            block.append(re.sub(r"^(///|//|##|#|--)\s?", "", s))
        else:
            break
    text = re.sub(r"</?\w+[^>]*>", "", "\n".join(block))
    return _first_paragraph(text)


def purpose_of_folder(root: str, rel: str) -> str:
    folder = Path(root, rel)
    for name in ("README.md", "readme.md", "README.txt", "README"):
        p = folder / name
        if p.is_file():
            try:
                return _first_paragraph(p.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    init = folder / "__init__.py"
    if init.is_file():
        try:
            return purpose_of_file(init.read_text(encoding="utf-8", errors="replace").splitlines())
        except OSError:
            pass
    return ""


# ----------------------------------------------------------------------
# the wiki
# ----------------------------------------------------------------------

class Wiki:
    """The pages of one source. `history` (lynx/history.py GitHistory) and
    `decisions` (lynx/decisions.py) are optional."""

    def __init__(self, G, root: str, history=None, decisions: Optional[list] = None, index: Optional[dict] = None):
        """`index`: the history's commit_index(days=180), read beforehand by
        a caller that holds the graph meanwhile (LynxManager): the first
        read of a long history takes tens of seconds."""
        from .graph.structure import Files
        from .file_kinds import is_test_path
        self.G = G
        self.root = os.path.normpath(os.path.abspath(str(root)))
        self.history = history
        self.decisions = decisions or []
        self.files = Files(G, self.root)
        self.by_file: dict = defaultdict(list)
        for n, rel in self.files.of.items():
            self.by_file[rel].append(n)
        # Each file's references out and in, once: a page adds up its files'.
        self.out_of: dict = defaultdict(Counter)
        self.into: dict = defaultdict(Counter)
        for (a, b), n in self.files.links.items():
            self.out_of[a][b] += n
            self.into[b][a] += n
        self.code = sorted(r for r in self.by_file if not is_test_path(r))
        self.folders: dict = defaultdict(set)
        self.under: dict = defaultdict(list)  # folder -> the code files under it
        for rel in self.code:
            parts = rel.split("/")
            for k in range(len(parts)):
                parent = "/".join(parts[:k])
                child = "/".join(parts[:k + 1])
                self.folders[parent].add(child)
                self.under[parent].append(rel)
        self.lines = {}
        for rel in self.code:
            fnode = next((n for n in self.by_file[rel] if G.nodes[n].get("kind") == "file"), None)
            self.lines[rel] = int(G.nodes[fnode].get("end_line") or 0) if fnode else 0
        self.rank: dict = {}
        if history is not None:
            try:
                idx = index
                if idx is None:
                    history.update()
                    idx = history.commit_index(days=180)
                commits, since = idx["commits"], idx["since"]
                counts = {p: n for p, ids in idx["files"].items() if p in self.lines
                          and (n := sum(1 for c in ids if commits[c][0] >= since))}
                for i, (p, _n) in enumerate(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])), 1):
                    self.rank[p] = i
            except Exception:  # no history: no ranks
                self.rank = {}

    def is_folder(self, rel: str) -> bool:
        return rel in self.folders and rel not in self.lines

    def pages(self) -> list:
        return sorted(set(self.folders) | set(self.code))

    # --------------------------------------------------------------

    def _deps(self, members: list) -> tuple:
        """(what the part uses, what uses it): files outside it, with counts."""
        inside = set(members)
        out, into = Counter(), Counter()
        for f in members:
            for b, n in self.out_of.get(f, {}).items():
                if b not in inside:
                    out[b] += n
            for a, n in self.into.get(f, {}).items():
                if a not in inside:
                    into[a] += n
        return out.most_common(MAX_LINKS), into.most_common(MAX_LINKS)

    def _history(self, rel: str) -> dict:
        if self.history is None:
            return {}
        try:
            # Updated once when the wiki was built: a page asks the store only.
            s = self.history.summary(rel, update=False)
            s["recent"] = self.history.recent(rel, limit=5, update=False)
            return s
        except Exception:  # a path git does not know: no history on the page
            return {}

    def _decisions(self, rel: str) -> list:
        from .decisions import for_file, line_for
        return [line_for(d) for d in for_file(self.decisions, rel)][:5]

    def page(self, rel: str = "") -> dict:
        rel = (rel or "").replace("\\", "/").strip("/")
        if rel in self.lines:
            return self._file_page(rel)
        if rel in self.folders:
            return self._folder_page(rel)
        raise KeyError(rel)

    def _file_page(self, rel: str) -> dict:
        from .snippets import FileLines, symbol_outline
        from .test_reach import tests_reaching
        G = self.G
        files = FileLines()
        path = os.path.join(self.root, rel)
        text = files.get(path) or []
        symbols = []
        nodes = sorted((n for n in self.by_file[rel] if G.nodes[n].get("kind") in ("class", "function")),
                       key=lambda n: G.nodes[n].get("start_line") or 0)
        from .chunking import language_for_path
        lang = language_for_path(path) or ""
        interfaces, hidden = set(), set()
        for n in nodes:
            d = G.nodes[n]
            label = d.get("label") or ""
            name = label.rsplit(".", 1)[-1]
            owner = label.rpartition(".")[0]
            sig, doc = symbol_outline(files, path, d.get("start_line"), d.get("end_line"), d.get("kind") or "")
            prefix = _prefix(sig or "", name)
            if d.get("kind") == "class" and re.search(r"\binterface\b", prefix):
                interfaces.add(label)
            if owner in hidden or not is_public(lang, name, prefix, in_interface=owner in interfaces):
                hidden.add(label)  # and what it holds: a public member of a hidden type is hidden too
                continue
            symbols.append({"label": label, "kind": d.get("kind"), "line": d.get("start_line"),
                            "signature": (sig or label).strip()[:200], "doc": (doc or "").strip().split("\n")[0][:200]})
        uses, used_by = self._deps([rel])
        functions = [n for n in nodes if G.nodes[n].get("kind") == "function"]
        return {"kind": "file", "path": rel, "purpose": purpose_of_file(text), "lines": self.lines.get(rel, 0),
                "symbols": symbols[:MAX_SYMBOLS], "symbols_total": len(symbols),
                "uses": uses, "used_by": used_by, "tests": tests_reaching(G, functions, self.root, limit=5),
                "rank": self.rank.get(rel), "ranked": len(self.rank), "history": self._history(rel),
                "decisions": self._decisions(rel)}

    def _folder_page(self, rel: str) -> dict:
        children = []
        for c in sorted(self.folders[rel]):
            if c in self.lines:
                children.append({"path": c, "kind": "file", "lines": self.lines[c]})
            else:
                inner = self.under.get(c, [])
                children.append({"path": c, "kind": "folder", "files": len(inner),
                                 "lines": sum(self.lines.get(f, 0) for f in inner)})
        children.sort(key=lambda c: (c["kind"] != "folder", c["path"]))
        inner = self.under.get(rel, [])
        uses, used_by = self._deps(inner) if rel else ([], [])
        return {"kind": "folder", "path": rel, "purpose": purpose_of_folder(self.root, rel),
                "files": len(inner), "lines": sum(self.lines.get(f, 0) for f in inner), "children": children,
                "uses": uses, "used_by": used_by, "history": self._history(rel), "decisions": self._decisions(rel)}


# ----------------------------------------------------------------------
# Markdown
# ----------------------------------------------------------------------

def page_file(rel: str, is_folder: bool) -> str:
    """Where a page lives in an exported wiki."""
    if is_folder:
        return (rel + "/" if rel else "") + "index.md"
    return rel + ".md"


def render(p: dict, link=None) -> str:
    """A page as Markdown. `link(path)` gives the target of a link to another
    page; without it, paths stay plain code."""
    import datetime as _dt

    def ref(path):
        target = link(path) if link else None
        return f"[`{path}`]({target})" if target else f"`{path}`"

    def day(ts):
        return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d") if ts else "?"

    title = p["path"] or "(the source)"
    out = [f"# {title}", ""]
    if p.get("purpose"):
        out += [p["purpose"], ""]
    h = p.get("history") or {}
    facts = [f"{p.get('lines', 0):,} lines"]
    if p["kind"] == "folder":
        facts.insert(0, f"{p.get('files', 0)} files")
    if p.get("rank"):
        facts.append(f"hotspot {p['rank']} of {p['ranked']} by commits in 180 days")
    if h.get("commits"):
        owners = ", ".join(f"{o['author']} ({o['commits']})" for o in (h.get("owners") or [])[:3])
        facts.append(f"{h['commits']} commit{'s' if h['commits'] != 1 else ''}, last {day(h.get('last'))}; by {owners}")
    out += ["; ".join(facts) + ".", ""]
    if p["kind"] == "folder" and p.get("children"):
        out += ["## Contents", ""]
        for c in p["children"]:
            what = f"{c['files']} files, {c['lines']:,} lines" if c["kind"] == "folder" else f"{c['lines']:,} lines"
            out.append(f"- {ref(c['path'])}: {what}")
        out.append("")
    if p.get("symbols"):
        out += [f"## Public symbols ({p['symbols_total']})", ""]
        for s in p["symbols"]:
            out.append(f"- `{s['signature']}` (line {s['line']})" + (f": {s['doc']}" if s.get("doc") else ""))
        out.append("")
    for key, head in (("uses", "Uses"), ("used_by", "Used by")):
        if p.get(key):
            out += [f"## {head}", ""] + [f"- {ref(path)} ({references(n)})" for path, n in p[key]] + [""]
    if p.get("tests"):
        out += ["## Tests that reach it", ""] + [f"- `{t['label']}` in {ref(t['file'])}" for t in p["tests"]] + [""]
    if h.get("hotspots"):
        out += ["## Hotspots", ""] + [f"- {ref(x['path'])}: {x['commits']} commits in 180 days"
                                      for x in h["hotspots"][:5]] + [""]
    if p.get("decisions"):
        out += ["## Decisions that govern it", ""] + [f"- {d}" for d in p["decisions"]] + [""]
    if h.get("recent"):
        out += ["## Latest commits", ""] + [f"- {c['commit']} {day(c['date'])} {c['author']}: {c['subject']}"
                                            + (" (a fix)" if c["fix"] else "") for c in h["recent"]] + [""]
    return "\n".join(out).rstrip() + "\n"


def export(w: Wiki, out_dir: str) -> int:
    """Every page as a Markdown file under `out_dir`, linked to each other."""
    out = Path(out_dir)
    n = 0
    for rel in w.pages():
        is_folder = w.is_folder(rel)
        here = page_file(rel, is_folder)
        target = out / here

        def link(path, _here=here):
            if path not in w.lines and path not in w.folders:
                return None
            there = page_file(path, w.is_folder(path))
            return os.path.relpath(there, os.path.dirname(_here) or ".").replace("\\", "/")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render(w.page(rel), link), encoding="utf-8")
        n += 1
    return n
