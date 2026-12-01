"""Docs that name what the code no longer has.

Read every Markdown and reStructuredText file of a source, outside fenced
code blocks, and check three kinds of reference:

- a link, `[text](path)`, to a file that does not exist: certain;
- a path written in backticks, with at least one `/` and the extension of
  a code, doc or config file, that matches no file from the doc's folder,
  from the source root, nor as the end of any file's path (`graph/query.py`
  for `src/lynx/graph/query.py`): likely. A bare file name is too often the
  reader's own `config.json`, `/api/v1` or `owner/repo` are no files, and
  a path from `/` is a route or another machine's;
- a name in backticks that looks like code (`Foo.bar()`, `snake_case_name`,
  `CamelCaseName`) and is written in no code file of the source: possible,
  since a doc may name what lives in another project or framework; listed
  only when asked. Names in capitals (`GITHUB_TOKEN`) are not checked.

Each finding has the doc, the line and the text. Links to the web, to
anchors in the same page, to anything with a placeholder (`<name>`, `*`,
`...`) and to places outside the source (another repository) are not
checked, nor are the docs that record the past (CHANGELOG, HISTORY, NEWS,
RELEASE_NOTES): a removed file is what they are expected to name.
"""
from __future__ import annotations

import os
import re
from collections import Counter

DOC_EXTENSIONS = (".md", ".mdx", ".rst")
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_SPAN = re.compile(r"`([^`\n]+)`")
# A Markdown page writes its pictures and captions in HTML too.
_HTML_REF = re.compile(r"""\b(?:src|href)\s*=\s*["']([^"']+)["']""")
_FENCE = re.compile(r"^(`{3,}|~{3,})(.*)$")
_PATH = re.compile(r"^\.{0,2}/?[\w.@-]+(?:/[\w.@-]+)+/?$")
_FILE_EXT = frozenset(("py", "cs", "js", "jsx", "ts", "tsx", "mjs", "md", "mdx", "rst", "txt", "json", "toml",
                       "yaml", "yml", "ini", "cfg", "html", "css", "xml", "csproj", "sln", "props", "targets",
                       "sh", "ps1", "bat", "cmd", "gd", "go", "rs", "java", "kt", "swift", "rb", "php", "lua",
                       "c", "cc", "cpp", "h", "hpp", "m", "mm", "sql", "xaml", "axaml", "shader", "hlsl"))
_HISTORY_DOCS = ("CHANGELOG", "CHANGES", "HISTORY", "NEWS", "RELEASE_NOTES", "RELEASENOTES")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\(\))?$")


def _codey(name: str) -> bool:
    """A name that reads as code, not as a word: a call, a dotted name, an
    underscore inside, or two capitals (CamelCase)."""
    core = name[:-2] if name.endswith("()") else name
    if len(core) < 4:
        return False
    return (name.endswith("()") or "." in core or "_" in core.strip("_")
            or sum(1 for c in core if c.isupper()) >= 2 and not core.isupper())


def check(root: str, doc_files, code_words: Counter, *, target: str = "", limit: int = 200,
          known_files=(), include_possible: bool = False) -> dict:
    """`known_files`: the source's files, by path from the root, for the
    paths a doc writes from a folder further down."""
    root = os.path.normpath(os.path.abspath(str(root)))
    known = {f.replace("\\", "/") for f in known_files}
    t = (target or "").replace("\\", "/").strip("/")
    found = []
    for doc in sorted(doc_files):
        rel = os.path.relpath(doc, root).replace("\\", "/")
        if t and t != "." and not (rel == t or rel.startswith(t + "/")):
            continue
        here = os.path.dirname(doc)
        if os.path.splitext(os.path.basename(doc))[0].upper().startswith(_HISTORY_DOCS):
            continue
        try:
            with open(doc, encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except OSError:
            continue
        fence = None  # the open fence: its character and its length
        for n, line in enumerate(lines, 1):
            f = _FENCE.match(line.lstrip())
            if f:
                run = f.group(1)
                if fence is None:
                    fence = (run[0], len(run))
                    continue
                # A fence closes with its own character, at least as long, and
                # nothing after it: a shorter one inside is the block's text.
                if run[0] == fence[0] and len(run) >= fence[1] and not f.group(2).strip():
                    fence = None
                    continue
            if fence is not None:
                continue
            # A link written inside `code` is an example, not a link.
            prose = _SPAN.sub(lambda s: " " * len(s.group(0)), line)
            for m in list(_LINK.finditer(prose)) + list(_HTML_REF.finditer(prose)):
                ref = m.group(1).split("#", 1)[0].split("?", 1)[0]
                if not ref or "://" in ref or ref.startswith(("mailto:", "#")) or any(c in ref for c in "<>*{}"):
                    continue
                # A link from "/" starts at the repository's root, as GitHub reads it.
                target_path = os.path.normpath(os.path.join(root, ref.lstrip("/")) if ref.startswith("/")
                                               else os.path.join(here, ref))
                if os.path.relpath(target_path, root).startswith(".."):
                    continue  # another repository's: not this source's to check
                if not os.path.exists(target_path) and \
                        not os.path.exists(os.path.normpath(os.path.join(root, ref.lstrip("/")))):
                    found.append({"doc": rel, "line": n, "ref": ref, "kind": "link", "level": "certain",
                                  "why": "a link to a file that does not exist"})
            for m in _SPAN.finditer(line):
                s = m.group(1).strip()
                if any(c in s for c in "<>*{}") or "..." in s or " " in s:
                    continue
                if _PATH.match(s) and "/" in s:
                    p = s.rstrip("/")
                    ext = p.rsplit("/", 1)[-1].rsplit(".", 1)
                    # `.PY` is a file's, `.Json` a namespace's (`owner/Thing.Json`)
                    if s.startswith(("http", "/")) or len(ext) < 2 or not (
                            ext[1] in _FILE_EXT or ext[1].isupper() and ext[1].lower() in _FILE_EXT):
                        continue
                    # only a leading "./": a dot is part of `.github/..`
                    bare = p[2:] if p.startswith("./") else p
                    tail = "/" + bare
                    if not os.path.exists(os.path.normpath(os.path.join(here, p))) and \
                            not os.path.exists(os.path.normpath(os.path.join(root, bare))) and \
                            not any(k.endswith(tail) for k in known):
                        found.append({"doc": rel, "line": n, "ref": s, "kind": "path", "level": "likely",
                                      "why": "a path that matches no file"})
                elif include_possible and _IDENT.match(s) and _codey(s) and not s.isupper():
                    last = s[:-2] if s.endswith("()") else s
                    last = last.rsplit(".", 1)[-1]
                    if len(last) >= 3 and not code_words.get(last):
                        found.append({"doc": rel, "line": n, "ref": s, "kind": "symbol", "level": "possible",
                                      "why": f"`{last}` is written in no code file"})
    order = {"certain": 0, "likely": 1, "possible": 2}
    found.sort(key=lambda f: (order[f["level"]], f["doc"], f["line"]))
    tally = Counter(f["level"] for f in found)
    if not include_possible:
        order.pop("possible")
    return {"target": t or ".", "total": len(found), "counts": {k: tally.get(k, 0) for k in order},
            "findings": found[:limit]}


def doc_drift_of(source_config: dict, *, target: str = "", limit: int = 200,
                 include_possible: bool = False, vendor=None) -> dict:
    """`check` over a codebase source, with its own ignore rules: its docs,
    and the words of its code files."""
    from .dead_code import word_counts
    from .fs_scan import list_candidate_files
    ign = source_config.get("ignored_path_fragments") or ()
    globs = source_config.get("ignored_globs") or ()
    path = source_config["path"]
    docs = list_candidate_files(path, DOC_EXTENSIONS, ign, globs)
    code = list_candidate_files(path, [e for e in (source_config.get("supported_extensions") or ())
                                      if e.lower() not in DOC_EXTENSIONS], ign, globs)
    known = [os.path.relpath(f, path) for f in docs + code]
    # The words of the code are only for the names a doc may have wrong
    # (`include_possible`): reading every code file costs seconds.
    words = word_counts(code) if include_possible else Counter()
    out = check(path, docs, words, target=target, limit=limit, known_files=known,
                include_possible=include_possible)
    out["docs_read"] = len(docs)
    if vendor:
        # The other way round: code that calls what its vendor's docs (a
        # webdoc or PDF source) call deprecated (lynx/vendor_docs.py).
        from .vendor_docs import deprecated_uses
        t = (target or "").replace("\\", "/").strip("/")
        rels = [r.replace("\\", "/") for r in (os.path.relpath(f, path) for f in code)]
        rels = [r for r in rels if not t or t == "." or r == t or r.startswith(t + "/")]
        out["deprecated_uses"] = deprecated_uses(path, rels, vendor, limit=limit)
        out["vendor_pages"] = len(vendor.pages)
    return out
