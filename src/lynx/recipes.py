"""What a complete addition of "another one like X" touches in this
repository, learned from the commits that added X's siblings.

An agent asked to add a new tool, panel, exporter or command writes the
new class or function well and forgets the rest of a complete addition:
the line that registers it, its entry in the docs, the test file, the
setting. The repository knows that list, because every sibling was added
once: the commit that brought each sibling in touched the files a complete
addition touches. Lynx finds X's siblings, the commit that brought each
in, and the files those commits share; what most of them touched is the
recipe, with the lines where the siblings are listed and the commits as
examples.

The siblings of X, the first family that has at least two:

- registered together: the other names in the literal list, tuple, dict or
  enum where X's name is written as a string or a bare word next to
  others of the same shape (`"history", "change_risk", ...`);
- the same base: the other types that derive from X's base type;
- the same shape: the symbols of X's kind in X's file, or in files of its
  folder, that share its name's first or last word (`_cmd_history` and
  `_cmd_why`, `HistoryPanel` and `HealthPanel`).

The commit that brought a sibling in is the oldest one that added its name
to the file that defines it (git's pickaxe on that one file). Sweeps (more
than LARGE_COMMIT files) say nothing about a recipe and are skipped.

Git and the graph only; no model.
"""
from __future__ import annotations

import os
import re
import subprocess
from collections import Counter
from typing import Optional

LARGE_COMMIT = 40
MAX_SIBLINGS = 8
MIN_SHARE = 0.5
_WORDS = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def _git(root: str, *args) -> str:
    try:
        r = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except FileNotFoundError:
        return ""
    return r.stdout if r.returncode == 0 else ""


def _rel(path: str, root: str) -> Optional[str]:
    try:
        rel = os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        return None
    return None if rel.startswith("..") else rel


def words(name: str) -> list:
    """The words of a name: `_cmd_history` -> [cmd, history], `HistoryPanel`
    -> [history, panel]."""
    out = []
    for part in re.split(r"[_\W]+", name):
        out += [w.lower() for w in _WORDS.findall(part)]
    return out


# ----------------------------------------------------------------------
# the siblings
# ----------------------------------------------------------------------

_LIST_ITEM = r"""["']([A-Za-z_][\w.-]*)["']"""


def registered_with(root: str, name: str, files: Optional[list] = None) -> tuple:
    """(file, line, the other names written in the same literal list) for
    the first list in the source that writes `name` as a string next to two
    or more names of the same shape; ("", 0, []) when none does."""
    found = _git(root, "grep", "-n", "-I", "-E", f"[\"']{re.escape(name)}[\"']", "--", *(files or ["."]))
    best = ("", 0, [])
    for hit in found.splitlines():
        try:
            rel, line, _text = hit.split(":", 2)
            line = int(line)
        except ValueError:
            continue
        try:
            with open(os.path.join(root, rel), encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        except OSError:
            continue
        # The block around the hit: up and down while lines hold quoted names
        # and nothing that ends a list.
        lo = hi = line - 1
        while lo > 0 and re.search(_LIST_ITEM, lines[lo - 1]) and not re.search(r"[(\[{]\s*$", lines[lo]):
            lo -= 1
        while hi + 1 < len(lines) and re.search(_LIST_ITEM, lines[hi + 1]):
            hi += 1
        names = []
        for text in lines[lo:hi + 1]:
            for m in re.finditer(_LIST_ITEM, text):
                if m.group(1) != name and m.group(1) not in names:
                    names.append(m.group(1))
        shape = _shape(name)
        names = [n for n in names if _shape(n) == shape]
        if len(names) > len(best[2]):
            best = (rel, line, names)
    return best if len(best[2]) >= 2 else ("", 0, [])


def _shape(name: str) -> str:
    """snake, Camel, camel, UPPER or dotted: names of one list share it."""
    if "." in name or "-" in name:
        return "dotted"
    if name.isupper():
        return "upper"
    if "_" in name.strip("_") or name.islower():
        return "snake"
    return "Camel" if name[:1].isupper() else "camel"


def same_base(G, node: str) -> list:
    """The other types deriving from the bases of `node`."""
    bases = [b for _a, b, e in G.out_edges(node, data=True) if e.get("relation") in ("inherits", "implements")]
    out = []
    for b in bases:
        for child, _b, e in G.in_edges(b, data=True):
            if e.get("relation") in ("inherits", "implements") and child != node and child not in out:
                out.append(child)
    return out


def same_shape(G, node: str, root: str) -> list:
    """Symbols of the same kind in the same file, or in files of the same
    folder, sharing the first or the last word of the name."""
    d = G.nodes[node]
    w = words(d.get("label") or "")
    if len(w) < 2:
        return []
    first, last = w[0], w[-1]
    here = os.path.normcase(os.path.normpath(d.get("file") or ""))
    folder = os.path.dirname(here)
    same_file, same_folder = [], []
    for n, o in G.nodes(data=True):
        if n == node or o.get("kind") != d.get("kind") or not o.get("file"):
            continue
        ow = words(o.get("label") or "")
        if len(ow) < 2 or not (ow[0] == first or ow[-1] == last):
            continue
        f = os.path.normcase(os.path.normpath(o["file"]))
        if f == here:
            same_file.append(n)
        elif os.path.dirname(f) == folder:
            same_folder.append(n)
    return same_file if len(same_file) >= 2 else same_file + same_folder


# ----------------------------------------------------------------------
# the commits that brought them in
# ----------------------------------------------------------------------

def first_added(root: str, rel: str, names) -> dict:
    """name -> (commit, time, subject) of the oldest commit that added a line
    holding the name to `rel` (followed through renames): one `git log -p`
    for every name of the file."""
    out = _git(root, "log", "--reverse", "--follow", "-p", "-U0", "--no-color",
               "--format=\x1e%H\x1f%at\x1f%s", "--", rel)
    pats = {n: re.compile(f"(^|[^A-Za-z0-9_]){re.escape(n)}([^A-Za-z0-9_]|$)") for n in names}
    found: dict = {}
    for record in out.split("\x1e"):
        header, _, body = record.partition("\n")
        parts = header.split("\x1f")
        if len(parts) < 3:
            continue
        for line in body.splitlines():
            if not line.startswith("+") or line.startswith("+++"):
                continue
            for n, p in pats.items():
                if n not in found and p.search(line):
                    found[n] = (parts[0], int(parts[1] or 0), parts[2])
        if len(found) == len(pats):
            break
    return found


def commits_files(root: str, shas: list, prefix: str) -> dict:
    """sha -> {files, added} (source-relative) for each commit, None for a
    sweep: one `git show` for all of them."""
    out_text = _git(root, "show", "--format=\x1e%H", "--name-status", "--no-renames", *shas)
    out: dict = {}
    for record in out_text.split("\x1e"):
        sha, _, body = record.partition("\n")
        sha = sha.strip()
        if not sha:
            continue
        files, added = [], []
        for row in body.splitlines():
            parts = row.split("\t")
            if len(parts) < 2:
                continue
            path = parts[-1]
            if prefix and not path.startswith(prefix):
                continue
            path = path[len(prefix):]
            files.append(path)
            if parts[0].startswith("A"):
                added.append(path)
        out[sha] = {"files": files, "added": added} if files and len(files) <= LARGE_COMMIT else None
    return out


def _pattern(path: str) -> str:
    """A file's place as a pattern: its folder and extension."""
    folder, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    lead = re.match(r"^([A-Za-z]+[_-])", stem)
    return f"{folder + '/' if folder else ''}{lead.group(1) if lead else ''}*{ext}"


def recipe(G, root: str, target: str) -> dict:
    """What adding another one like `target` touches here."""
    root = os.path.normpath(os.path.abspath(root))
    out: dict = {"target": target, "family": None, "siblings": [], "files": [], "new_files": [], "lists": []}
    nodes = [n for n, d in G.nodes(data=True)
             if d.get("label") == target and d.get("kind") in ("function", "class") and d.get("file")] \
        if G is not None else []
    family, members = None, []
    reg = registered_with(root, target)
    if reg[2]:
        family = f"registered with it in {reg[0]}:{reg[1]}"
        # The commit that wrote a sibling's name into the list is the one
        # that added it.
        members = [(n, reg[0]) for n in reg[2]]
        out["lists"].append({"path": reg[0], "line": reg[1]})
    for node in nodes:
        if family:
            break
        kids = same_base(G, node)
        if len(kids) >= 2:
            family = "deriving from the same base"
        else:
            kids = same_shape(G, node, root)
            if len(kids) >= 2:
                family = "of the same kind and name shape near it"
        if family:
            members = [(G.nodes[k].get("label"), _rel(G.nodes[k]["file"], root)) for k in kids]
    if not family:
        return out
    out["family"] = family
    # Where each sibling is defined: the graph, else git grep.
    defs = {}
    if G is not None:
        for n, d in G.nodes(data=True):
            if d.get("kind") in ("function", "class") and d.get("file"):
                defs.setdefault(d.get("label"), _rel(d["file"], root))
    by_file: dict = {}
    for name, rel in members:
        rel = rel or defs.get(name) or (reg[0] if reg[0] else None)
        if name and rel:
            by_file.setdefault(rel, []).append(name)
    firsts = {}
    for rel, names in by_file.items():
        for name, c in first_added(root, rel, names).items():
            firsts.setdefault(name, c)
    # A commit that brought in more than two siblings at once moved or
    # reorganised them: it says nothing about adding one.
    per_commit = Counter(c[0] for c in firsts.values())
    kept = sorted(((n, c) for n, c in firsts.items() if per_commit[c[0]] <= 2), key=lambda kv: -kv[1][1])
    prefix = _git(root, "rev-parse", "--show-prefix").strip()
    info = commits_files(root, sorted({c[0] for _n, c in kept[:MAX_SIBLINGS * 2]}), prefix) if kept else {}
    intros = []
    for name, (sha, ts, subject) in kept:
        if info.get(sha):
            intros.append((name, {"commit": sha[:10], "date": ts, "subject": subject, **info[sha]}))
    intros = intros[:MAX_SIBLINGS]
    if len(intros) < 2:
        return out
    n = len(intros)
    out["siblings"] = [{"name": name, **{k: c[k] for k in ("commit", "date", "subject")}} for name, c in intros]
    touched = Counter(f for _name, c in intros for f in set(c["files"]) - set(c["added"]))
    out["files"] = [{"path": f, "share": round(k / n, 2), "commits": k}
                    for f, k in sorted(touched.items(), key=lambda kv: (-kv[1], kv[0]))
                    if k / n >= MIN_SHARE and os.path.exists(os.path.join(root, f))]
    # Per addition, each kind of new file once: an addition with three
    # test files is one addition that added tests.
    patterns = Counter(pat for _name, c in intros for pat in {_pattern(f) for f in c["added"]})
    examples = {}
    for _name, c in intros:
        for f in c["added"]:
            examples.setdefault(_pattern(f), f)
    out["new_files"] = [{"pattern": p, "share": round(k / n, 2), "example": examples[p]}
                        for p, k in sorted(patterns.items(), key=lambda kv: (-kv[1], kv[0])) if k / n >= MIN_SHARE]
    # Where the siblings are listed in the files of the recipe: the line a
    # new one is added to.
    if out["files"]:
        names = [x for s in out["siblings"] for x in ("-e", s["name"])]
        hits = _git(root, "grep", "-n", "-I", "-w", "-F", *names, "--", *[f["path"] for f in out["files"]])
        where: dict = {}
        for h in hits.splitlines():
            parts = h.split(":", 2)
            if len(parts) > 2 and parts[1].isdigit():
                where.setdefault(parts[0], []).append(int(parts[1]))
        for f in out["files"]:
            if where.get(f["path"]):
                f["lines"] = where[f["path"]][:3]
    return out


def file_recipe(root: str, rel: str) -> dict:
    """What came with the files of `rel`'s kind (same folder, same name
    pattern) when each of them was added: the files most of those commits
    also changed. For a new file, what a complete addition of one more
    usually touches."""
    root = os.path.normpath(os.path.abspath(root))
    rel = rel.replace("\\", "/")
    folder = os.path.dirname(rel)
    pattern = _pattern(rel)
    out: dict = {"target": rel, "family": f"files like {pattern}", "siblings": [], "files": [], "new_files": [],
                 "lists": []}
    prefix = _git(root, "rev-parse", "--show-prefix").strip()
    log = _git(root, "log", "--diff-filter=A", "--no-renames", "--name-only", "--format=\x1e%H\x1f%at\x1f%s",
               "--", folder or ".")
    adds = []
    for record in log.split("\x1e"):
        header, _, body = record.partition("\n")
        parts = header.split("\x1f")
        if len(parts) < 3:
            continue
        mine = [p[len(prefix):] for p in body.splitlines() if p.strip() and p.startswith(prefix)]
        mine = [p for p in mine if p != rel and os.path.dirname(p) == folder and _pattern(p) == pattern]
        if mine:
            adds.append((parts[0], int(parts[1] or 0), parts[2], mine))
    # A commit that added more than two of them moved or generated them.
    adds = [a for a in adds if len(a[3]) <= 2][:MAX_SIBLINGS]
    if len(adds) < 2:
        out["family"] = None
        return out
    info = commits_files(root, [a[0] for a in adds], prefix)
    intros = [(a, info[a[0]]) for a in adds if info.get(a[0])]
    if len(intros) < 2:
        out["family"] = None
        return out
    n = len(intros)
    out["siblings"] = [{"name": a[3][0], "commit": a[0][:10], "date": a[1], "subject": a[2]} for a, _i in intros]
    touched = Counter(f for a, i in intros for f in set(i["files"]) - set(i["added"]))
    out["files"] = [{"path": f, "share": round(k / n, 2), "commits": k}
                    for f, k in sorted(touched.items(), key=lambda kv: (-kv[1], kv[0]))
                    if k / n >= MIN_SHARE and os.path.exists(os.path.join(root, f))]
    others = Counter(pat for a, i in intros for pat in {_pattern(f) for f in set(i["added"]) - set(a[3])})
    examples = {}
    for a, i in intros:
        for f in sorted(set(i["added"]) - set(a[3])):
            examples.setdefault(_pattern(f), f)
    out["new_files"] = [{"pattern": p, "share": round(k / n, 2), "example": examples[p]}
                        for p, k in sorted(others.items(), key=lambda kv: (-kv[1], kv[0])) if k / n >= MIN_SHARE]
    return out
