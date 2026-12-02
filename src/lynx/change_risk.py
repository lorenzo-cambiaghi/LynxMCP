"""What a change touches and what it may break, before it is committed or
merged.

For the uncommitted changes of a codebase source (or, given a base branch,
everything the branch changed since it left that branch) it lists:

- the changed files, and the symbols their changed lines fall in;
- the code outside the change that calls, names or inherits from those
  symbols: what may break and was not looked at;
- the files that usually change in the same commits as a changed file and
  are not part of the change (from the git history);
- the tests that reach the changed symbols through the call graph, and the
  tests the change edits itself;
- the bug history of the changed files: their fix commits;
- the size of the change against the source's recent commits.

Each part is a fact with where it comes from; there is no score to trust
blindly. Git, the graph and SQL, no model.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess

from .file_kinds import SECONDARY_SUFFIXES, is_test_path

# A file whose partner changed with it at least this often, and in at least
# this share of its commits, is expected in the same change.
PARTNER_TOGETHER = 3
PARTNER_SHARE = 0.3
TEST_DEPTH = 4
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
_DEP_RELATIONS = ("calls", "uses_type", "inherits")


def _git(cwd: str, *args, check=True) -> str:
    r = subprocess.run(["git", "-C", cwd, "-c", "core.quotepath=off", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if check and r.returncode != 0:
        raise ValueError(r.stderr.strip() or f"git {args[0]} failed")
    return r.stdout


def _unquote(p: str) -> str:
    """A path from a diff header: git ends one with a tab when it holds a
    space, and quotes one with a quote, a backslash or a control character."""
    from .history import unquote_git_path
    return unquote_git_path(p.rstrip("\t"))


def _side(p: str, prefix: str) -> str:
    p = _unquote(p)
    return p[len(prefix):] if p.startswith(prefix) else p


def _header_path(head: str) -> str:
    """The new path of `diff --git a/x b/x`, quoted or not."""
    cut = head.rfind(' "b/')
    if cut >= 0:
        return _side(head[cut + 1:], "b/")
    cut = head.rfind(" b/")
    return _side(head[cut + 1:], "b/") if cut >= 0 else ""


def read_diff(source_path: str, base: str | None = None) -> dict:
    """The changed files of the source, with the line ranges each change
    covers on the new side. Without `base`: staged, unstaged and untracked
    changes against HEAD. With `base`: everything since the source's branch
    left `base`, uncommitted changes included."""
    src = os.path.normpath(os.path.abspath(source_path))
    if not _git(src, "rev-parse", "--verify", "-q", "HEAD", check=False).strip():
        raise ValueError("the repository has no commit yet")
    if base:
        point = _git(src, "merge-base", base, "HEAD").strip()
        what, against = f"changes since the branch left {base!r}", point
    else:
        what, against = "uncommitted changes against HEAD", "HEAD"
    from .history import DIFF_PREFIXES
    out = _git(src, "diff", "-U0", "--no-color", "--no-ext-diff", "--relative", "-M", *DIFF_PREFIXES, against)
    files: dict = {}
    seen: list = []
    cur = None
    for line in out.splitlines():
        if line.startswith("diff --git "):
            # The header's path: the only one a binary file gets.
            head = line[len("diff --git "):]
            cur = {"status": "M", "added": 0, "deleted": 0, "ranges": [], "header": _header_path(head)}
            seen.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("new file mode"):
            cur["status"] = "A"
        elif line.startswith("deleted file mode"):
            cur["status"] = "D"
        elif line.startswith("rename from "):
            cur["status"] = "R"
            cur["from"] = _unquote(line[len("rename from "):])
        elif line.startswith("--- "):
            if cur["status"] == "D":
                files[_side(line[4:], "a/")] = cur
        elif line.startswith("+++ "):
            new = _side(line[4:], "b/")
            if new != "/dev/null":
                files[new] = cur
        elif line.startswith("rename to "):
            files[_unquote(line[len("rename to "):])] = cur
        elif line.startswith("@@"):
            m = _HUNK.match(line)
            if m:
                start, count = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
                cur["ranges"].append((start, start + max(count, 1) - 1))
        elif line.startswith("+"):
            cur["added"] += 1
        elif line.startswith("-"):
            cur["deleted"] += 1
    listed = {id(f) for f in files.values()}
    for f in seen:
        if id(f) not in listed and f["header"]:
            files[f["header"]] = f
    for f in seen:
        f.pop("header", None)
    if not base:
        for rel in _git(src, "ls-files", "-z", "--others", "--exclude-standard").split("\0"):
            if not rel:
                continue
            try:
                with open(os.path.join(src, rel), "rb") as fh:
                    data = fh.read()
            except OSError:
                continue
            if b"\0" in data[:8192]:  # a binary file has no lines to count
                files[rel] = {"status": "A", "added": 0, "deleted": 0, "ranges": [], "binary": True}
                continue
            n = data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)
            files[rel] = {"status": "A", "added": n, "deleted": 0, "ranges": [(1, max(n, 1))]}
    return {"what": what, "files": {k.replace("\\", "/"): v for k, v in files.items()}}


def _symbols_hit(nodes: list, ranges: list) -> list:
    """Of a file's graph nodes, the functions whose lines a change touches;
    a type when a changed range in it touches none of its functions (a
    field, a base list). A method added between two others does not make
    its type changed: the blank lines the hunk carries around it are not a
    change to the type, and naming the type drew in every use of it."""

    def hit(d):
        s, e = d.get("start_line") or 0, d.get("end_line") or 0
        return any(a <= e and b >= s for a, b in ranges)

    funcs = [(n, d) for n, d in nodes if d.get("kind") == "function" and hit(d)]
    out = list(funcs)
    for n, d in nodes:
        if d.get("kind") != "class" or not hit(d):
            continue
        s, e = d.get("start_line") or 0, d.get("end_line") or 0
        inside = [(a, b) for a, b in ranges if a <= e and b >= s]
        covered = all(any((fd.get("start_line") or 0) <= b and a <= (fd.get("end_line") or 0)
                          for _, fd in funcs) for a, b in inside)
        if not covered:
            out.append((n, d))
    return out


def assess(source_path: str, G=None, history=None, base: str | None = None, *,
           limit: int = 12, indexed_sha=None, coverage=None) -> dict:
    """Everything the module docstring lists, for one source. `G` is the
    source's graph (None: no symbols, dependents or tests); `history` its
    GitHistory (None: no partners, bug history or size); `indexed_sha(path)`
    the SHA-256 the graph read a file at, to tell the files it lags behind."""
    src = os.path.normpath(os.path.abspath(source_path))
    diff = read_diff(src, base)
    files = diff["files"]
    changed = set(files)
    out = {"what": diff["what"], "base": base,
           "files": [{"path": p, "status": f["status"], "added": f["added"], "deleted": f["deleted"],
                      **({"from": f["from"]} if f.get("from") else {})} for p, f in sorted(files.items())],
           "graph": G is not None, "history": history is not None}
    if not files:
        return out
    if coverage:
        # The changed lines a test runs, by the imported coverage report:
        # code and tests' own lines only, a doc has no coverage.
        from .coverage import code_ranges
        out["coverage"] = {**coverage.changed_lines(code_ranges(files)),
                           "report": os.path.basename(coverage.data.get("report") or "")}
    # A secret in the lines the change adds, before it is committed: masked.
    from .secret_scan import scan_ranges
    out["secrets"] = scan_ranges(src, {p: f["ranges"] for p, f in files.items()
                                       if f.get("ranges") and f["status"] != "D" and not f.get("binary")})
    abs_of = {p: os.path.join(src, p) for p in changed}
    changed_abs = {os.path.normcase(os.path.normpath(a)) for a in abs_of.values()}

    def rel(path):
        try:
            return os.path.relpath(path, src).replace("\\", "/")
        except ValueError:
            return path

    if G is not None:
        of_file: dict = {}
        for n, d in G.nodes(data=True):  # one pass, not one per file
            f = d.get("file")
            if f and d.get("kind") in ("function", "class"):
                k = os.path.normcase(os.path.normpath(f))
                if k in changed_abs:
                    of_file.setdefault(k, []).append((n, d))
        # The graph lags the files by a few seconds while the watcher works:
        # the changed lines of a file it read at another content may be
        # matched to the wrong symbols.
        behind = []
        if indexed_sha is not None:
            for p, f in sorted(files.items()):
                if f["status"] == "D":
                    continue
                seen = indexed_sha(abs_of[p])
                if not seen:
                    continue
                try:
                    with open(abs_of[p], "rb") as fh:
                        live = hashlib.sha256(fh.read()).hexdigest()
                except OSError:
                    continue
                if live != seen:
                    behind.append(p)
        out["graph_behind"] = behind
        symbols, gone = [], []
        for p, f in sorted(files.items()):
            nodes = of_file.get(os.path.normcase(os.path.normpath(abs_of[p])), [])
            if f["status"] == "D":
                # A deleted file breaks whoever used anything in it. The graph
                # still holds it until the watcher catches up, or always when
                # the change is a branch against its base.
                if nodes:
                    symbols.extend((n, d, p) for n, d in nodes)
                else:
                    gone.append(p)
                continue
            for n, d in _symbols_hit(nodes, f["ranges"]):
                symbols.append((n, d, p))
        out["symbols"] = [{"label": d.get("label"), "kind": d.get("kind"), "file": p, "line": d.get("start_line"),
                           "new": files[p]["status"] == "A", "deleted": files[p]["status"] == "D"}
                          for _, d, p in symbols]
        out["deleted_unknown"] = gone
        # The code outside the change that leans on what changed.
        deps, total = [], 0
        for n, d, p in symbols:
            if files[p]["status"] == "A":
                continue  # nothing outside can lean on a file that did not exist
            by = {}
            for m, _, e in G.in_edges(n, data=True):
                if e.get("relation") not in _DEP_RELATIONS:
                    continue
                md = G.nodes[m]
                mf = md.get("file") or ""
                if not mf or os.path.normcase(os.path.normpath(mf)) in changed_abs:
                    continue
                key = (md.get("label") or m, rel(mf))
                by.setdefault(key, e.get("from_line") or md.get("start_line"))
            if by:
                total += len(by)
                items = sorted(by.items(), key=lambda kv: (kv[0][1], kv[1] or 0))
                deps.append({"symbol": d.get("label"), "file": p, "count": len(by),
                             "by": [{"label": k[0], "file": k[1], "line": ln} for k, ln in items[:limit]]})
        deps.sort(key=lambda x: -x["count"])
        out["dependents"] = deps
        out["dependents_total"] = total
        # Tests that reach the change, nearest first.
        seen = {n for n, _, _ in symbols}
        frontier, tests = [n for n, _, _ in symbols], {}
        for depth in range(1, TEST_DEPTH + 1):
            nxt = []
            for n in frontier:
                for m, _, e in G.in_edges(n, data=True):
                    if e.get("relation") != "calls" or m in seen:
                        continue
                    seen.add(m)
                    nxt.append(m)
                    md = G.nodes[m]
                    mf = rel(md.get("file") or "")
                    if md.get("kind") == "function" and is_test_path(mf) and m not in tests:
                        tests[m] = {"label": md.get("label"), "file": mf, "line": md.get("start_line"), "depth": depth}
            frontier = nxt
        out["tests"] = sorted(tests.values(), key=lambda t: (t["depth"], t["file"], t["label"] or ""))[:30]
        out["tests_total"] = len(tests)
    out["tests_changed"] = sorted(p for p in changed if is_test_path(p))

    if history is not None:
        missing = []
        for p, f in sorted(files.items()):
            if f["status"] == "A":
                continue
            for c in history.co_changes(f.get("from") or p, limit=20):
                if c["together"] >= PARTNER_TOGETHER and c["share"] >= PARTNER_SHARE and c["path"] not in changed:
                    missing.append({"file": p, "partner": c["path"], "together": c["together"], "share": c["share"]})
        missing.sort(key=lambda m: (-m["share"], -m["together"], m["partner"]))
        out["missing_partners"] = missing[:limit]
        # Code and tests only: a changelog or a README is in every fix commit
        # and says nothing about where bugs land.
        fixes = history.fix_counts(sorted(p for p, f in files.items()
                                          if f["status"] != "A" and not p.lower().endswith(SECONDARY_SUFFIXES)))
        out["bug_history"] = sorted(({"file": p, "fixes": n, "last": t} for p, (n, t) in fixes.items()),
                                    key=lambda b: -b["fixes"])[:limit]
        sizes = history.recent_sizes(200)
        lines = sum(f["added"] + f["deleted"] for f in files.values())
        if sizes:
            out["size"] = {"lines": lines, "files": len(files), "of": len(sizes),
                           "above_lines": round(100 * sum(1 for ln, _ in sizes if (ln or 0) < lines) / len(sizes)),
                           "above_files": round(100 * sum(1 for _, nf in sizes if nf < len(files)) / len(sizes))}
    return out
