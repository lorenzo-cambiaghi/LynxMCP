"""Where the code is hardest to change safely: the hotspots, files that are
both complex and changing.

Complexity comes from the graph: each function's branches (where its path
forks, counted from the syntax tree, graph/extractor.py), summed per file,
with the most branched function and the longest one. Change comes from git:
commits in a window of days and fix commits (lynx/history.py). A file's
score is

    commits in the window x sqrt(1 + its branches)

complex code that nobody touches costs little, and simple code that changes
often is cheap to change; the product finds the code where both meet, as
Adam Tornhill's hotspots do. Tests, docs and data are left out.

The ranking is then checked on the repository itself: scored again with
only the history before a cut-off date, how many of its top files had a fix
commit after that date, against the share of all files that had one. The
answer says how much the ranking is worth on this code, instead of claiming
it. (The complexity used for the check is today's: a small leak, said so.)
"""
from __future__ import annotations

import math
import os
import time

from .file_kinds import SECONDARY_SUFFIXES, is_test_path

CHECK_DAYS = 90
CHECK_TOP = 20


def file_metrics(G, root: str, reached: set | None = None) -> dict:
    """Per code file of the graph (path relative to `root`): functions, the
    sum of their branches, the most branched one, the longest one, lines,
    and, given the functions tests reach (lynx/test_reach.py), how many of
    its own they reach."""
    root = os.path.normpath(os.path.abspath(str(root)))
    out: dict = {}
    for nid, d in G.nodes(data=True):
        f = d.get("file")
        if not f or d.get("kind") not in ("function", "file"):
            continue
        try:
            rel = os.path.relpath(f, root).replace("\\", "/")
        except ValueError:
            continue
        if rel.startswith("..") or is_test_path(rel) or rel.lower().endswith(SECONDARY_SUFFIXES):
            continue
        m = out.setdefault(rel, {"functions": 0, "branches": 0, "max_branches": 0, "max_function": None,
                                 "longest": 0, "longest_function": None, "lines": 0, "tested": 0})
        if d.get("kind") == "file":
            m["lines"] = int(d.get("end_line") or 0)
            continue
        b = int(d.get("branches") or 0)
        n = (d.get("end_line") or 0) - (d.get("start_line") or 0) + 1
        m["functions"] += 1
        m["branches"] += b
        if reached is not None and nid in reached:
            m["tested"] += 1
        if b > m["max_branches"]:
            m["max_branches"], m["max_function"] = b, d.get("label")
        if n > m["longest"]:
            m["longest"], m["longest_function"] = n, d.get("label")
    return out


def _score(commits: int, branches: int) -> float:
    return commits * math.sqrt(1 + branches)


def hotspots(G, root: str, history, *, target: str = "", days: int = 180, limit: int = 20,
             now: float | None = None, reached: set | None = None, tests_from: dict | None = None) -> dict:
    """The files of `target` (a folder of the source, '' for all) ranked by
    score, and the check of the ranking against the bug history."""
    from .test_reach import reached_by_tests
    now = now or time.time()
    metrics = file_metrics(G, root, reached if reached is not None else reached_by_tests(G, root))
    t = (target or "").replace("\\", "/").strip("/")
    if t and t != ".":
        metrics = {p: m for p, m in metrics.items() if p == t or p.startswith(t + "/")}
    index = history.commit_index(days=days, now=now)
    commits = index["commits"]
    since = now - days * 86400
    rows = []
    for p, m in metrics.items():
        ids = index["files"].get(p, ())
        recent = sum(1 for c in ids if commits[c][0] >= since)
        fixes = sum(1 for c in ids if commits[c][2])
        if not recent:
            continue
        rows.append({"path": p, "score": round(_score(recent, m["branches"]), 1), "commits": recent,
                     "fixes": fixes, **m})
    rows.sort(key=lambda r: (-r["score"], r["path"]))
    for r in rows:
        r["untested"] = bool(r["functions"]) and not r["tested"]
    return {"target": t or ".", "days": days, "files_scored": len(rows), "files": rows[:limit],
            "untested_hotspots": [r["path"] for r in rows[:limit] if r["untested"]],
            "tests_from": tests_from or {"from": "graph"},
            "check": check(metrics, index, days=days, now=now)}


def check(metrics: dict, index: dict, *, days: int = 180, now: float | None = None,
          after: int = CHECK_DAYS, top: int = CHECK_TOP) -> dict:
    """Score the files with the history up to `after` days ago, then count
    how many of the `top` had a fix commit since, against all files."""
    now = now or time.time()
    cut = now - after * 86400
    start = cut - days * 86400
    commits = index["commits"]
    scored, fixed = [], {}
    for p, m in metrics.items():
        ids = index["files"].get(p, ())
        before = sum(1 for c in ids if start <= commits[c][0] < cut)
        existed = any(commits[c][0] < cut for c in ids)
        if not existed:
            continue  # a file born after the cut-off had no score to earn
        fixed[p] = any(commits[c][2] and commits[c][0] >= cut for c in ids)
        if before:
            scored.append((_score(before, m["branches"]), p))
    files = len(fixed)
    with_fix = sum(fixed.values())
    if files < 30 or with_fix < 5 or len(scored) < top:
        return {"ok": False, "after": after, "files": files, "fixed": with_fix,
                "reason": "not enough history to check the ranking"}
    scored.sort(key=lambda s: (-s[0], s[1]))
    hits = sum(1 for _, p in scored[:top] if fixed[p])
    base = with_fix / files
    return {"ok": True, "after": after, "top": top, "hits": hits, "files": files, "fixed": with_fix,
            "hit_rate": round(hits / top, 2), "base_rate": round(base, 2),
            "lift": round((hits / top) / base, 1) if base else None}
