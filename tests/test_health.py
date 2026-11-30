"""Hotspots and the check of their ranking (lynx/health.py)."""
from __future__ import annotations

import math
import os

import networkx as nx

from lynx.health import check, file_metrics, hotspots

DAY = 86400
NOW = 2_000_000_000


def _graph(root, files: dict) -> nx.DiGraph:
    """files: rel -> list of (function label, branches, lines)."""
    G = nx.DiGraph()
    for rel, funcs in files.items():
        path = os.path.normpath(os.path.join(str(root), rel))
        G.add_node(f"F:{rel}", kind="file", file=path, start_line=1, end_line=200)
        line = 1
        for label, branches, n in funcs:
            G.add_node(f"{rel}:{label}", kind="function", label=label, file=path, start_line=line,
                       end_line=line + n - 1, branches=branches)
            line += n
    return G


class _History:
    def __init__(self, index):
        self.index = index

    def commit_index(self, days=180, now=None):
        return {**self.index, "days": days}


def test_a_file_sums_its_branches_and_tests_and_docs_are_left_out(tmp_path):
    G = _graph(tmp_path, {"src/a.py": [("f", 3, 10), ("g", 9, 40)], "tests/test_a.py": [("t", 5, 5)],
                          "docs/x.md": []})
    m = file_metrics(G, tmp_path)
    assert set(m) == {"src/a.py"}
    assert m["src/a.py"] == {"functions": 2, "branches": 12, "max_branches": 9, "max_function": "g",
                             "longest": 40, "longest_function": "g", "lines": 200, "tested": 0}


def test_complex_and_changing_ranks_above_either_alone(tmp_path):
    G = _graph(tmp_path, {"hot.py": [("h", 24, 50)], "busy.py": [("b", 0, 5)], "knot.py": [("k", 99, 300)]})
    recent, old = NOW - 10 * DAY, NOW - 400 * DAY
    files = {"hot.py": {1, 2, 3, 4}, "busy.py": {5, 6, 7, 8, 9, 10}, "knot.py": {11}}
    commits = {c: (recent, "a", 0, 1) for c in range(1, 11)}
    commits[11] = (old, "a", 1, 1)  # the knot has not changed in the window
    h = hotspots(G, tmp_path, _History({"files": files, "commits": commits, "lines": {}, "since": 0}), now=NOW)
    assert [(r["path"], r["score"]) for r in h["files"]] == [
        ("hot.py", round(4 * math.sqrt(25), 1)), ("busy.py", 6.0)]
    assert h["files_scored"] == 2
    assert hotspots(G, tmp_path, _History({"files": files, "commits": commits, "lines": {}, "since": 0}),
                    target="busy.py", now=NOW)["files_scored"] == 1


def test_the_ranking_is_checked_against_the_fix_commits_after_a_cut_off():
    before, after = NOW - 120 * DAY, NOW - 10 * DAY
    metrics, files, commits = {}, {}, {}
    cid = 0
    for i in range(40):
        p = f"f{i:02}.py"
        metrics[p] = {"branches": 100 if i < 20 else 0}
        ids = set()
        for _ in range(3 if i < 20 else 1):
            cid += 1
            commits[cid] = (before, "a", 0, 1)
            ids.add(cid)
        if i < 15 or i in (30, 31):  # 15 of the 20 complex, busy files and 2 others get fixed later
            cid += 1
            commits[cid] = (after, "a", 1, 1)
            ids.add(cid)
        if i == 35:  # a fix before the cut-off says nothing about after it
            cid += 1
            commits[cid] = (before, "a", 1, 1)
            ids.add(cid)
        files[p] = ids
    # born after the cut-off, fixed at once: no score before, so not counted
    metrics["new.py"] = {"branches": 50}
    files["new.py"] = {cid + 1, cid + 2}
    commits[cid + 1], commits[cid + 2] = (after, "a", 0, 1), (after, "a", 1, 1)
    c = check(metrics, {"files": files, "commits": commits}, now=NOW)
    assert c == {"ok": True, "after": 90, "top": 20, "hits": 15, "files": 40, "fixed": 17,
                 "hit_rate": 0.75, "base_rate": 0.42, "lift": 1.8}, c
    small = check({"a.py": {"branches": 1}}, {"files": {"a.py": {1}}, "commits": {1: (before, "a", 1, 1)}}, now=NOW)
    assert small["ok"] is False and "not enough history" in small["reason"]
