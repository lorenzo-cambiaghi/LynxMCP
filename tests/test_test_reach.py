"""Which code the tests reach through the call graph (lynx/test_reach.py),
and where that shows: health and the architecture map."""
from __future__ import annotations

import os

import networkx as nx

from lynx.test_reach import reached_by_tests

DAY = 86400
NOW = 2_000_000_000


def _graph(root, files: dict, calls: list, uses: list = ()) -> nx.DiGraph:
    """files: rel -> function names; calls/uses: (from name, to name)."""
    G = nx.DiGraph()
    for rel, names in files.items():
        path = os.path.normpath(os.path.join(str(root), rel))
        G.add_node(f"F:{rel}", kind="file", file=path, start_line=1, end_line=100)
        for i, name in enumerate(names):
            G.add_node(name, kind="function", label=name, file=path, start_line=10 * i + 1, end_line=10 * i + 5,
                       branches=4)
    for a, b in calls:
        G.add_edge(a, b, relation="calls")
    for a, b in uses:
        G.add_edge(a, b, relation="uses_type")
    return G


FILES = {"tests/test_app.py": ["test_run", "helper_in_tests"],
         "src/app.py": ["run", "step1"], "src/deep.py": ["step2", "step3", "step4"],
         "src/alone.py": ["never_called"], "src/typed.py": ["only_named"]}
CALLS = [("test_run", "helper_in_tests"), ("helper_in_tests", "run"), ("run", "step1"), ("step1", "step2"),
         ("step2", "step3"), ("step3", "step4")]


def test_the_tests_reach_four_calls_deep_by_calls_only(tmp_path):
    G = _graph(tmp_path, FILES, CALLS, uses=[("test_run", "only_named")])
    # helper_in_tests lives in a test file, so it is a start too: step3 is 4
    # calls from it, step4 five; only_named is a type use, no call.
    assert reached_by_tests(G, tmp_path) == {"run", "step1", "step2", "step3"}


def test_a_hotspot_no_test_reaches_is_named(tmp_path):
    from lynx.health import hotspots

    class _H:
        def commit_index(self, days=180, now=None):
            ids = {"src/app.py": {1, 2}, "src/alone.py": {3, 4, 5}}
            return {"files": ids, "commits": {c: (NOW - DAY, "a", 0, 1) for c in range(1, 6)}, "lines": {},
                    "since": 0, "days": days}

    h = hotspots(_graph(tmp_path, FILES, CALLS), tmp_path, _H(), now=NOW)
    rows = {r["path"]: (r["tested"], r["functions"], r["untested"]) for r in h["files"]}
    assert rows == {"src/app.py": (2, 2, False), "src/alone.py": (0, 1, True)}, rows
    assert h["untested_hotspots"] == ["src/alone.py"]


def test_a_part_of_the_map_counts_its_functions_the_tests_reach(tmp_path):
    from lynx.graph.architecture import Rollup
    nodes = {n["id"]: n for n in Rollup(_graph(tmp_path, FILES, CALLS), tmp_path).view("src")["nodes"]}
    assert (nodes["src/deep.py"]["tested"], nodes["src/deep.py"]["functions"]) == (2, 3)
    assert (nodes["src/alone.py"]["tested"], nodes["src/alone.py"]["functions"]) == (0, 1)
