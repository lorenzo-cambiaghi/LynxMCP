"""Which code the tests reach, read from the call graph: no test is run.

Every function in a test file is a start; what it calls, and what that
calls, up to a few calls away, is reached. It is an inference, and is
named so wherever it is shown: a call the graph could not bind is missed,
and a function a test reaches is not proof that the test checks it. It is
still the answer most repositories have, since most never produce a
coverage report, and it is free.
"""
from __future__ import annotations

import os

from .file_kinds import is_test_path

DEPTH = 4


def _rel(path: str, root: str):
    try:
        rel = os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        return None
    return None if rel.startswith("..") else rel


def reached_by_tests(G, root: str, depth: int = DEPTH) -> set:
    """The function nodes outside test files that a test function reaches
    through `calls` within `depth` calls."""
    root = os.path.normpath(os.path.abspath(str(root)))
    tests, in_tests = [], set()
    for n, d in G.nodes(data=True):
        if d.get("kind") != "function" or not d.get("file"):
            continue
        rel = _rel(d["file"], root)
        if rel is not None and is_test_path(rel):
            tests.append(n)
            in_tests.add(n)
    seen = set(tests)
    frontier = tests
    for _ in range(depth):
        nxt = []
        for n in frontier:
            for _, m, e in G.out_edges(n, data=True):
                if e.get("relation") == "calls" and m not in seen:
                    seen.add(m)
                    nxt.append(m)
        if not nxt:
            break
        frontier = nxt
    return {n for n in seen - in_tests if G.nodes[n].get("kind") == "function"}


def tests_reaching(G, nodes, root: str, depth: int = DEPTH, limit: int = 3) -> list:
    """The test functions that reach any of `nodes` through `calls` within
    `depth` calls, nearest first: [{label, file, depth}]."""
    root = os.path.normpath(os.path.abspath(str(root)))
    seen = set(nodes)
    frontier = [n for n in nodes if n in G]
    found = []
    for d in range(1, depth + 1):
        nxt = []
        for n in frontier:
            for m, _, e in G.in_edges(n, data=True):
                if e.get("relation") != "calls" or m in seen:
                    continue
                seen.add(m)
                nxt.append(m)
                md = G.nodes[m]
                rel = _rel(md.get("file") or "", root) if md.get("file") else None
                if md.get("kind") == "function" and rel is not None and is_test_path(rel):
                    found.append({"label": md.get("label"), "file": rel, "depth": d})
        if not nxt:
            break
        frontier = nxt
    found.sort(key=lambda t: (t["depth"], t["file"], t["label"] or ""))
    return found[:limit]
