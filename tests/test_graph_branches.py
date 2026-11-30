"""Where a function's path forks, counted from the syntax tree for every
language the graph reads (graph/extractor.py, `branches` on function nodes)."""
from __future__ import annotations

from pathlib import Path

FILES = {
    # if, and, elif, for, while, except, a conditional expression, and the
    # if of `inner`, which the graph keeps no node of: 8.
    "a.py": ("def f(x, y):\n"
             "    if x and y:\n        pass\n"
             "    elif x:\n        pass\n"
             "    for i in x:\n        while i:\n            break\n"
             "    try:\n        pass\n    except ValueError:\n        pass\n"
             "    def inner():\n        if x:\n            pass\n"
             "    return 1 if y else 2\n"),
    # if, ||, for..of, two cases, catch, a ternary: 7.
    "b.js": ("function g(a, b) {\n"
             "  if (a || b) {}\n"
             "  for (const x of a) {}\n"
             "  switch (a) { case 1: break; case 2: break; }\n"
             "  try {} catch (e) {}\n"
             "  return a ? 1 : 2;\n}\n"),
    # if, &&, foreach, two switch sections, ??, catch: 7.
    "C.cs": ("public class C {\n  public int H(int a, int[] xs, int? n) {\n"
             "    if (a > 0 && a < 9) { }\n"
             "    foreach (var x in xs) { }\n"
             "    switch (a) { case 1: break; case 2: break; }\n"
             "    var b = n ?? 0;\n"
             "    try { } catch (System.Exception) { }\n"
             "    return b;\n  }\n}\n"),
}


def test_branches_are_counted_alike_in_python_javascript_and_csharp(tmp_path):
    code = tmp_path / "code"
    for rel, text in FILES.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    from lynx.graph import GraphLayer
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code,
                       supported_extensions=[".py", ".js", ".cs"])
    layer.rebuild(force=True)
    got = {d["label"]: d.get("branches") for _, d in layer.graph.nodes(data=True) if d.get("kind") == "function"}
    assert got == {"f": 8, "g": 7, "C.H": 7}, got
