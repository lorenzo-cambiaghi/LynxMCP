"""Where a function's path forks, counted from the syntax tree for every
language the graph reads (graph/extractor.py, `branches` on function nodes)."""
from __future__ import annotations

from pathlib import Path

import pytest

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


# One function per grammar, with every construct its language forks on. The
# default of a multi-way branch (`default`, `else ->`, `_ =>`) is the path
# taken when no case is: no fork of its own.
GRAMMARS = {
    # if, guard, for, while, repeat-while, two cases, &&, ||, ??, catch, a
    # ternary; Swift's `do` is a block for catch, not a loop: 12.
    ".swift": ("func f(a: Int, b: Int?) -> Int {\n"
               "  if a > 0 { }\n  guard a < 9 else { return 0 }\n  for i in 0..<a { }\n"
               "  while a > 1 { }\n  repeat { } while a > 2\n"
               "  switch a { case 1: break\n case 2: break\n default: break }\n"
               "  let c = a > 1 && a < 5\n  let d = a > 1 || a < 5\n  let e = b ?? 3\n"
               "  do { try g() } catch { }\n  return a > 0 ? 1 : 2\n}\n", 12),
    # if, for, while, do-while, two cases with colons, two with arrows, &&,
    # catch, a ternary: 11.
    ".java": ("class C { int f(int a) {\n"
              "  if (a > 0) { }\n  for (int i = 0; i < a; i++) { }\n  while (a > 1) { }\n  do { } while (a > 2);\n"
              "  switch (a) { case 1: break; case 2: break; default: break; }\n"
              "  int r = switch (a) { case 1 -> 1; case 2 -> 2; default -> 0; };\n"
              "  boolean c = a > 1 && a < 5;\n  try { } catch (Exception e) { }\n  return a > 0 ? 1 : 2;\n} }\n", 11),
    # if, for, while, do-while, two when entries, &&, ?:, catch: 9.
    ".kt": ("fun f(a: Int, b: Int?): Int {\n"
            "  if (a > 0) { }\n  for (i in 0..a) { }\n  while (a > 1) { }\n  do { } while (a > 2)\n"
            "  when (a) { 1 -> {} \n 2 -> {} \n else -> {} }\n"
            "  val c = a > 1 && a < 5\n  val e = b ?: 3\n  try { } catch (e: Exception) { }\n  return a\n}\n", 9),
    # if, elif, for, while, the for and the if of a comprehension, and,
    # except, a conditional expression: 9.
    ".py": ("def f(a, xs):\n    if a:\n        pass\n    elif a > 1:\n        pass\n"
            "    for x in xs:\n        pass\n    while a:\n        pass\n"
            "    ys = [x for x in xs if x > 0]\n    c = a and xs\n"
            "    try:\n        pass\n    except E:\n        pass\n    return 1 if a else 2\n", 9),
    # if, for, while, loop, two match arms, &&: 7.
    ".rs": ("fn f(a: i32) -> i32 {\n  if a > 0 { }\n  for i in 0..a { }\n  while a > 1 { }\n  loop { break; }\n"
            "  match a { 1 => {}, 2 => {}, _ => {} }\n  let c = a > 1 && a < 5;\n  a\n}\n", 7),
    # if, for, while, do-while, two cases, &&, catch, a ternary: 9.
    ".cpp": ("int f(int a) {\n  if (a > 0) { }\n  for (int i = 0; i < a; i++) { }\n  while (a > 1) { }\n"
             "  do { } while (a > 2);\n  switch (a) { case 1: break; case 2: break; default: break; }\n"
             "  bool c = a > 1 && a < 5;\n  try { } catch (...) { }\n  return a > 0 ? 1 : 2;\n}\n", 9),
    # if, foreach, two switch sections, two switch arms, ??, catch, a ternary: 9.
    ".cs": ("class C { int F(int a, int? b) {\n  if (a > 0) { }\n  foreach (var x in new int[0]) { }\n"
            "  switch (a) { case 1: break; case 2: break; default: break; }\n"
            "  var r = a switch { 1 => 1, 2 => 2, _ => 0 };\n  var e = b ?? 3;\n"
            "  try { } catch (System.Exception) { }\n  return a > 0 ? 1 : 2;\n} }\n", 9),
    # if, for, two cases, &&: 5.
    ".go": ("package m\nfunc f(a int) int {\n  if a > 0 { }\n  for i := 0; i < a; i++ { }\n"
            "  switch a { case 1:\n case 2:\n default: }\n  c := a > 1 && a < 5\n  _ = c\n  return a\n}\n", 5),
    # if, for..of, while, two cases, &&, ??, catch, a ternary: 9.
    ".ts": ("function f(a: number, b?: number): number {\n  if (a > 0) { }\n  for (const x of [1]) { }\n"
            "  while (a > 1) { }\n  switch (a) { case 1: break; case 2: break; default: break; }\n"
            "  const c = a > 1 && a < 5;\n  const e = b ?? 3;\n  try { } catch (e) { }\n"
            "  return a > 0 ? 1 : 2;\n}\n", 9),
}


@pytest.mark.parametrize("ext", sorted(GRAMMARS))
def test_every_grammar_counts_its_forks_and_not_its_defaults(ext, tmp_path):
    from lynx.graph.extractor import extract_file
    code, want = GRAMMARS[ext]
    path = tmp_path / ("f" + ext)
    path.write_text(code, encoding="utf-8")
    res = extract_file(str(path), code)
    if res is None:
        pytest.skip(f"no grammar for {ext}")
    assert [n.get("branches") for n in res["nodes"] if n.get("kind") == "function"] == [want]


@pytest.mark.parametrize("name, src", [
    ("mod.c", "void f(void) { g(); }\nstatic int *h(int a) { f(); return 0; }\n"),
    ("mod.cpp", "int A::m(int x) { return x; }\nint& r() { static int v; return v; }\n"
                "class B { void in() { r(); } };\n"),
])
def test_c_and_cpp_functions_are_named_through_their_declarators(tmp_path, name, src):
    from lynx.graph.extractor import extract_file
    path = tmp_path / name
    path.write_text(src, encoding="utf-8")
    got = extract_file(str(path), src)
    labels = sorted(n["label"] for n in got["nodes"] if n.get("kind") == "function" or n.get("type") == "function")
    assert labels == (["f", "h"] if name == "mod.c" else ["A.m", "B.in", "r"])
    assert len([e for e in got["edges"] if e["relation"] == "calls"]) == 1, "the call finds its function by name"


def test_cpp_definitions_keep_their_class_and_distinct_names_stay_distinct(tmp_path):
    from lynx.graph.extractor import extract_file
    src = ("A::A() {}\nA::~A() {}\nbool A::operator==(const A& o) const { return true; }\n"
           "int A::operator + (int a) { return a; }\ntemplate <typename T> void Box<T>::put(T x) {}\n"
           "void B::put(int x) {}\nint (*pick(int x))(double) { return 0; }\nvoid ns::C::run() {}\n"
           "struct S { operator bool() const { return true; } operator int*() const { return 0; } };\n"
           "int tag [[gnu::unused]] (int x) { return x; }\n")
    path = tmp_path / "a.cpp"
    path.write_text(src, encoding="utf-8")
    fns = [n for n in extract_file(str(path), src)["nodes"] if n.get("kind") == "function"]
    assert sorted(n["label"] for n in fns) == ["A.A", "A.operator+", "A.operator==", "A.~A", "B.put", "Box.put",
                                               "S.operator bool", "S.operator int*", "ns.C.run", "pick", "tag"]
    assert len({n["id"] for n in fns}) == len(fns), "no function's node replaces another's"
