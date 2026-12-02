"""Findings (lynx/findings.py) and the health queue (lynx/health.py): what
each rule reads from the syntax tree, the ids, the cache, the marks, the
buckets and the check of a rule against size. Thresholds come from the
module, so tuning them breaks nothing here."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import networkx as nx
import pytest

from lynx import findings as fd
from lynx import health

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _fn(facts, name):
    return next(f for f in facts["functions"] if f["name"] == name)


def _rules(f):
    return {r for r, _t, _l in f["hits"]}


def test_parameters_nesting_and_empty_catches_read_alike_in_each_language():
    py = fd.file_facts(b"def f(self, a, b=1, *c, **d):\n"
                       b"    if a:\n        pass\n    elif b:\n        if c:\n            pass\n"
                       b"    try:\n        x()\n    except E:\n        pass\n"
                       b"    try:\n        y()\n    except E:\n        # expected: the file may be gone\n"
                       b"        pass\n", "python")
    f = _fn(py, "f")
    assert f["params"] == 4, "self is no parameter"
    assert f["nest"] == 2, "an elif chain is one level, the if inside it the second"
    assert f["swallowed"] == [9], "a comment says the silence is meant"
    cs = fd.file_facts(b"class A {\n  void F(int a, string b) {\n    if (a > 0) { } else if (b != null) {\n"
                       b"      if (a > 1) { foreach (var i in b) { } } }\n    try { X(); } catch (E e) { }\n  }\n}\n",
                       "c_sharp")
    f = _fn(cs, "F")
    assert (f["params"], f["nest"], f["swallowed"]) == (2, 3, [5])
    assert cs["classes"] == [{"s": 1, "e": 7, "name": "A", "methods": 1}]
    js = fd.file_facts(b"function f(a, b) {\n  try { x(); } catch (e) { }\n}\n", "javascript")
    assert (_fn(js, "f")["params"], _fn(js, "f")["swallowed"]) == (2, [2])


# Each sample: a function of two parameters, an `if` inside an `if` (two
# levels), and an empty catch where the language has one, on the line given.
_SAMPLES = {
    "kotlin": ("class A {\n  fun f(a: Int, b: Int = 2) {\n    if (a > 0) {\n      if (b > 0) { g() }\n    }\n"
               "    try { g() } catch (e: Exception) { }\n  }\n}\n", "f", 6),
    "objc": ("@implementation A\n- (void)f:(int)a b:(int)b {\n  if (a) {\n    if (b) { g(); }\n  }\n"
             "  @try { g(); } @catch (NSException *e) { }\n}\n@end\n", "f", 6),
    "c": ("void f(int a, int b) {\n  if (a) {\n    if (b) { g(); }\n  }\n}\n", "f", None),
    "cpp": ("int *A::f(int a, int b) {\n  if (a) {\n    if (b) { g(); }\n  }\n  try { g(); } catch (...) { }\n"
            "  return 0;\n}\n", "A.f", 5),
    "ruby": ("class A\n  def f(a, b)\n    if a\n      if b\n        g\n      end\n    end\n    begin\n      g\n"
             "    rescue StandardError\n    end\n  end\nend\n", "f", 10),
    "swift": ("class A {\n  func f(a: Int, b: Int) {\n    if a > 0 {\n      if b > 0 { try? g() }\n    } else if b > 0 {\n"
              "      g()\n    } else if a > 2 {\n      g()\n    }\n    do { try g() } catch { }\n  }\n}\n", "f", 10),
    "scala": ("class A {\n  def f(a: Int, b: Int): Unit = {\n    if (a > 0) {\n      if (b > 0) { g() }\n    }\n"
              "    try { g() } catch { case _: Exception => }\n  }\n}\n", "f", 6),
    "lua": ("function f(a, b)\n  repeat\n    if b then g() end\n  until a\nend\n", "f", None),
}


@pytest.mark.parametrize("lang", sorted(_SAMPLES))
def test_every_grammar_gives_names_parameters_nesting_and_empty_catches(lang):
    src, name, catch_line = _SAMPLES[lang]
    f = _fn(fd.file_facts(src.encode(), lang), name)
    assert (f["params"], f["nest"]) == (2, 2), "an else if, Rust's x? and Swift's try are no level"
    assert f["swallowed"] == ([catch_line] if catch_line else [])


def test_cpp_functions_are_named_and_counted_through_references_and_function_pointers():
    facts = fd.file_facts(b"int&& rref(int x) { return 0; }\nint (*fp(int x, int y))(double) { return 0; }\n"
                          b"A::~A() {}\nbool A::operator==(const A& o) const { return true; }\n"
                          b"struct S { operator int*() const { return 0; } };\n"
                          b"int tag [[gnu::unused]] (int x, int y) { return x; }\n", "cpp")
    got = sorted((f["name"], f["params"]) for f in facts["functions"])
    assert got == [("A.operator==", 1), ("A.~A", 0), ("fp", 2), ("operator int*", 0), ("rref", 1), ("tag", 2)]


def test_the_code_inside_a_template_string_is_read():
    for lang in ("javascript", "typescript"):
        facts = fd.file_facts(b"function f(a) {\n  for (const x of a) {\n    const s = `n ${JSON.parse(x)}`;\n"
                              b"    const t = `JSON.parse(${x})`;\n  }\n}\n", lang)
        assert _fn(facts, "f")["hits"] == [["json_in_loop", "JSON.parse", 3]], lang


def test_a_loop_rule_reads_the_loop_body_not_its_iterable_nor_a_comment_or_string():
    py = fd.file_facts(b"import re\n\ndef f(db, rows):\n"
                       b"    for row in db.execute('select 1'):\n        s = 're.compile(x)'  # re.compile(y)\n"
                       b"    for r in rows:\n        db.execute('insert')\n        p = re.compile('a')\n"
                       b"    while cur.execute('x'):\n        pass\n", "python")
    hits = _fn(py, "f")["hits"]
    assert sorted((r, ln) for r, _t, ln in hits) == [("query_in_loop", 7), ("query_in_loop", 9),
                                                     ("regex_in_loop", 8)], \
        "read once as an iterable, no finding; a while condition repeats, a finding"


def test_frame_rules_only_in_per_frame_methods_and_blocking_only_in_async_code():
    cs = fd.file_facts(b"using System.Linq;\nclass P : MonoBehaviour {\n"
                       b"  void Update() { var r = GetComponent<Rigidbody>(); var l = new List<int>();\n"
                       b"    var n = items.Where(x => x).ToList(); var p = Resources.Load<GameObject>(\"p\"); }\n"
                       b"  void Awake() { var r = GetComponent<Rigidbody>(); }\n"
                       b"  async Task Go() { var v = Fetch().Result; }\n  void Sync() { var v = Fetch().Result; }\n}\n",
                       "c_sharp")
    assert _rules(_fn(cs, "Update")) == {"lookup_per_frame", "alloc_per_frame", "linq_per_frame", "load_per_frame"}
    assert not _fn(cs, "Awake")["hits"], "Awake runs once"
    assert _rules(_fn(cs, "Go")) == {"blocking_in_async"} and not _fn(cs, "Sync")["hits"]
    no_linq = fd.file_facts(b"class P {\n  void Update() { var n = items.Where(x => x); }\n}\n", "c_sharp")
    assert not _fn(no_linq, "Update")["hits"], "Where without System.Linq is someone's own method"
    gd = fd.file_facts(b"func _process(delta):\n\tvar n = get_node(\"A\")\n\tvar s = preload(\"res://a.tscn\")\n"
                       b"\tvar t = load(\"res://b.tscn\")\n\nfunc _ready():\n\tvar n = get_node(\"A\")\n", "gdscript")
    assert {(r, t) for r, t, _ in _fn(gd, "_process")["hits"]} == {("lookup_per_frame", "get_node"),
                                                                   ("load_per_frame", "load")}
    assert not _fn(gd, "_ready")["hits"]


def _view(root: Path, files: dict, lang="python"):
    """A graph view of files written under root: one function node per
    function the parse finds, with its lines."""
    view = {"root": str(root), "files": {}, "imports": set(), "weight": {}}
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
        fx = fd.file_facts(text.encode("utf-8"), lang)
        view["files"][rel] = {"abs": str(root / rel), "lang": lang, "classes": [],
                              "functions": [(f["s"], f["e"], f["name"], f"{rel}::{f['name']}")
                                            for f in fx["functions"]]}
    return view


def _deep(name, depth):
    body, pad = "", "    "
    for i in range(depth):
        body += f"{pad}if a{i}:\n"
        pad += "    "
    return f"def {name}(a0, a1, a2, a3, a4, a5, a6, a7):\n{body}{pad}return 1\n"


def test_ids_survive_lines_added_above_and_the_cache_parses_only_what_changed(tmp_path):
    view = _view(tmp_path, {"m.py": _deep("f", fd.DEEP_NESTING[0])})
    store = fd.Store(tmp_path / "store")
    facts, info = fd.scan(view, store)
    assert (info["parsed"], info["cached"]) == (1, 0)
    first = {(f["rule"], f["id"], f["line"]) for f in fd.detect(view, facts)}
    assert {r for r, _, _ in first} >= {"deep_nesting"}
    view = _view(tmp_path, {"m.py": "import os\n\n\n" + _deep("f", fd.DEEP_NESTING[0])})
    facts, info = fd.scan(view, store)
    assert (info["parsed"], info["cached"]) == (1, 0), "the file changed"
    again = {(f["rule"], f["id"], f["line"]) for f in fd.detect(view, facts)}
    assert {(r, i) for r, i, _ in again} == {(r, i) for r, i, _ in first}, "same ids"
    assert {ln for _, _, ln in again} != {ln for _, _, ln in first}, "new lines"
    facts, info = fd.scan(view, store)
    assert (info["parsed"], info["cached"]) == (0, 1)


def test_a_cached_file_of_another_version_is_parsed_again(tmp_path, monkeypatch):
    view = _view(tmp_path, {"m.py": "def f():\n    return 1\n"})
    store = fd.Store(tmp_path / "store")
    fd.scan(view, store)
    monkeypatch.setattr(fd, "VERSION", fd.VERSION + 1)
    assert fd.scan(view, store)[1]["parsed"] == 1


def test_a_repeated_block_is_one_finding_per_other_place_and_never_overlaps_itself(tmp_path):
    block = "".join(f"    total_{i} = compute_{i}(items, offset + {i})\n" for i in range(fd.DUP_MIN_LINES + 2))
    view = _view(tmp_path, {"a.py": "def a(items, offset):\n" + block,
                            "b.py": "def b(items, offset):\n" + block,
                            "c.py": "def c(items, offset):\n" + block,
                            "d.py": "def d(items, offset):\n" + "    x = make(items, offset)\n"
                                                                "    y = take(items, offset)\n" * 12})
    facts, _ = fd.scan(view, fd.Store(tmp_path / "store"))
    dups = [f for f in fd.detect(view, facts) if f["rule"] == "duplicated_block"]
    assert sorted((f["path"], f["other"].split(":")[0]) for f in dups) == [("a.py", "b.py"), ("a.py", "c.py")], \
        "three places: two findings, each paired with the first; a line repeating itself is no block"
    n = fd.DUP_MIN_LINES + 2
    assert all(f["lines"] == n and f["message"].startswith(f"{n} lines at a.py:2-{n + 1} ") for f in dups), \
        "the whole block, measured line by line from where the fingerprints met"
    # the first shared fingerprint in the middle of a block: measured backwards too
    long = "".join(f"    total_{i} = compute_{i}(items, offset + {i})\n" for i in range(3 * fd.DUP_MIN_LINES))
    view = _view(tmp_path / "long", {"e.py": "def e(items, offset):\n" + long,
                                     "f.py": "def f(items, offset):\n    head = 1\n" + long})
    facts, _ = fd.scan(view, fd.Store(tmp_path / "store2"))
    assert [f["lines"] for f in fd.detect(view, facts) if f["rule"] == "duplicated_block"] == [3 * fd.DUP_MIN_LINES]


def test_files_importing_each_other_are_a_circle_and_calls_both_ways_are_not():
    view = {"files": {}, "imports": {("a.py", "b.py"), ("b.py", "a.py"), ("b.py", "c.py")},
            "weight": {("a.py", "b.py"): 3, ("b.py", "a.py"): 1, ("b.py", "c.py"): 1}}
    got = fd._cycles(view)
    assert [f["files"] for f in got] == [["a.py", "b.py"]]
    assert "b.py -> a.py (1 reference)" in got[0]["message"], "the weakest link"
    view = {"files": {}, "imports": set(), "weight": {("a.py", "b.py"): 5, ("b.py", "a.py"): 5}}
    assert fd._cycles(view) == []


def _finding(fid, rule="deep_nesting", severity="medium", path="a.py", node="n"):
    return {"id": fid, "rule": rule, "severity": severity, "path": path, "line": 1, "symbol": "f",
            "message": "m", "node": node}


def test_the_queue_puts_changing_code_first_and_follows_the_marks():
    found = [_finding("hot"), _finding("cold", path="old.py"), _finding("low", severity="low"),
             _finding("ack"), _finding("fp"), _finding("res")]
    marks = {"ack": {"status": "acknowledged"}, "fp": {"status": "false_positive"}, "res": {"status": "resolved"}}
    q = health.fix_first(found, {"a.py": (5, 1)}, reached={"n"}, marks=marks)
    assert [i["id"] for i in q["now"]] == ["hot", "res"] and q["now"][1]["status"] == "resolved", \
        "marked resolved and still found: back in the queue, said so"
    assert [i["id"] for i in q["next"]] == ["low"]
    assert sorted(i["id"] for i in q["later"]) == ["ack", "cold"], "acknowledged, or code nobody changes"
    assert all(i["id"] != "fp" for b in ("now", "next", "later") for i in q[b])
    untested = health.fix_first([_finding("u", node="m")], {"a.py": (5, 1)}, reached={"n"}, marks={})["now"][0]
    assert untested["untested"] and untested["priority"] > q["now"][0]["priority"], "no test reaches it: first"


def test_a_rule_says_when_it_does_no_better_than_size():
    sizes = {f"f{i}.py": 1000 - i for i in range(40)}
    recent = {p: (3, 1 if i < 10 else 0) for i, p in enumerate(sizes)}
    big = [_finding(f"x{i}", rule="large_file", path=f"f{i}.py") for i in range(8)]
    small = [_finding(f"y{i}", rule="swallowed_exception", path=f"f{i}.py") for i in (3, 5, 7, 8, 9)]
    checks = {c["rule"]: c for c in health.rule_checks(big + small, sizes, recent, 180)}
    assert not checks["large_file"]["beats_size"], "it flags the largest files: size alone"
    assert checks["swallowed_exception"]["lift"] > 1


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


@needs_git
def test_report_marks_by_id_and_the_queue_names_the_tests_to_run(tmp_path):
    from lynx.graph import GraphLayer
    from lynx.history import GitHistory
    root = tmp_path / "proj"
    (root / "app").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "app" / "m.py").write_text(_deep("f", fd.DEEP_NESTING[0]) + "\n\ndef g():\n    return f(*range(8))\n",
                                       encoding="utf-8")
    (root / "tests" / "test_m.py").write_text("from app.m import g\n\n\ndef test_g():\n    g()\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=root, supported_extensions=[".py"])
    layer.rebuild(force=True)
    G = layer.graph
    hold = lambda: contextlib.nullcontext(G)  # noqa: E731
    store = fd.Store(tmp_path / "store")
    h = GitHistory(root, tmp_path / "h.sqlite")
    out = health.report(hold, str(root), h, store, view="queue")
    item = next(i for i in out["queue"]["now"] if i["rule"] == "deep_nesting")
    assert [t["label"] for t in item["tests"]] == ["test_g"], "test_g -> g -> f"
    with pytest.raises(ValueError):
        health.report(hold, str(root), h, store, mark="0000000000 acknowledged")
    out = health.report(hold, str(root), h, store, view="queue", mark=f"{item['id']} false_positive generated")
    assert out["marked"] == {"id": item["id"], "status": "false_positive", "note": "generated"}
    assert item["id"] not in {i["id"] for b in ("now", "next", "later") for i in out["queue"][b]}
    assert store.marks()[item["id"]]["rule"] == "deep_nesting"
    out = health.report(hold, str(root), h, store, view="findings", mark=f"{item['id']} open")
    assert item["id"] in {f["id"] for f in out["list"]} and not store.marks()


@needs_git
def test_the_command_line_shows_the_queue_and_marks(tmp_path, capsys):
    from lynx import cli
    from lynx.graph import GraphLayer
    root = tmp_path / "proj"
    (root / "app").mkdir(parents=True)
    (root / "app" / "m.py").write_text(_deep("f", fd.DEEP_NESTING[0]), encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "storage"), "sources": {
        "app": {"type": "codebase", "path": str(root), "supported_extensions": [".py"],
                "graph": {"enabled": True}, "git_integration": {"enabled": True}}}}), encoding="utf-8")
    GraphLayer(storage_dir=tmp_path / "storage" / "app" / "graph", codebase_path=root,
               supported_extensions=[".py"]).rebuild(force=True)
    assert cli.main(["health", "--config", str(cfg), "--view", "queue"]) == 0
    text = capsys.readouterr().out
    assert "what to fix first" in text and "First step:" in text
    assert cli.main(["health", "--config", str(cfg), "--view", "findings", "--json"]) == 0
    fid = json.loads(capsys.readouterr().out)["list"][0]["id"]
    assert cli.main(["health", "--config", str(cfg), "--mark", f"{fid} acknowledged"]) == 0
    assert f"Marked {fid} acknowledged." in capsys.readouterr().out
