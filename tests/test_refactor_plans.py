"""Refactoring plans (lynx/refactor_plans.py): how each one reads the code
and the graph. Thresholds are lowered through the module, so tuning them
breaks nothing here."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lynx import findings as fd
from lynx import health
from lynx import refactor_plans as rp

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


def _repo(tmp_path, files: dict):
    from lynx.graph import GraphLayer
    from lynx.history import GitHistory
    root = tmp_path / "proj"
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=root,
                       supported_extensions=sorted({Path(r).suffix for r in files}))
    layer.rebuild(force=True)
    G = layer.graph
    return root, G, GitHistory(root, tmp_path / "h.sqlite"), fd.Store(tmp_path / "store")


def _plans(root, G, h, store, **kw):
    return health.report(lambda: contextlib.nullcontext(G), str(root), h, store, view="plans", limit=40, **kw)


def _parse_class(src: bytes, lang: str):
    from lynx.chunking import _get_parser
    fn_types, containers = rp._rules(lang)
    tree = _get_parser(lang).parse(src).root_node
    cls = next(n for n in rp._walk(tree) if n.type in containers)
    return rp._class_members(cls, fn_types, containers, lang == "c_sharp")


def test_methods_group_by_the_fields_they_share_and_a_constructor_stands_apart():
    py = (b"class Shop:\n    def __init__(self):\n        self.cart = []\n        self.stock = {}\n"
          b"        self.mail = None\n        self.log = []\n"
          b"    def add(self, x):\n        self.cart.append(x)\n    def total(self):\n        return sum(self.cart)\n"
          b"    def restock(self, k):\n        self.stock[k] = 1\n    def left(self, k):\n"
          b"        return self.stock[k] + self.helper()\n    def helper(self):\n        return 0\n")
    methods, fields, uses = _parse_class(py, "python")
    assert fields == {"cart", "stock", "mail", "log"}
    groups, apart = rp._groups_by_fields(methods, fields, uses, "Shop")
    assert groups == [(["helper", "left", "restock"], ["stock"]), (["add", "total"], ["cart"])], \
        "a call joins helper to left; the constructor would join them all"
    assert apart == ["__init__"]
    cs = (b"class Shop {\n  List<int> cart; Dictionary<string,int> stock;\n"
          b"  void Add(int x) { cart.Add(x); }\n  int Total() { return cart.Count; }\n"
          b"  void Restock(string k) { stock[k] = 1; }\n  int Left(string k) { return this.stock[k]; }\n}\n")
    methods, fields, uses = _parse_class(cs, "c_sharp")
    groups, _apart = rp._groups_by_fields(methods, fields, uses, "Shop")
    assert sorted(g[0] for g in groups) == [["Add", "Total"], ["Left", "Restock"]], \
        "in C# a bare field name is a field"


def test_an_extracted_block_takes_what_it_reads_from_before_and_returns_what_is_read_after(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "EXTRACT_MIN_LINES", 3)
    src = ("def f(items, k):\n    total = 0\n    scale = k * 2\n\n"
           "    # sum the scaled items\n    for i in items:\n        total += i * scale\n        seen = i\n"
           "    unused = seen\n\n    def inner(q):\n        seen = q\n        b = seen\n        c = b\n        return c\n\n"
           "    return total + inner(1)\n")
    (tmp_path / "m.py").write_text(src, encoding="utf-8")
    view = {"files": {"m.py": {"abs": str(tmp_path / "m.py"), "lang": "python", "functions": [], "classes": []}}}
    p = rp.extract_method(None, str(tmp_path), {"id": "x", "path": "m.py", "line": 1, "symbol": "f"}, view, {})
    assert (p["line"], p["inputs"], p["outputs"]) == (6, ["items", "scale", "total"], ["total"]), \
        "the loop block: the nested def is no block, and its names are its own"
    assert "sum the scaled items" in p["steps"][0]


@needs_git
def test_plans_for_a_large_class_a_large_file_a_circle_and_a_misplaced_method(tmp_path, monkeypatch):
    monkeypatch.setattr(fd, "GOD_CLASS", (3, 100))
    monkeypatch.setattr(fd, "LARGE_FILE", (10, 1000))
    monkeypatch.setattr(rp, "SPLIT_MIN_LINES", 2)
    shop = ("class Shop:\n    def __init__(self):\n        self.cart = []\n        self.stock = {}\n"
            "    def add(self, x):\n        self.cart.append(x)\n    def total(self):\n        return sum(self.cart)\n"
            "    def restock(self, k):\n        self.stock[k] = 1\n    def left(self, k):\n        return self.stock[k]\n")
    tools = ("def parse(text):\n    return clean(text)\n\n\ndef clean(text):\n    return text.strip()\n\n\n"
             "def draw(x):\n    return paint(x)\n\n\ndef paint(x):\n    return x\n\n\ndef main():\n    return 0\n")
    a = "from app.b import pong, pong2\n\n\ndef ping():\n    return pong() + pong2()\n"
    b = ("from app.a import ping\n\n\ndef pong():\n    return 1\n\n\ndef pong2():\n    return 2\n\n\n"
         "def again():\n    return ping()\n")
    other = ("class Ledger:\n    def one(self):\n        return 1\n    def two(self):\n        return 2\n"
             "    def three(self):\n        return 3\n\n\n"
             "class Clerk:\n    def tally(self, led: Ledger):\n        return led.one() + led.two() + led.three()\n")
    caller = "from app.shop import Shop\n\n\ndef buy():\n    s = Shop()\n    s.add(1)\n    return s.total()\n"
    root, G, h, store = _repo(tmp_path, {"app/shop.py": shop, "app/tools.py": tools, "app/a.py": a, "app/b.py": b,
                                         "app/other.py": other, "app/caller.py": caller,
                                         "tests/test_shop.py": "from app.caller import buy\n\n\ndef test_buy():\n"
                                                               "    buy()\n"})
    out = _plans(root, G, h, store)
    by_kind = {}
    for p in out["plans"]:
        by_kind.setdefault(p["kind"], []).append(p)
    ec = next(p for p in by_kind["extract_class"] if p["symbol"] == "Shop")
    assert [g["methods"] for g in ec["groups"]] + [ec["keep"]["methods"]] in (
        [["add", "total"], ["left", "restock"]], [["left", "restock"], ["add", "total"]])
    assert {c["label"] for c in ec["callers"]["list"]} <= {"buy"}
    sf = next(p for p in by_kind["split_file"] if p["path"] == "app/tools.py")
    moved = [s for part in sf["parts"] for s in part["symbols"]]
    assert sorted(moved) in (["clean", "parse"], ["draw", "paint"]) and "main" not in moved, \
        "two groups of functions that call each other; the entry point stays"
    bc = by_kind["break_cycle"][0]
    assert bc["link"] == ["app/b.py", "app/a.py"], "one reference back, against two: the weakest link"
    assert [(r["from"], r["to"]) for r in bc["refs"] if r["relation"] == "calls"] == [("again", "ping")]
    mm = by_kind["move_method"][0]
    assert (mm["symbol"], mm["to"], mm["calls_there"]) == ("Clerk.tally", "Ledger", 3)
    marked = _plans(root, G, h, store, mark=f"{mm['id']} acknowledged wants a review")
    assert marked["marked"]["status"] == "acknowledged", "a plan no finding brings takes a mark too"
    gone = _plans(root, G, h, store, mark=f"{ec['id']} false_positive a facade on purpose")
    assert ec["id"] not in {p["id"] for p in gone["plans"]}, "the finding's mark holds for its plan"


def test_dead_code_becomes_one_plan_per_file_of_its_sure_symbols():
    dead = {"symbols": [{"label": "_old", "file": "a.py", "line": 9, "tier": "high"},
                        {"label": "_older", "file": "a.py", "line": 3, "tier": "high"},
                        {"label": "Public", "file": "b.py", "line": 1, "tier": "medium"}]}
    plans = rp.remove_dead(dead)
    assert [(p["path"], [s["label"] for s in p["symbols"]]) for p in plans] == [("a.py", ["_older", "_old"])], \
        "a public name may be used from outside: no plan to delete it"


@needs_git
def test_the_command_line_prints_the_plans(tmp_path, capsys, monkeypatch):
    from lynx import cli
    monkeypatch.setattr(fd, "LARGE_FILE", (10, 1000))
    monkeypatch.setattr(rp, "SPLIT_MIN_LINES", 2)
    tools = ("def parse(text):\n    return clean(text)\n\n\ndef clean(text):\n    return text.strip()\n\n\n"
             "def draw(x):\n    return paint(x)\n\n\ndef paint(x):\n    return x\n")
    root, _G, _h, _s = _repo(tmp_path, {"app/tools.py": tools})
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "storage"), "sources": {
        "app": {"type": "codebase", "path": str(root), "supported_extensions": [".py"],
                "graph": {"enabled": True}, "git_integration": {"enabled": True}}}}), encoding="utf-8")
    shutil.copytree(tmp_path / "graph", tmp_path / "storage" / "app" / "graph")
    assert cli.main(["health", "--config", str(cfg), "--view", "plans"]) == 0
    text = capsys.readouterr().out
    assert "refactoring plans" in text and "Split app/tools.py" in text and "1) " in text


# Each sample: a function whose block sits between the lines that hold
# `BEGIN` and `END` (as comments of the language), with what it must take
# and give back.
_IO = {
    "c_sharp": ("class A {\n  int F(int seed) {\n    int count = seed;\n    int parsed = 0;\n    // BEGIN\n"
                "    count++;\n    int.TryParse(\"1\", out var val);\n    int.TryParse(\"2\", out parsed);\n"
                "    Use(ref seed);\n    // END\n    return count + val + parsed + seed;\n  }\n}\n",
                ["count", "seed"], ["count", "parsed", "seed", "val"]),
    "javascript": ("function f(obj, seed) {\n  let count = seed;\n  // BEGIN\n  const { alpha, beta: b2 } = obj;\n"
                   "  count++;\n  // END\n  return alpha + b2 + count + ({ alpha }).alpha;\n}\n",
                   ["count", "obj"], ["alpha", "b2", "count"]),
    "rust": ("fn f(seed: i32) -> i32 {\n  let base = seed + 1;\n  // BEGIN\n  let (x, y) = (base, base + 1);\n"
             "  let h = x + 7;\n  // END\n  x + y + h\n}\n", ["base"], ["h", "x", "y"]),
    "go": ("package p\nfunc f(seed int) int {\n  g := seed\n  // BEGIN\n  h := g + 7\n  a, b := 1, 2\n  g++\n"
           "  // END\n  return h + a + b + g\n}\n", ["g"], ["a", "b", "g", "h"]),
    "kotlin": ("fun f(seed: Int): Int {\n  var count = seed\n  // BEGIN\n  val h = count + 7\n  count++\n  // END\n"
               "  return h + count\n}\n", ["count"], ["count", "h"]),
    "python": ("def f(ctx, seed, xs):\n    # BEGIN\n    with ctx as fh:\n        data = fh.read() + seed\n    a, b = 1, 2\n"
               "    if (n := len(xs)) > 0:\n        pass\n    # END\n    return data + a + b + n\n",
               ["ctx", "seed", "xs"], ["a", "b", "data", "n"]),
}


@pytest.mark.parametrize("lang", sorted(_IO))
def test_the_inputs_and_outputs_of_a_block_in_each_language(lang):
    from lynx.chunking import _get_parser
    src, inputs, outputs = _IO[lang]
    data = src.encode()
    lines = src.splitlines(keepends=True)
    first = next(i for i, ln in enumerate(lines) if "BEGIN" in ln) + 1
    last = next(i for i, ln in enumerate(lines) if "END" in ln)
    a = len("".join(lines[:first]).encode())
    z = len("".join(lines[:last]).encode())
    fn_types, _c = rp._rules(lang)
    root = _get_parser(lang).parse(data).root_node
    fn = next(rp._node_at(root, fn_types, i + 1) for i, ln in enumerate(lines)
              if rp._node_at(root, fn_types, i + 1) is not None)
    assert rp.block_io(fn, a, z, fn_types) == (inputs, outputs)


@needs_git
def test_the_dead_code_of_the_plans_is_read_with_the_graph_not_held(tmp_path):
    root, G, h, store = _repo(tmp_path, {"app/a.py": "def _old():\n    return 1\n\n\ndef used():\n    return 2\n"})
    held = []

    @contextlib.contextmanager
    def hold():
        held.append(True)
        try:
            yield G
        finally:
            held.pop()

    calls = []

    def dead_code(target):
        calls.append(bool(held))
        return {"symbols": [{"label": "_old", "file": "app/a.py", "line": 1, "tier": "high"}]}

    out = health.report(hold, str(root), h, store, view="plans", limit=40, dead_code=dead_code)
    plan = next(p for p in out["plans"] if p["kind"] == "remove_dead_code")
    health.report(hold, str(root), h, store, view="plans", dead_code=dead_code, mark=f"{plan['id']} acknowledged")
    assert calls and not any(calls), "every file is read first, the graph held only for what reads it"
