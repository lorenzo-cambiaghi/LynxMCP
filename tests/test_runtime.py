"""Runtime evidence (lynx/runtime.py): each profile and timing format, how
a frame finds its function in the graph, the import, and what health does
with it."""
from __future__ import annotations

import cProfile
import json
from pathlib import Path

import networkx as nx
import pytest

from lynx import runtime as rt


def test_each_profile_format_gives_self_and_total_per_frame(tmp_path):
    col = rt.read_collapsed("main;run;parse 30\nmain;run 10\nmain;draw 5\n")["frames"]
    assert col[("parse", None, None)] == [30.0, 30.0] and col[("run", None, None)] == [10.0, 40.0]
    assert col[("main", None, None)] == [0.0, 45.0]
    ss = {"$schema": "https://www.speedscope.app/file-format-schema.json",
          "shared": {"frames": [{"name": "main", "file": "app/m.py", "line": 1}, {"name": "work", "file": "app/m.py",
                                                                                 "line": 5}]},
          "profiles": [{"type": "sampled", "unit": "milliseconds", "samples": [[0, 1], [0, 1], [0]],
                        "weights": [2, 3, 1]},
                       {"type": "evented", "unit": "milliseconds", "startValue": 0, "endValue": 10,
                        "events": [{"type": "O", "frame": 0, "at": 0}, {"type": "O", "frame": 1, "at": 2},
                                   {"type": "C", "frame": 1, "at": 6}, {"type": "C", "frame": 0, "at": 10}]}]}
    got = rt.read_speedscope(json.dumps(ss))["frames"]
    assert got[("work", "app/m.py", 5)] == [5 + 4, 5 + 4] and got[("main", "app/m.py", 1)] == [1 + 6, 6 + 10]
    cpu = {"nodes": [{"id": 1, "callFrame": {"functionName": "(root)", "url": "", "lineNumber": -1},
                      "children": [2]},
                     {"id": 2, "callFrame": {"functionName": "render", "url": "file:///web/view.js", "lineNumber": 9},
                      "children": []}],
           "samples": [2, 2, 1], "timeDeltas": [0, 1000, 2000]}
    got = rt.read_cpuprofile(json.dumps(cpu))["frames"]
    assert got[("render", "file:///web/view.js", 10)][0] == pytest.approx(3.0), "two samples: 1 ms and 2 ms"
    junit = ('<testsuite><testcase classname="tests.test_m" name="test_a" time="1.5"/>'
             '<testcase classname="tests.test_m" name="test_b" time="0.25"/></testsuite>')
    assert rt.read_junit(junit)["tests"] == {"tests.test_m.test_a": 1.5, "tests.test_m.test_b": 0.25}
    bdn = {"Benchmarks": [{"Type": "Pool", "Method": "Rent", "Statistics": {"Mean": 120.5}}]}
    assert rt.read_benchmarkdotnet("r.json", json.dumps(bdn))["benchmarks"] == {"Pool.Rent": 120.5}
    csv = "Method,Mean,Error\nRent,1.5 us,0.1 us\nReturn,12.0 ns,1 ns\n"
    assert rt.read_benchmarkdotnet("r.csv", csv)["benchmarks"] == {"Rent": 1500.0, "Return": 12.0}


def _busy(n):
    total = 0
    for i in range(n):
        total += i * i
    return total


def test_each_file_is_told_apart_by_its_content(tmp_path):
    files = {"a.folded": "main;run 3\n", "b.speedscope.json": json.dumps(
                 {"$schema": "https://www.speedscope.app/file-format-schema.json",
                  "shared": {"frames": []}, "profiles": []}),
             "c.cpuprofile": json.dumps({"nodes": [{"id": 1, "callFrame": {"functionName": "x"}}], "samples": []}),
             "d.xml": '<testsuites><testsuite><testcase name="t" time="1"/></testsuite></testsuites>',
             "e.json": json.dumps({"Benchmarks": []})}
    for name, text in files.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
    prof = cProfile.Profile()
    prof.runcall(_busy, 1000)
    prof.dump_stats(str(tmp_path / "f.prof"))
    got = {name: rt.detect(str(tmp_path / name)) for name in list(files) + ["f.prof"]}
    assert got == {"a.folded": "collapsed", "b.speedscope.json": "speedscope", "c.cpuprofile": "cpuprofile",
                   "d.xml": "junit", "e.json": "benchmarkdotnet", "f.prof": "pstats"}
    frames = rt.read_pstats(str(tmp_path / "f.prof"))["frames"]
    assert any(name == "_busy" and line == 46 for name, _f, line in frames), "cProfile's own file and line"


def _graph(root: Path):
    G = nx.DiGraph()
    for nid, label, rel, a, b in (("o", "Pool", "app/pool.py", 1, 40), ("r", "Pool.rent", "app/pool.py", 5, 12),
                                  ("p", "parse", "app/io.py", 1, 9), ("x1", "Cart.total", "app/cart.py", 1, 5),
                                  ("x2", "Bill.total", "app/bill.py", 1, 5)):
        G.add_node(nid, kind="function", label=label, file=str(root / rel), start_line=a, end_line=b)
    return G


def test_a_frame_finds_its_function_by_file_and_line_else_by_a_name_one_function_has(tmp_path):
    fns = rt.Functions(_graph(tmp_path), str(tmp_path))
    assert fns.tie("rent", "/ci/work/app/pool.py", 7)[2] == "Pool.rent", "the smallest function holding the line"
    assert fns.tie("app.io.parse", None, None)[2] == "parse"
    assert fns.tie("total", None, None) is None, "two functions are named total: no guess"
    assert fns.tie("Cart.total", None, None)[2] == "Cart.total"


def test_the_import_ties_the_time_and_health_ranks_hot_code_first(tmp_path):
    from lynx import health
    from lynx._format import _format_finding
    G = _graph(tmp_path)
    (tmp_path / "p.folded").write_text("main;Pool.rent 60\nmain;parse 30\nmain;json.loads 10\n", encoding="utf-8")
    store = tmp_path / "s" / "runtime.json"
    out = rt.import_reports([str(tmp_path / "p.folded")], G, str(tmp_path), store)
    assert [h["function"] for h in out["hot"]] == ["Pool.rent", "parse"] and out["untied_share"] == 0.1
    data = rt.load(store)
    assert rt.share_of(data, "app/pool.py", "Pool.rent") == pytest.approx(0.6)
    found = [{"id": i, "rule": "deep_nesting", "severity": "medium", "path": p, "line": 1, "symbol": s,
              "message": "m", "node": n} for i, p, s, n in (("a", "app/cart.py", "Cart.total", "x1"),
                                                            ("b", "app/pool.py", "Pool.rent", "r"))]
    q = health.fix_first(found, {"app/cart.py": (3, 0), "app/pool.py": (3, 0)}, reached={"x1", "r"}, marks={},
                         runtime=data)
    assert [i["id"] for i in q["now"]] == ["b", "a"], "the same finding in hot code first"
    assert "It takes 60.0% of the profiled time." in "\n".join(_format_finding(1, q["now"][0]))


def test_the_command_imports_shows_and_clears(tmp_path, capsys):
    from lynx import cli
    from lynx.graph import GraphLayer
    root = tmp_path / "proj"
    (root / "app").mkdir(parents=True)
    (root / "app" / "m.py").write_text("def rent():\n    return 1\n\n\ndef parse():\n    return 2\n",
                                       encoding="utf-8")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "storage"), "sources": {
        "app": {"type": "codebase", "path": str(root), "supported_extensions": [".py"],
                "graph": {"enabled": True}}}}), encoding="utf-8")
    GraphLayer(storage_dir=tmp_path / "storage" / "app" / "graph", codebase_path=root,
               supported_extensions=[".py"]).rebuild(force=True)
    (tmp_path / "p.folded").write_text("main;rent 3\nmain;parse 1\n", encoding="utf-8")
    assert cli.main(["runtime", "import", str(tmp_path / "p.folded"), "--config", str(cfg)]) == 0
    capsys.readouterr()
    assert cli.main(["runtime", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "2 functions tied" in out and "75.0%  rent" in out
    assert cli.main(["runtime", "clear", "--config", str(cfg)]) == 0
    capsys.readouterr()
    assert cli.main(["runtime", "--config", str(cfg)]) == 0
    assert "no runtime evidence" in capsys.readouterr().out


def test_odd_inputs_are_no_profile_no_crash_and_no_time_counted_twice(tmp_path):
    for name, text in {"run.log": "2026-12-01 INFO request completed 42\n2026-12-01 INFO done 7\n",
                       "notes.md": "# Report\nTotal items 5\n"}.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        assert rt.detect(str(tmp_path / name)) is None, name
    (tmp_path / "s.txt").write_text("main;run 3\nmain 1\n", encoding="utf-8")
    assert rt.detect(str(tmp_path / "s.txt")) == "collapsed"
    stray = {"$schema": "https://www.speedscope.app/file-format-schema.json",
             "shared": {"frames": [{"name": "a"}, {"name": "b"}]},
             "profiles": [{"type": "evented", "unit": "milliseconds", "startValue": 0, "endValue": 9,
                           "events": [{"type": "O", "frame": 0, "at": 0}, {"type": "C", "frame": 0, "at": 5},
                                      {"type": "O", "frame": 1, "at": 6}, {"type": "C", "frame": 0, "at": 7}]}]}
    assert rt.read_speedscope(json.dumps(stray))["frames"][("a", None, None)][1] == 5
    cpu = {"nodes": [{"id": 1, "callFrame": {"functionName": "(root)"}, "children": [2]},
                     {"id": 2, "callFrame": {"functionName": "f"}}],
           "startTime": 0, "endTime": 3500, "samples": [2, 2, 1], "timeDeltas": [0, 1000, -500]}
    got = rt.read_cpuprofile(json.dumps(cpu))["frames"]
    assert got[("f", None, None)][0] == pytest.approx(1.0), "1 ms, then a negative delta: no time"
    assert got[("(root)", None, None)][0] == pytest.approx(3.0), "the last sample: until the end, once"


def test_a_dotnet_frame_with_generics_finds_its_function():
    assert rt.frame_name("MyNs.Pool<Item>.Rent(Int32 x)") == "MyNs.Pool.Rent"
    assert rt.frame_name("App!MyNs.Pool`1.Rent()") == "MyNs.Pool.Rent"
    assert rt.frame_name("Map<string, List<int>>::Get") == "Map.Get"
    assert rt.frame_name("MyApp!MyNs.Loader+<LoadAsync>d__4.MoveNext()") == "MyNs.Loader.LoadAsync"
    assert rt.frame_name("MyNs.Loader+<>c.<Run>b__3_0(Int32 x)") == "MyNs.Loader.Run"
    assert rt.frame_name("MyNs.Outer+Inner.Go()") == "MyNs.Outer.Inner.Go"


def test_tie_reads_the_frame_as_frame_name_does(tmp_path):
    fns = rt.Functions(_graph(tmp_path), str(tmp_path))
    assert fns.tie("App!App.Pool<Item>.rent(Int32 n)", None, None)[2] == "Pool.rent"
