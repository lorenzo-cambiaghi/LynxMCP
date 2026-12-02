"""Measured coverage imported from a report (lynx/coverage.py): the formats,
the paths, files changed since, and what health, change_risk, the file hook
and `lynx coverage` do with it."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import networkx as nx
import pytest

from lynx import coverage as cv

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _write(root: Path, files: dict):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


def _opencover(path):
    return f"""<?xml version="1.0" encoding="utf-8"?>
<CoverageSession><Modules><Module hash="x"><ModulePath>Game.dll</ModulePath>
<Files><File uid="1" fullPath="{path}" /></Files>
<Classes><Class><FullName>Player</FullName><Methods><Method><SequencePoints>
<SequencePoint vc="3" uspid="1" ordinal="0" sl="3" sc="5" el="3" ec="20" fileid="1" />
<SequencePoint vc="0" uspid="9" ordinal="2" sl="3" sc="22" el="3" ec="30" fileid="1" />
<SequencePoint vc="0" uspid="2" ordinal="1" sl="6" sc="5" el="7" ec="20" fileid="1" />
</SequencePoints></Method></Methods></Class></Classes></Module></Modules></CoverageSession>
"""


COBERTURA = """<?xml version="1.0" ?>
<coverage line-rate="0.5" version="7.4"><sources><source>{root}</source></sources>
<packages><package name="app"><classes>
<class name="m.py" filename="app/m.py"><lines><line number="1" hits="1"/><line number="2" hits="0"/></lines></class>
</classes></package></packages></coverage>
"""
LCOV = "TN:\nSF:/ci/build/work/src/util.js\nDA:1,4\nDA:2,0\nend_of_record\nDA:9,1\n"
JACOCO = ('<?xml version="1.0"?><!DOCTYPE report PUBLIC "-//JACOCO//DTD Report 1.1//EN" "report.dtd">'
          '<report name="x"><package name="com/acme"><sourcefile name="Pool.java">'
          '<line nr="3" mi="0" ci="2" mb="0" cb="0"/><line nr="4" mi="1" ci="0" mb="0" cb="0"/>'
          '</sourcefile></package></report>')
COVERAGEPY = json.dumps({"meta": {"version": "7"}, "files": {"app/m.py": {"executed_lines": [1],
                                                                          "missing_lines": [2]}}})


def test_each_format_reads_as_lines_and_hits(tmp_path):
    cases = {
        "opencover.xml": (_opencover(r"C:\build\Game\Player.cs"), "opencover",
                          {r"C:\build\Game\Player.cs": {3: 3, 6: 0, 7: 0}}),
        "cobertura.xml": (COBERTURA.format(root="/nowhere"), "cobertura", {"/nowhere/app/m.py": {1: 1, 2: 0}}),
        "lcov.info": (LCOV, "lcov", {"/ci/build/work/src/util.js": {1: 4, 2: 0}}),
        "jacoco.xml": (JACOCO, "jacoco", {"com/acme/Pool.java": {3: 2, 4: 0}}),
        "coverage.json": (COVERAGEPY, "coveragepy", {"app/m.py": {1: 1, 2: 0}}),
    }
    for name, (text, fmt, want) in cases.items():
        (tmp_path / name).write_text(text, encoding="utf-8")
        assert cv.read_report(str(tmp_path / name)) == (fmt, want), name
    (tmp_path / "other.xml").write_text("<project/>", encoding="utf-8")
    with pytest.raises(ValueError):
        cv.read_report(str(tmp_path / "other.xml"))


def test_report_paths_become_the_source_s(tmp_path):
    files = ["src/util.js", "src/a/Pool.java", "src/b/Pool.java", "com/acme/Pool.java", "app/m.py"]
    got = cv.map_paths([str(tmp_path / "app" / "m.py"), "/ci/build/work/src/util.js", "com/acme/Pool.java",
                        "/ci/elsewhere/Pool.java", "/ci/x/gone.py", str(tmp_path / "vendor" / "src" / "util.js")],
                       str(tmp_path), files)
    assert got == {str(tmp_path / "app" / "m.py"): "app/m.py", "/ci/build/work/src/util.js": "src/util.js",
                   "com/acme/Pool.java": "com/acme/Pool.java"}, \
        "a bare Pool.java names three files: no guess; gone.py names none; vendor/ is under the root " \
        "but not the source's, and its tail is no guess either"


def _project(tmp_path):
    root = tmp_path / "proj"
    _write(root, {"Assets/Scripts/Player.cs": "class Player {\n  void A() {\n    x();\n  }\n  void B() {\n"
                                              "    y();\n    z();\n  }\n}\n",
                  "Assets/Scripts/Other.cs": "class Other { }\n"})
    report = tmp_path / "TestCoverageResults_0000.xml"
    report.write_text(_opencover(str(root / "Assets" / "Scripts" / "Player.cs")), encoding="utf-8")
    return root, report


def test_an_imported_report_answers_per_file_and_function_until_the_file_changes(tmp_path):
    root, report = _project(tmp_path)
    store = tmp_path / "store" / "coverage.json"
    out = cv.import_report(str(report), str(root), ["Assets/Scripts/Player.cs", "Assets/Scripts/Other.cs"], store)
    assert (out["format"], out["files_matched"], out["lines"], out["covered"]) == ("opencover", 1, 3, 1)
    c = cv.Coverage(store, str(root))
    assert c.lines("Assets/Scripts/Player.cs") == {3: 3, 6: 0, 7: 0}
    assert c.span("Assets/Scripts/Player.cs", 2, 4) == (1, 1) and c.span("Assets/Scripts/Player.cs", 5, 8) == (0, 2)
    assert c.lines("Assets/Scripts/Other.cs") is None, "the report has no word on it"
    G = nx.DiGraph()
    f = str(root / "Assets" / "Scripts" / "Player.cs")
    G.add_node("a", kind="function", label="Player.A", file=f, start_line=2, end_line=4)
    G.add_node("b", kind="function", label="Player.B", file=f, start_line=5, end_line=8)
    assert c.tested_functions(G, str(root)) == {"a"}
    assert c.changed_lines({"Assets/Scripts/Player.cs": [(3, 3), (6, 7)], "Assets/Scripts/Other.cs": [(1, 1)]}) == \
        {"covered": 1, "coverable": 3, "unknown": ["Assets/Scripts/Other.cs"]}
    (root / "Assets" / "Scripts" / "Player.cs").write_text("class Player { }\n", encoding="utf-8")
    assert c.lines("Assets/Scripts/Player.cs") is None, "the server's long-lived copy sees the change too"
    c = cv.Coverage(store, str(root))
    assert c.lines("Assets/Scripts/Player.cs") is None and c.stale_files() == ["Assets/Scripts/Player.cs"], \
        "a file changed since the report is left out, not guessed"


def test_reports_merge_and_a_file_written_after_one_is_left_out_of_it(tmp_path):
    root, edit = _project(tmp_path)
    player = root / "Assets" / "Scripts" / "Player.cs"
    play = tmp_path / "PlayMode.xml"
    play.write_text(_opencover(str(player)).replace('vc="0" uspid="2"', 'vc="7" uspid="2"')
               .replace('vc="3"', 'vc="0"'), encoding="utf-8")
    store = tmp_path / "store" / "coverage.json"
    out = cv.import_report([str(edit), str(play)], str(root), ["Assets/Scripts/Player.cs"], store)
    assert out["reports"] == 2 and out["format"] == "opencover"
    assert cv.Coverage(store, str(root)).lines("Assets/Scripts/Player.cs") == {3: 3, 6: 7, 7: 7}, \
        "a line runs when either report ran it"
    t = player.stat().st_mtime
    os.utime(edit, (t - 60, t - 60))
    out = cv.import_report([str(edit), str(play)], str(root), ["Assets/Scripts/Player.cs"], store)
    assert cv.Coverage(store, str(root)).lines("Assets/Scripts/Player.cs") == {3: 0, 6: 7, 7: 7}, \
        "the older report measured another Player.cs: only the newer one counts"
    os.utime(play, (t - 60, t - 60))
    out = cv.import_report([str(edit), str(play)], str(root), ["Assets/Scripts/Player.cs"], store)
    assert out["files_matched"] == 0 and out["written_after"] == ["Assets/Scripts/Player.cs"]


def test_discovery_takes_every_unity_report_and_no_other_xml(tmp_path):
    root = tmp_path / "proj"
    _write(root, {"Assets/A.cs": "class A { }\n"})
    for mode in ("EditMode", "PlayMode"):
        _write(root, {f"CodeCoverage/proj-opencov/{mode}/TestCoverageResults_0000.xml": _opencover("A.cs")})
    _write(root, {"CodeCoverage/Report/Summary.xml": '<CoverageReport scope="Summary"/>',
                  "coverage.xml": COBERTURA.format(root="/x")})
    got = [Path(p).relative_to(root).as_posix() for p in cv.discover(str(root))]
    assert got == ["CodeCoverage/proj-opencov/EditMode/TestCoverageResults_0000.xml",
                   "CodeCoverage/proj-opencov/PlayMode/TestCoverageResults_0000.xml"]
    shutil.rmtree(root / "CodeCoverage")
    _write(root, {"web/lcov.info": LCOV, "node_modules/x/lcov.info": LCOV, "app.json": '{"files": []}'})
    os.utime(root / "coverage.xml", (1, 1))
    assert [Path(p).relative_to(root).as_posix() for p in cv.discover(str(root))] == ["web/lcov.info"], \
        "the newest report; node_modules is skipped"


def test_tested_takes_the_report_where_it_covers_and_the_graph_elsewhere(tmp_path):
    root, report = _project(tmp_path)
    store = tmp_path / "store" / "coverage.json"
    cv.import_report(str(report), str(root), ["Assets/Scripts/Player.cs"], store)
    G = nx.DiGraph()
    player = str(root / "Assets" / "Scripts" / "Player.cs")
    other = str(root / "Assets" / "Scripts" / "Other.cs")
    test = str(root / "Tests" / "test_game.cs")
    G.add_node("t", kind="function", label="Tests.Run", file=test, start_line=1, end_line=3)
    G.add_node("a", kind="function", label="Player.A", file=player, start_line=2, end_line=4)
    G.add_node("b", kind="function", label="Player.B", file=player, start_line=5, end_line=8)
    G.add_node("o", kind="function", label="Other.Go", file=other, start_line=1, end_line=1)
    for v in ("b", "o"):
        G.add_edge("t", v, relation="calls")
    reached, how = cv.tested(G, str(root), cv.Coverage(store, str(root)))
    assert reached == {"a", "o"}, "the report says B never ran though a test calls it; Other is not in the report"
    assert how["from"] == "coverage" and how["format"] == "opencover" and how["files"] == 1
    assert cv.tested(G, str(root), None)[0] == {"b", "o"}
    from lynx.graph.architecture import Rollup
    G.add_node("F", kind="file", file=player, start_line=1, end_line=9)
    assert Rollup(G, str(root), reached={"a", "b"}).files["Assets/Scripts/Player.cs"]["tested"] == 2
    assert Rollup(G, str(root)).files["Assets/Scripts/Player.cs"]["tested"] == 1, "graph: B, report: A"


def test_the_answers_name_the_coverage():
    from lynx._format import _format_change_risk, _format_health
    from lynx.file_context import read_lines
    lines = read_lines({"coverage": {"covered": 30, "coverable": 40, "untested": ["Player.B"]}})
    assert lines == ["Coverage report: the tests run 30 of its 40 lines (75%); none of Player.B."]
    h = _format_health("game", {"target": ".", "days": 180, "files_scored": 1, "files": [
        {"score": 3.0, "path": "a.cs", "commits": 3, "branches": 0, "fixes": 0, "functions": 2, "tested": 0}],
        "untested_hotspots": ["a.cs"], "tests_from": {"from": "coverage", "report": "cov.xml",
                                                       "format": "opencover", "files": 9, "stale": 2}})
    assert "from the coverage report cov.xml (opencover, 9 files, 2 changed since and left out)" in h
    r = _format_change_risk("game", {"what": "uncommitted changes", "files": [{"path": "a.cs", "status": "M",
                                                                              "added": 3, "deleted": 0}],
                                     "graph": False, "history": False,
                                     "coverage": {"covered": 2, "coverable": 4, "unknown": ["b.cs"],
                                                  "report": "cov.xml"}})
    assert "Changed lines the tests run: 2 of 4 (50%), from cov.xml." in r and "b.cs" in r


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


@needs_git
def test_the_command_line_imports_finds_and_checks(tmp_path, capsys):
    from lynx import cli
    root = tmp_path / "proj"
    _write(root, {"app/m.py": "a = 1\nb = 2\nc = 3\n", "app/n.py": "x = 1\n"})
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    (root / "app" / "m.py").write_text("a = 1\nb = 22\nc = 33\n", encoding="utf-8")
    (root / "coverage.xml").write_text(COBERTURA.format(root=str(root)).replace(
        '<line number="2" hits="0"/>', '<line number="2" hits="0"/><line number="3" hits="5"/>'), encoding="utf-8")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "storage"), "sources": {
        "app": {"type": "codebase", "path": str(root), "supported_extensions": [".py"],
                "git_integration": {"enabled": True}}}}), encoding="utf-8")
    assert cli.main(["coverage", "--config", str(cfg)]) == 0
    assert "no coverage imported" in capsys.readouterr().out
    assert cli.main(["coverage", "import", "--config", str(cfg)]) == 0, "found at the usual path"
    assert "coverage.xml (cobertura): 1 of its 1 files" in capsys.readouterr().out
    assert cli.main(["coverage", "check", "--config", str(cfg), "--min", "40"]) == 0
    assert "the tests run 1 of the 2 changed lines (50.0%)" in capsys.readouterr().out
    assert cli.main(["coverage", "check", "--config", str(cfg), "--min", "60"]) == 1, "under the minimum"
    assert "No coverage for" not in capsys.readouterr().out, "the report itself is no code to cover"
    assert cli.main(["change-risk", "--config", str(cfg)]) == 0
    assert "Changed lines the tests run: 1 of 2 (50%), from coverage.xml." in capsys.readouterr().out, \
        "the command reads the report the server reads"
    assert cli.main(["coverage", "status", "--config", str(cfg), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["files"] == 1 and out["stale"] == []


@needs_git
def test_the_backend_reads_the_store_again_when_it_changes(tmp_path):
    from lynx.sources.codebase import CodebaseBackend
    root, report = _project(tmp_path)
    b = CodebaseBackend.__new__(CodebaseBackend)
    b.name, b.storage_dir = "game", tmp_path / "store"
    b.source_config = {"path": str(root)}
    assert not b.coverage()
    cv.import_report(str(report), str(root), ["Assets/Scripts/Player.cs"], cv.store_for(b.storage_dir))
    assert b.coverage().lines("Assets/Scripts/Player.cs") == {3: 3, 6: 0, 7: 0}


@needs_git
def test_change_risk_and_health_take_the_report(tmp_path):
    from lynx.change_risk import assess
    from lynx.health import hotspots
    from lynx.history import GitHistory
    root = tmp_path / "proj"
    _write(root, {"app/m.py": "def f():\n    a = 1\n    return a\n", "README.md": "x\n"})
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    (root / "app" / "m.py").write_text("def f():\n    a = 2\n    return a\n", encoding="utf-8")
    (root / "README.md").write_text("y\n", encoding="utf-8")
    report = tmp_path / "cov.xml"
    report.write_text(COBERTURA.format(root=str(root)).replace(
        '<line number="1" hits="1"/><line number="2" hits="0"/>',
        '<line number="1" hits="1"/><line number="2" hits="4"/><line number="3" hits="0"/>'), encoding="utf-8")
    store = tmp_path / "store" / "coverage.json"
    cv.import_report(str(report), str(root), ["app/m.py"], store)
    out = assess(str(root), None, None, coverage=cv.Coverage(store, str(root)))
    assert out["coverage"] == {"covered": 1, "coverable": 1, "unknown": [], "report": "cov.xml"}, \
        "line 2 changed and ran; the README is no code"
    G = nx.DiGraph()
    G.add_node("f", kind="function", label="f", file=str(root / "app" / "m.py"), start_line=1, end_line=3)
    G.add_node("F", kind="file", file=str(root / "app" / "m.py"), start_line=1, end_line=3)
    _git(root, "commit", "-qam", "change")
    h = GitHistory(root, tmp_path / "h.sqlite")
    got = hotspots(G, str(root), h, reached=set(), tests_from={"from": "coverage", "report": "cov.xml"})
    assert got["untested_hotspots"] == ["app/m.py"] and got["tests_from"]["report"] == "cov.xml"
    assert hotspots(G, str(root), h, reached={"f"})["untested_hotspots"] == []


def test_the_map_counts_the_measured_tests_and_rolls_up_again_after_an_import(tmp_path):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from lynx.graph import GraphLayer
    from lynx.manager.ui.app import create_app
    code = tmp_path / "code"
    _write(code, {"app/m.py": "def f():\n    return 1\n\n\ndef g():\n    return 2\n",
                  "tests/test_m.py": "from app.m import f\n\n\ndef test_f():\n    f()\n"})
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".py"])
    layer.rebuild(force=True)
    held = {"cov": cv.Coverage(tmp_path / "none.json", str(code))}
    backend = SimpleNamespace(graph=layer, source_config={"path": str(code)}, coverage=lambda: held["cov"],
                              tested=lambda G: cv.tested(G, str(code), held["cov"]))
    app = create_app(None)
    app.state.manager = SimpleNamespace(backends={"code": backend}, get=lambda name: backend,
                                        list_sources=lambda: [], config=SimpleNamespace(storage_path=str(tmp_path)))
    client = TestClient(app)

    def tested():
        nodes = client.get("/api/architecture/view").json()["nodes"]
        return {n["id"]: n["tested"] for n in nodes}["app"]

    assert tested() == 1, "the call graph: test_f calls f"
    (tmp_path / "lcov.info").write_text(f"SF:{code / 'app' / 'm.py'}\nDA:2,1\nDA:6,3\nend_of_record\n",
                                        encoding="utf-8")
    store = tmp_path / "store" / "coverage.json"
    cv.import_report(str(tmp_path / "lcov.info"), str(code), ["app/m.py", "tests/test_m.py"], store)
    held["cov"] = cv.Coverage(store, str(code))
    assert tested() == 2, "the report ran f and g, and the map was rolled up again"


@needs_git
def test_the_health_command_reads_the_report(tmp_path, capsys):
    from lynx import cli
    from lynx.graph import GraphLayer
    root = tmp_path / "proj"
    _write(root, {"app/m.py": "def f():\n    a = 1\n    return a\n"})
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    (root / "coverage.xml").write_text(COBERTURA.format(root=str(root)), encoding="utf-8")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "storage"), "sources": {
        "app": {"type": "codebase", "path": str(root), "supported_extensions": [".py"],
                "graph": {"enabled": True}, "git_integration": {"enabled": True}}}}), encoding="utf-8")
    GraphLayer(storage_dir=tmp_path / "storage" / "app" / "graph", codebase_path=root,
               supported_extensions=[".py"]).rebuild(force=True)
    assert cli.main(["coverage", "import", "--config", str(cfg)]) == 0
    capsys.readouterr()
    assert cli.main(["health", "--config", str(cfg), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["tests_from"]["from"] == "coverage", out


def test_a_file_outside_is_no_tail_match_and_the_ci_checkout_finds_top_files(tmp_path):
    files = ["src/app/Utils.cs", "Program.cs", "config.py"]
    got = cv.map_paths([r"C:\Users\me\.nuget\packages\SomeLib\Utils.cs", "/usr/lib/python3/config.py",
                        "/agent/_work/1/s/src/app/Utils.cs", "/agent/_work/1/s/Program.cs", "/elsewhere/Program.cs"],
                       str(tmp_path), files)
    assert got == {"/agent/_work/1/s/src/app/Utils.cs": "src/app/Utils.cs", "/agent/_work/1/s/Program.cs": "Program.cs"}
    one = COBERTURA.format(root="/ci/workspace/src/pkg_a").replace('filename="app/m.py"', 'filename="utils.py"')
    raw = cv.read_cobertura(one)
    assert cv.map_paths(raw, str(tmp_path), ["src/pkg_a/utils.py", "src/pkg_b/utils.py"]) == \
        {next(iter(raw)): "src/pkg_a/utils.py"}, "the report's one source folder tells the two apart"


def test_a_source_with_all_its_files_at_the_top_learns_the_checkout_from_the_folder_they_share(tmp_path):
    got = cv.map_paths(["/ci/workspace/app.py", "/ci/workspace/util.py", "/usr/lib/x/other.py"], str(tmp_path),
                       ["app.py", "util.py", "other.py"])
    assert got == {"/ci/workspace/app.py": "app.py", "/ci/workspace/util.py": "util.py"}


@needs_git
def test_the_same_content_is_found_from_a_folder_of_a_fresh_clone_past_a_deleted_file(tmp_path):
    origin = tmp_path / "origin"
    _write(origin, {"sub/a.py": "a = 1\n", "sub/b.py": "b = 1\n", "sub/c.py": "c = 1\n", "top.py": "t\n"})
    env = {**os.environ, "GIT_AUTHOR_DATE": "2001-09-09T01:46:40", "GIT_COMMITTER_DATE": "2001-09-09T01:46:40"}
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "start"]):
        subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=A", "-c", "user.email=a@x", *args],
                       cwd=origin, check=True, capture_output=True, env=env)
    subprocess.run(["git", "clone", "-q", str(origin), str(tmp_path / "ci")], check=True, capture_output=True)
    src = tmp_path / "ci" / "sub"
    (src / "c.py").write_text("c = 2\n", encoding="utf-8")
    # The report is older than the clone: no reflog entry from then, the commit was there.
    got = cv.same_as_at(str(src), ["aaa_gone.py", "a.py", "b.py", "c.py"], time.time() - 3600)
    assert got == {"a.py", "b.py"}, "a deleted file stops nothing after it; an edited one differs"


def test_discovery_takes_the_newest_unity_run_of_each_mode(tmp_path):
    root = tmp_path / "proj"
    for k, mode in ((0, "EditMode"), (1, "EditMode"), (0, "PlayMode")):
        _write(root, {f"CodeCoverage/p-opencov/{mode}/TestCoverageResults_000{k}.xml": _opencover("A.cs")})
    os.utime(root / "CodeCoverage/p-opencov/EditMode/TestCoverageResults_0000.xml", (1, 1))
    got = [Path(p).relative_to(root).as_posix() for p in cv.discover(str(root))]
    assert got == ["CodeCoverage/p-opencov/EditMode/TestCoverageResults_0001.xml",
                   "CodeCoverage/p-opencov/PlayMode/TestCoverageResults_0000.xml"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_file_a_checkout_touched_after_the_run_keeps_its_coverage(tmp_path):
    root, report = _project(tmp_path)
    env = {**os.environ}
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "start"]):
        subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=A", "-c", "user.email=a@x", *args],
                       cwd=root, check=True, capture_output=True, env=env)
    later = time.time() + 120
    player = root / "Assets" / "Scripts" / "Player.cs"
    os.utime(player, (later, later))  # a checkout after the run: same bytes, newer time
    os.utime(report, (later - 60, later - 60))
    store = tmp_path / "store" / "coverage.json"
    out = cv.import_report([str(report)], str(root), ["Assets/Scripts/Player.cs"], store)
    assert out["files_matched"] == 1 and out["written_after"] == []
    player.write_text(player.read_text(encoding="utf-8") + "// edited\n", encoding="utf-8")
    os.utime(player, (later, later))
    out = cv.import_report([str(report)], str(root), ["Assets/Scripts/Player.cs"], store)
    assert out["written_after"] == ["Assets/Scripts/Player.cs"], "changed after the run: left out"
