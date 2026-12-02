"""The structure of a codebase from its graph (lynx/graph/structure.py):
cycles and where to cut them, entry points and the flows from them with
why each branch stops, the rules of .lynx-rules.json, the folder matrix,
and where they show: graph_query, the map, lynx ci."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import pytest

from lynx.graph import structure as st

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _graph(root: Path, files: dict, edges: list, externals=()):
    """A graph by hand: a function `name` in each file, edges between them."""
    G = nx.DiGraph()
    for rel, names in files.items():
        for i, name in enumerate(names):
            G.add_node(f"{rel}::{name}", kind="function", label=name, file=str(root / rel), start_line=10 * (i + 1),
                       end_line=10 * (i + 1) + 5)
    for label in externals:
        G.add_node(f"ext::{label}", kind="external", label=label)
    for u, v, rel, n in edges:
        for k in range(n):
            if G.has_edge(u, v):
                G[u][v]["w"] = G[u][v].get("w", 1) + 1
            G.add_edge(u, v, relation=rel, from_line=10 + k)
    return G


def test_cycles_between_files_and_folders_are_cut_at_their_weakest_link(tmp_path):
    G = nx.MultiDiGraph()
    files = {"x/a.py": ["fa"], "x/b.py": ["fb"], "y/c.py": ["fc"], "y/d.py": ["fd"]}
    for rel, names in files.items():
        for name in names:
            G.add_node(name, kind="function", label=name, file=str(tmp_path / rel), start_line=1, end_line=5)
    for u, v, n in (("fa", "fb", 3), ("fb", "fa", 1), ("fb", "fc", 2), ("fc", "fd", 1), ("fd", "fa", 4)):
        for k in range(n):
            G.add_edge(u, v, relation="calls", from_line=k + 1)
    c = st.cycles(G, str(tmp_path))
    assert [x["members"] for x in c["folders"]] == [["x", "y"]]
    assert c["folders"][0]["cut"] == {"from": "y", "to": "x", "references": 4} or \
        c["folders"][0]["cut"] == {"from": "x", "to": "y", "references": 2}
    assert c["folders"][0]["cut"]["references"] == 2, "x -> y has 2 references, y -> x 4: cut the 2"
    files_cycle = c["files"][0]
    assert files_cycle["members"] == ["x/a.py", "x/b.py", "y/c.py", "y/d.py"]
    assert files_cycle["cut"] == {"from": "x/b.py", "to": "x/a.py", "references": 1}
    assert st.cycles(G, str(tmp_path), scope="x")["files"][0]["members"] == ["x/a.py", "x/b.py"], \
        "a scope keeps the references inside it"
    G.add_node("fe", kind="function", label="fe", file=str(tmp_path / "z" / "e.py"), start_line=1, end_line=5)
    G.add_edge("fa", "fe", relation="calls")
    G.add_edge("fe", "fa", relation="calls", confidence="ambiguous")
    assert all("z/e.py" not in x["members"] for x in st.cycles(G, str(tmp_path))["files"]), \
        "a call bound only by name closes no circle"


def test_rules_name_every_reference_that_breaks_them(tmp_path):
    G = nx.DiGraph()
    for rel, name in (("core/a.py", "Core.run"), ("editor/e.py", "Editor.open"), ("shared/s.py", "Shared.log"),
                      ("tests/test_core.py", "test_run")):
        G.add_node(name, kind="function", label=name, file=str(tmp_path / rel), start_line=3, end_line=9)
    G.add_node("UnityEditor.EditorWindow", kind="external", label="UnityEditor.EditorWindow")
    G.add_node("System.Linq", kind="external", label="System.Linq")
    G.add_edge("Core.run", "Editor.open", relation="calls", from_line=5)
    G.add_edge("Core.run", "Shared.log", relation="calls", from_line=6)
    G.add_edge("Core.run", "UnityEditor.EditorWindow", relation="uses_type", from_line=7)
    G.add_edge("Core.run", "System.Linq", relation="imports", from_line=1)
    G.add_edge("test_run", "Editor.open", relation="calls", from_line=4)
    rules = [{"name": "core stays clean", "from": ["core/**"], "not": ["editor/**", "UnityEditor.*"], "only": []},
             {"name": "core uses only shared", "from": ["core/**"], "not": [], "only": ["core/**", "shared/**",
                                                                                       "System.*"]}]
    got = st.check_rules(G, str(tmp_path), rules)
    assert {(v["rule"], v["to"], v["line"]) for v in got["violations"]} == {
        ("core stays clean", "Editor.open", 5), ("core stays clean", "UnityEditor.EditorWindow", 7),
        ("core uses only shared", "Editor.open", 5), ("core uses only shared", "UnityEditor.EditorWindow", 7)}, \
        "a test file is no part of the rules; System.Linq is allowed by name"
    everyone = st.check_rules(G, str(tmp_path), [{"name": "no one uses the editor", "from": ["**"],
                                                  "not": ["editor/**"], "only": []}])
    assert [v["file"] for v in everyone["violations"]] == ["core/a.py"], "a test may use what it tests"
    (tmp_path / st.RULES_FILE).write_text(json.dumps({"rules": [{"name": "x", "from": "core/**", "not":
                                                                 "editor/**"}]}), encoding="utf-8")
    assert st.load_rules(str(tmp_path)) == [{"name": "x", "from": ["core/**"], "not": ["editor/**"], "only": []}]
    (tmp_path / st.RULES_FILE).write_text(json.dumps({"rules": [{"from": "core/**"}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        st.load_rules(str(tmp_path))


def test_the_matrix_splits_at_the_first_level_with_parts_and_groups_loose_files(tmp_path):
    G = nx.DiGraph()
    for rel in ("src/app/a.py", "src/app/b.py", "src/lib/c.py", "src/run.py", "src/cfg.py"):
        G.add_node(rel, kind="function", label=rel, file=str(tmp_path / rel), start_line=1, end_line=2)
    for u, v in (("src/app/a.py", "src/lib/c.py"), ("src/app/b.py", "src/lib/c.py"), ("src/run.py", "src/app/a.py")):
        G.add_edge(u, v, relation="calls")
    m = st.matrix(G, str(tmp_path))
    assert m["parts"] == ["src/*", "src/app", "src/lib"], "src alone is one part: one level down"
    grid = dict(zip(m["parts"], m["matrix"]))
    assert grid["src/app"] == [0, 0, 2] and grid["src/*"] == [0, 1, 0]
    assert st.matrix_csv(m).splitlines()[1] == "src/*,0,1,0"


def _repo(tmp_path, files):
    from lynx.graph import GraphLayer
    root = tmp_path / "proj"
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=root, supported_extensions=[".py"])
    layer.rebuild(force=True)
    return root, layer


APP = {
    "app/main.py": ("from app.work import step, again, run\n\n\n"
                    "def main():\n    step()\n    again()\n    return run()\n"),
    "app/work.py": ("import os\n\n\ndef step():\n    leaf()\n    os.getcwd()\n    return leaf()\n\n\n"
                    "def again():\n    return step()\n\n\ndef leaf():\n    return 1\n\n\n"
                    "def run():\n    return 2\n"),
    "app/web.py": "@app.get('/items')\ndef items():\n    return []\n\n\ndef _cmd_sync(args):\n    return 0\n",
}


def test_entry_points_and_a_flow_that_says_why_each_branch_stops(tmp_path):
    root, layer = _repo(tmp_path, APP)
    G = layer.graph
    eps = {(e["kind"], e["label"]) for e in st.entry_points(G, str(root))}
    assert eps == {("main", "main"), ("route", "items"), ("command", "_cmd_sync")}, \
        "step, leaf and run (a name like main's) are called: no entry"
    main = next(n for n, d in G.nodes(data=True) if d.get("label") == "main")
    fl = st.flow(G, str(root), main, depth=5)
    text = "\n".join(fl["lines"])
    assert "step (app/work.py:4)" in text and "calls nothing the graph binds" in text
    assert "(shown above)" in text, "again calls step, already drawn"
    assert st.flow(G, str(root), main, depth=1)["stops"].get("depth"), "depth 1: the calls of main stop there"


def test_graph_query_answers_the_structure_operations(tmp_path):
    from lynx.graph.dispatch import query_graph
    root, layer = _repo(tmp_path, APP)
    (root / st.RULES_FILE).write_text(json.dumps({"rules": [{"name": "main stays out of work", "from": "app/main.py",
                                                             "not": "app/work.py"}]}), encoding="utf-8")
    backend = SimpleNamespace(graph=layer, source_config={"path": str(root)})
    manager = SimpleNamespace(get=lambda s: backend)
    assert "Entry points" in query_graph(manager, "app", "flows").text
    assert "Flow from main" in query_graph(manager, "app", "flows", symbol="main").text
    r = query_graph(manager, "app", "rules")
    assert r.ok and "main stays out of work" in r.text and r.data["total"] >= 2
    assert "Dependency matrix" in query_graph(manager, "app", "matrix").text
    assert "Cycles in" in query_graph(manager, "app", "cycles").text
    assert not query_graph(manager, "app", "flows", symbol="nowhere").ok


def test_a_part_of_the_map_holds_its_own_folder_segment_by_segment():
    from lynx.manager.ui.architecture import _under
    assert _under("app/x.py", "app") and _under("app", "app") and _under("app/x.py", "app/")
    assert not _under("apple.py", "app"), "a name that starts the same is another folder"
    assert _under("x.py", ""), "the whole source"


def test_the_map_marks_the_lines_that_break_a_rule(tmp_path):
    from fastapi.testclient import TestClient
    from lynx.manager.ui.app import create_app
    root, layer = _repo(tmp_path, APP)
    backend = SimpleNamespace(graph=layer, source_config={"path": str(root)})
    app = create_app(None)
    app.state.manager = SimpleNamespace(backends={"app": backend}, get=lambda name: backend,
                                        list_sources=lambda: [], config=SimpleNamespace(storage_path=str(tmp_path)))
    client = TestClient(app)

    def ruled():
        edges = client.get("/api/architecture/view", params={"path": "app"}).json()["edges"]
        return {(e["a"], e["b"]): e.get("rule") for e in edges}

    assert not any(ruled().values())
    (root / st.RULES_FILE).write_text(json.dumps({"rules": [{"name": "main stays out of work", "from": "app/main.py",
                                                             "not": "app/work.py"}]}), encoding="utf-8")
    assert ruled()[("app/main.py", "app/work.py")] == ["main stays out of work"], \
        "the rules file changed: the map is rolled up again"


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


@needs_git
def test_lynx_ci_fails_the_rules_gate_on_a_rule_the_change_breaks(tmp_path):
    from lynx import ci
    root = tmp_path / "repo"
    for rel, text in {"core/a.py": "def run():\n    return 1\n", "editor/e.py": "def open_it():\n    return 2\n",
                      st.RULES_FILE: json.dumps({"rules": [{"name": "core stays clean", "from": "core/**",
                                                            "not": "editor/**"}]})}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    _git(root, "checkout", "-q", "-b", "feature")
    (root / "core" / "a.py").write_text("from editor.e import open_it\n\n\ndef run():\n    return open_it()\n",
                                        encoding="utf-8")
    _git(root, "commit", "-qam", "reach into the editor")
    r = ci.run(str(root), base="main", storage=str(tmp_path / "s"), fail_on=("rules",), dead=False, drift=False)
    assert r["failed"] == ["rules"] and r["gates"]["rules"]["broken"] >= 1
    assert any(x["ruleId"].startswith("rules/") for x in ci.sarif(r)["runs"][0]["results"])
    assert "Dependency rules" in ci.summary(r)


def test_a_rule_is_marked_between_groups_of_loose_files_and_groups_by_name():
    from lynx.manager.ui.architecture import mark_rules
    tree = {"src/*": {}, "src/Net.*": {}, "lib": {}}
    under = {"src/*": ["src/main.py", "src/util.py"], "src/Net.*": ["src/NetClient.cs", "src/NetServer.cs"],
             "lib": ["lib/core.py"]}
    roll = SimpleNamespace(tree=tree, files_under=lambda t: under[t])
    edges = [{"a": "src/*", "b": "src/Net.*"}, {"a": "src/*", "b": "lib"}]
    mark_rules(edges, {("src/main.py", "src/NetServer.cs"): {"no server from main"}}, roll)
    assert [e.get("rule") for e in edges] == [["no server from main"], None]


def test_a_rule_s_leading_stars_match_at_the_top():
    assert st._match("internal/a.py", ["**/internal/**"]) and st._match("x/internal/a.py", ["**/internal/**"])
    assert not st._match("external/a.py", ["**/internal/**"])


def test_flows_follows_the_depth_asked_and_its_own_by_default(tmp_path):
    root, layer = _repo(tmp_path, APP)
    _text, one = st.run(layer.graph, str(root), "flows", "app", symbol="main", depth=1)
    _text, default = st.run(layer.graph, str(root), "flows", "app", symbol="main", depth=0)
    assert (one["depth"], default["depth"]) == (1, st.FLOW_DEPTH)
