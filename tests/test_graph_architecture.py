"""The architecture map (lynx/graph/architecture.py): the graph rolled up to
folders, laid out by the direction of its dependencies."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import networkx as nx
import pytest

from lynx.graph import architecture as arch

REPO = Path(__file__).resolve().parents[1]


def _graph(root: Path, symbols: dict, refs: list) -> nx.DiGraph:
    """A graph as the builder makes it: a file node per file, a function
    node per symbol (`file:name`), and `refs` as (from, to, relation) or
    (from, to, relation, confidence)."""
    G = nx.DiGraph()
    for rel, names in symbols.items():
        path = os.path.normpath(str(root / rel))
        G.add_node(f"F:{rel}", label=Path(rel).stem, kind="file", file=path, start_line=1, end_line=40)
        for i, name in enumerate(names):
            kind = "class" if name[:1].isupper() else "function"
            G.add_node(f"{rel}:{name}", label=name, kind=kind, file=path, start_line=10 + i, end_line=12 + i)
    for ref in refs:
        a, b, rel = ref[:3]
        data = {"relation": rel, "confidence": ref[3] if len(ref) > 3 else "resolved"}
        if rel == "calls":
            data["from_line"] = G.nodes[a]["start_line"] + 1
        G.add_edge(a, b, **data)
    return G


LAYERS = {
    "app/main.py": ["main"],
    "core/engine.py": ["run", "stop"],
    "core/more.py": ["helper"],
    "util/text.py": ["clean"],
}
LAYER_REFS = [
    ("app/main.py:main", "core/engine.py:run", "calls"),
    ("app/main.py:main", "util/text.py:clean", "calls"),
    ("core/engine.py:run", "util/text.py:clean", "calls"),
    ("core/engine.py:run", "core/more.py:helper", "calls"),
]


def test_dependents_stand_left_of_what_they_use_and_implied_edges_wait(tmp_path):
    view = arch.Rollup(_graph(tmp_path, LAYERS, LAYER_REFS), tmp_path).view("")
    col = {n["id"]: n["col"] for n in view["nodes"]}
    assert col["app"] < col["core"] < col["util"], col
    edges = {(e["a"], e["b"]): e for e in view["edges"]}
    assert set(edges) == {("app", "core"), ("app", "util"), ("core", "util")}
    assert edges[("app", "core")]["skel"] and edges[("core", "util")]["skel"]
    assert not edges[("app", "util")]["skel"], "app->util is implied by app->core->util"
    assert not any(e["back"] for e in view["edges"]) and view["cycles"] == []


def test_a_cycle_is_cut_where_the_least_weight_points_back(tmp_path):
    symbols = {"core/engine.py": ["run", "stop", "pause"], "util/text.py": ["clean", "warn"]}
    refs = [(f"core/engine.py:{f}", "util/text.py:clean", "calls") for f in ("run", "stop", "pause")]
    refs.append(("util/text.py:warn", "core/engine.py:stop", "calls"))
    view = arch.Rollup(_graph(tmp_path, symbols, refs), tmp_path).view("")
    assert view["cycles"] == [{"members": ["core", "util"], "cut": [{"a": "util", "b": "core", "n": 1}]}]
    edges = {(e["a"], e["b"]): e for e in view["edges"]}
    assert edges[("util", "core")]["back"] and not edges[("core", "util")]["back"]
    col = {n["id"]: n["col"] for n in view["nodes"]}
    assert col["core"] < col["util"], "the heavier direction keeps the flow"
    assert {n["id"]: n.get("cycle") for n in view["nodes"]} == {"core": 0, "util": 0}


def test_inside_a_folder_the_code_around_it_is_context_at_its_sides(tmp_path):
    view = arch.Rollup(_graph(tmp_path, LAYERS, LAYER_REFS), tmp_path).view("core")
    by_id = {n["id"]: n for n in view["nodes"]}
    assert by_id["app"]["side"] == "in" and by_id["util"]["side"] == "out"
    assert by_id["app"]["col"] < by_id["core/engine.py"]["col"] < by_id["util"]["col"]
    assert {(e["a"], e["b"]) for e in view["edges"]} == {
        ("app", "core/engine.py"), ("core/engine.py", "core/more.py"), ("core/engine.py", "util")}
    assert [c["id"] for c in view["crumbs"]] == ["", "core"]


def test_a_folder_with_many_children_groups_them_by_dotted_name(tmp_path, monkeypatch):
    monkeypatch.setattr(arch, "MAX_CHILDREN", 3)
    names = ["X.Net", "X.Net.Core", "X.Net.Relay", "X.Fleet", "X.Fleet.Site", "X.Audio"]
    roll = arch.Rollup(_graph(tmp_path, {f"src/{n}/a.py": ["f"] for n in names}, []), tmp_path)
    view = roll.view("")
    assert view["id"] == "src", "a root whose only child is src opens on src"
    shown = sorted((n["label"], n["kind"]) for n in view["nodes"])
    assert shown == [("Audio", "folder"), ("Fleet", "group"), ("Net", "group")]
    net = next(n["id"] for n in view["nodes"] if n["label"] == "Net")
    assert sorted(n["label"] for n in roll.view(net)["nodes"]) == ["Net", "Net.Core", "Net.Relay"]
    assert roll.place("src/X.Net.Relay") == {"view": net, "focus": "src/X.Net.Relay"}


def test_an_edge_shows_the_references_behind_it(tmp_path):
    G = _graph(tmp_path, LAYERS, LAYER_REFS)
    ev = arch.Rollup(G, tmp_path).evidence(G, "app", "util")
    assert ev["total"] == 1 and ev["counts"]["calls"] == 1
    assert ev["refs"] == [{"rel": "calls", "from": "main", "to": "clean", "file": "app/main.py", "line": 11,
                           "to_file": "util/text.py", "to_line": 10}]


def test_an_edge_guessed_by_name_is_left_out_and_counted(tmp_path):
    refs = [("app/main.py:main", "core/engine.py:run", "calls", "ambiguous")]
    view = arch.Rollup(_graph(tmp_path, LAYERS, refs), tmp_path).view("")
    assert view["edges"] == [] and view["guessed"] == 1
    # behind a line, the same code the line counts
    G = _graph(tmp_path, {**LAYERS, "util/text.py": ["clean", "strip"]},
               LAYER_REFS + [("app/main.py:main", "util/text.py:strip", "calls", "ambiguous")])
    roll = arch.Rollup(G, tmp_path)
    line = next(e for e in roll.view("")["edges"] if (e["a"], e["b"]) == ("app", "util"))
    assert roll.evidence(G, "app", "util")["total"] == sum(line["w"]) == 1


def test_a_real_graph_rolls_up_to_its_folders(tmp_path):
    code = tmp_path / "code"
    files = {
        "app/main.py": "from core.engine import run\n\ndef main():\n    run()\n",
        "core/engine.py": "from util.text import clean\n\ndef run():\n    clean('x')\n",
        "util/text.py": "def clean(s):\n    return s\n",
    }
    for rel, text in files.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    from lynx.graph import GraphLayer
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".py"])
    layer.rebuild(force=True)
    view = arch.Rollup(layer.graph, code).view("")
    col = {n["id"]: n["col"] for n in view["nodes"]}
    assert col["app"] < col["core"] < col["util"], (col, view["edges"])
    w = {(e["a"], e["b"]): dict(zip(view["relations"], e["w"])) for e in view["edges"]}
    assert w[("app", "core")]["calls"] >= 1 and w[("app", "core")]["imports"] >= 1, w


_SEEDED = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from test_graph_architecture import _graph
from lynx.graph import architecture as arch
root = Path(sys.argv[2])
names = ["a", "b", "c", "d", "e", "f"]
leaves = ["p", "q", "r", "s"]  # same neighbour, same height: ties to break
symbols = {f"{n}/m.py": ["f", "g"] for n in names + leaves}
refs = [(f"{a}/m.py:f", f"{b}/m.py:g", "calls") for a in names for b in names if a != b and (ord(a) + ord(b)) % 3]
refs += [("a/m.py:f", f"{x}/m.py:g", "calls") for x in leaves]
print(json.dumps(arch.Rollup(_graph(root, symbols, refs), root).view(""), sort_keys=True))
"""


def test_the_view_is_the_same_in_every_process(tmp_path):
    outs = set()
    for seed in ("0", "1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run([sys.executable, "-c", _SEEDED, str(REPO / "tests"), str(tmp_path)],
                           capture_output=True, text=True, env=env, cwd=REPO)
        assert r.returncode == 0, r.stderr
        outs.add(r.stdout)
    assert len(outs) == 1
    assert json.loads(outs.pop())["cycles"], "the graph of the check holds a cycle"


# ----------------------------------------------------------------------
# The page and its JSON in LynxManager
# ----------------------------------------------------------------------


@pytest.fixture
def map_client(tmp_path):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient
    from lynx.graph import GraphLayer
    from lynx.manager.ui.app import create_app
    code = tmp_path / "code"
    files = {
        "app/main.py": "from core.engine import run\n\ndef main():\n    run()\n",
        "core/engine.py": "from util.text import clean\n\nclass Engine:\n    pass\n\ndef run():\n    clean('x')\n",
        "util/text.py": "def clean(s):\n    return s\n",
    }
    for rel, text in files.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".py"])
    layer.rebuild(force=True)
    from lynx.history import GitHistory
    history = GitHistory(code, tmp_path / "history" / "history.sqlite")
    backend = SimpleNamespace(graph=layer, source_config={"path": str(code)},
                              history_index=lambda days=180: history.commit_index(days=days))
    mgr = SimpleNamespace(backends={"code": backend, "docs": SimpleNamespace(graph=None)},
                          get=lambda name: {"code": backend}[name],
                          list_sources=lambda: [], config=SimpleNamespace(storage_path=str(tmp_path)))
    app = create_app(None)
    app.state.manager = mgr
    return TestClient(app), app, layer


def test_the_page_and_its_views_come_from_the_graph_source(map_client):
    client, app, _ = map_client
    page = client.get("/architecture")
    assert page.status_code == 200 and 'id="arch-svg"' in page.text and '"source": "code"' in page.text
    view = client.get("/api/architecture/view").json()
    assert view["source"] == "code" and {n["id"] for n in view["nodes"]} == {"app", "core", "util"}
    inner = client.get("/api/architecture/view", params={"path": "core"}).json()
    assert {n["id"]: n.get("side") for n in inner["nodes"]} == {"core/engine.py": None, "app": "in", "util": "out"}
    ev = client.get("/api/architecture/edge", params={"a": "app", "b": "core"}).json()
    assert ev["counts"]["calls"] == 1 and ev["refs"][0]["file"] == "app/main.py"
    node = client.get("/api/architecture/node", params={"id": "core/engine.py"}).json()
    assert [d["label"] for d in node["defines"]] == ["Engine"]
    hits = client.get("/api/architecture/search", params={"q": "engine"}).json()["hits"]
    assert hits[0] == {"id": "core/engine.py", "label": "engine.py", "name": "engine.py", "kind": "file",
                       "view": "core", "focus": "core/engine.py"}


def test_a_wrong_folder_or_source_is_a_404(map_client):
    client, _, _ = map_client
    assert client.get("/api/architecture/view", params={"path": "nowhere"}).status_code == 404
    assert client.get("/api/architecture/view", params={"source": "docs"}).status_code == 404
    assert client.get("/api/architecture/edge", params={"a": "app", "b": "nowhere"}).status_code == 404


def test_the_roll_up_is_kept_until_the_graph_changes(map_client, tmp_path):
    client, app, layer = map_client
    client.get("/api/architecture/view")
    first = app.state.architecture["code"][1]
    # the check does not walk the graph: the watcher may be changing it
    for walk in ("number_of_nodes", "number_of_edges"):
        setattr(layer.graph, walk, lambda: (_ for _ in ()).throw(RuntimeError("dictionary changed size")))
    try:
        assert client.get("/api/architecture/view", params={"path": "core"}).status_code == 200
    finally:
        for walk in ("number_of_nodes", "number_of_edges"):
            delattr(layer.graph, walk)
    assert app.state.architecture["code"][1] is first, "a second view rolled the graph up again"
    unchanged = layer.version
    layer.update_file(str(tmp_path / "code" / "util" / "text.py"))
    assert layer.version == unchanged, "a file read again unchanged changes nothing"
    (tmp_path / "code" / "util" / "more.py").write_text("def more():\n    return 1\n", encoding="utf-8")
    layer.update_file(str(tmp_path / "code" / "util" / "more.py"))
    view = client.get("/api/architecture/view", params={"path": "util"}).json()
    assert app.state.architecture["code"][1] is not first
    assert "util/more.py" in {n["id"] for n in view["nodes"]}


def test_the_map_reads_the_graph_held_still_and_says_when_a_rebuild_holds_it(map_client, monkeypatch):
    import threading
    from lynx.manager.ui import architecture as ui
    client, app, layer = map_client
    monkeypatch.setattr(ui, "READ_WAIT", 0.2)
    held, release = threading.Event(), threading.Event()

    def rebuild():
        with layer.reading():
            held.set()
            release.wait(10)

    client.get("/api/architecture/view")  # the roll-up, made while nothing holds the graph
    t = threading.Thread(target=rebuild)
    t.start()
    held.wait(10)
    try:
        assert client.get("/api/architecture/edge", params={"a": "app", "b": "core"}).status_code == 503
        assert client.get("/api/architecture/node", params={"id": "core/engine.py"}).status_code == 503
        assert client.get("/api/architecture/view", params={"path": "core"}).status_code == 200, "the roll-up serves"
        app.state.architecture.clear()
        assert client.get("/api/architecture/view").status_code == 503
    finally:
        release.set()
        t.join()
    assert client.get("/api/architecture/view").status_code == 200


def test_the_code_behind_a_line_skips_what_left_the_graph_after_the_roll_up(tmp_path):
    G = _graph(tmp_path, LAYERS, LAYER_REFS)
    roll = arch.Rollup(G, tmp_path)
    G.remove_node("app/main.py:main")
    assert roll.evidence(G, "app", "util")["total"] == 0
    G.remove_node("core/engine.py:run")
    assert roll.details(G, "core/engine.py")["defines"] == []


# ----------------------------------------------------------------------
# Colours from the history, clusters, hubs
# ----------------------------------------------------------------------


def test_a_folder_counts_a_commit_once_however_many_of_its_files_it_touched(tmp_path):
    roll = arch.Rollup(_graph(tmp_path, LAYERS, LAYER_REFS), tmp_path)
    index = {"since": 1000, "days": 180, "lines": {"core/engine.py": 7, "core/more.py": 3},
             "files": {"core/engine.py": {1, 2, 3}, "core/more.py": {2, 3, 4}, "app/main.py": {5}},
             "commits": {1: (500, "ann", 0), 2: (1500, "ann", 1), 3: (1600, "bob", 0), 4: (1700, "ann", 1),
                         5: (1800, "bob", 0)}}
    nodes = roll.overlay("", index)["nodes"]
    # Ann made 3 of the 4 commits, 75%: two authors are behind 80% of them.
    assert nodes["core"] == {"commits": 4, "recent": 3, "fixes": 2, "authors": 2, "bus": 2, "last": 1700, "lines": 10}
    assert nodes["app"]["commits"] == 1 and nodes["util"]["commits"] == 0


def test_parts_the_same_commits_change_are_paired_and_a_sweep_pairs_nothing(tmp_path):
    roll = arch.Rollup(_graph(tmp_path, LAYERS, []), tmp_path)
    index = {"since": 0, "days": 180, "lines": {},
             "files": {"core/engine.py": {1, 2, 3, 9}, "app/main.py": {1, 2, 3, 9}, "util/text.py": {1, 2, 9}},
             "commits": {1: (10, "ann", 0, 2), 2: (20, "ann", 0, 3), 3: (30, "ann", 0, 2), 9: (40, "ann", 0, 50)}}
    together = roll.overlay("", index)["together"]
    # the sweep (9) counts in neither side of the share: 3 of 3, not 3 of 4
    assert together == [{"a": "app", "b": "core", "n": 3, "share": 1.0}], together


def test_two_knots_of_links_are_two_clusters_and_the_one_many_lean_on_is_a_hub(tmp_path):
    names = ["a1", "a2", "a3", "b1", "b2", "b3", "base"]
    symbols = {f"{n}/m.py": ["f", "g"] for n in names}
    refs = [(f"{x}/m.py:f", f"{y}/m.py:g", "calls") for grp in (("a1", "a2", "a3"), ("b1", "b2", "b3"))
            for x in grp for y in grp if x != y]
    refs += [(f"{x}/m.py:f", "base/m.py:g", "calls") for x in ("a1", "a2", "b1")]
    view = arch.Rollup(_graph(tmp_path, symbols, refs), tmp_path).view("")
    by = {n["id"]: n for n in view["nodes"]}
    a, b = {by[x].get("cluster") for x in ("a1", "a2", "a3")}, {by[x].get("cluster") for x in ("b1", "b2", "b3")}
    assert len(a) == 1 and len(b) == 1 and a != b and None not in a | b, by
    assert by["base"].get("hub") and by["base"]["used_by"] == 3
    assert not by["a1"].get("hub")


def test_the_colours_come_from_git_or_say_why_not(map_client, tmp_path):
    client, _, layer = map_client
    off = client.get("/api/architecture/overlay").json()
    assert off["available"] is False and "git" in off["reason"].lower(), off
    code = tmp_path / "code"
    env = {**os.environ, "GIT_AUTHOR_NAME": "Ann", "GIT_AUTHOR_EMAIL": "ann@example.com",
           "GIT_COMMITTER_NAME": "Ann", "GIT_COMMITTER_EMAIL": "ann@example.com"}
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "fix: start"]):
        subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=code, check=True, capture_output=True, env=env)
    on = client.get("/api/architecture/overlay").json()
    assert on["available"] is True and on["nodes"]["core"]["commits"] == 1 and on["nodes"]["core"]["fixes"] == 1, on


def test_a_part_carries_the_branches_of_its_functions(tmp_path):
    G = _graph(tmp_path, LAYERS, LAYER_REFS)
    for nid, b in (("core/engine.py:run", 4), ("core/engine.py:stop", 2), ("core/more.py:helper", 5)):
        G.nodes[nid]["branches"] = b
    nodes = {n["id"]: n for n in arch.Rollup(G, tmp_path).view("")["nodes"]}
    assert (nodes["core"]["branches"], nodes["app"]["branches"]) == (11, 0)
