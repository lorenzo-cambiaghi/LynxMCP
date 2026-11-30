"""Code nothing reaches (lynx/dead_code.py): the graph has no edge to it and
its name is written nowhere but its own declaration."""
from __future__ import annotations

from lynx.dead_code import TEXT_EXTENSIONS, find, word_counts
from lynx.fs_scan import list_candidate_files

FILES = {
    "app/core.py": (
        "import json\nfrom app.embed import Emb\n\n\n"
        "def used_helper():\n    return 1\n\n\n"
        "def run():\n    return used_helper()\n\n\n"
        "def _forgotten():\n    return 2\n\n\n"
        "def orphan_public():\n    return 3\n\n\n"
        "def named_in_config():\n    return 4\n\n\n"
        "@route('/x')\ndef wired_by_decorator():\n    return 5\n\n\n"
        "def build():\n    return Emb()\n\n\n"
        "def main():\n    run()\n    build()\n"),
    "app/embed.py": (
        "from somewhere import BaseEmbedding\n\n\n"
        "class Emb(BaseEmbedding):\n    def _aget_query_thing(self):\n        return 1\n\n\n"
        # object is no base that calls anything
        "class Plain(object):\n    def untouched_too(self):\n        return 2\n\n\n"
        "def make():\n    return Plain()\n"),
    "app/lonely.py": "def lonely_one():\n    return 1\n\n\ndef lonely_two():\n    return 2\n",
    "settings.json": '{"handler": "named_in_config"}\n',
    "tests/test_core.py": "from app.core import run\n\n\ndef test_run():\n    run()\n\n\ndef helper_nobody_calls():\n    pass\n",
    "Tools/Maps.cs": (
        "namespace Tools;\n"
        "public class Maps : BaseModule {\n"
        "  [EditorAction(\"Brush\")]\n"
        "  private void ModeBrushing() { }\n"
        "  private bool IsModeBrushing() => true;\n"
        "  public override void Started() { }\n"
        "  private void NeverCalledAtAll() { }\n"
        "}\n"
        "public struct TextHandler {\n  public void AppendLiteral(string s) { }\n}\n"
        "public static class VectorExtras {\n  public static int Twice(this int x) => x * 2;\n}\n"
        "public class Caller {\n  public int Go() { new Maps(); new Derived(); new Primary(1, \"\"); new Mover();"
        " return 3.Twice(); }\n}\n"
        # the base is the codebase's, the method it overrides is its outside base's
        "public class Middle : OutsideBase { }\n"
        "public class Derived : Middle {\n  public override void OnlyHere() { }\n}\n"
        # a primary constructor names no base; an attribute above a type does not hide its base
        "public class Primary(int x, string y) {\n  public void Untouched() { }\n}\n"
        "[System.Serializable]\npublic class Mover : MonoBehaviour {\n  public void LateTick() { }\n}\n"),
}


def _find(tmp_path, **kw):
    code = tmp_path / "code"
    for rel, text in FILES.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    from lynx.graph import GraphLayer
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".py", ".cs"])
    layer.rebuild(force=True)
    counts = word_counts(list_candidate_files(code, [".py", ".cs", *TEXT_EXTENSIONS]))
    return find(layer.graph, code, counts, **kw)


def test_only_what_nothing_names_is_reported_with_its_tier(tmp_path):
    out = _find(tmp_path)
    got = {(s["label"], s["tier"]) for s in out["symbols"]}
    # Caller and TextHandler: types nobody names (TextHandler's AppendLiteral
    # is the compiler's to call, and is not reported). VectorExtras is not:
    # its member is called. named_in_config is written in settings.json.
    assert got == {("_forgotten", "high"), ("Maps.NeverCalledAtAll", "high"), ("orphan_public", "medium"),
                   ("lonely_one", "medium"), ("lonely_two", "medium"), ("Caller", "medium"),
                   ("TextHandler", "medium"), ("Primary.Untouched", "medium"),
                   ("Plain.untouched_too", "medium"), ("make", "medium")}, got
    assert out["files"] == [{"path": "app/lonely.py", "symbols": 2, "tier": "medium"}]


def test_what_a_framework_or_a_convention_may_call_is_low_and_listed_only_when_asked(tmp_path):
    low = {s["label"] for s in _find(tmp_path, include_low=True)["symbols"] if s["tier"] == "low"}
    assert low == {"wired_by_decorator", "Emb._aget_query_thing", "Maps.ModeBrushing", "Maps.IsModeBrushing",
                   "Maps.Started", "Derived.OnlyHere", "Mover.LateTick"}, low


def test_an_edge_in_the_graph_is_enough_whatever_the_text_says(tmp_path):
    import networkx as nx
    G = nx.DiGraph()
    f = str(tmp_path / "a.py")
    (tmp_path / "a.py").write_text("def target():\n    pass\n\n\ndef caller():\n    pass\n", encoding="utf-8")
    G.add_node("t", kind="function", label="target", file=f, start_line=1, end_line=2)
    G.add_node("c", kind="function", label="caller", file=f, start_line=5, end_line=6)
    G.add_edge("c", "t", relation="calls")
    out = find(G, tmp_path, {"target": 1, "caller": 1})
    assert [s["label"] for s in out["symbols"]] == ["caller"]
