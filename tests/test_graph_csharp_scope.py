"""C# base types resolved by C#'s own lookup rules (TASKS_2026-11-24.md, R1).

On a 1.4-million-line C# library 77% of the `inherits` edges were ambiguous:
a base was linked to every type, method and namespace sharing its name
(7,400 edges pointed at methods). These pin the rules that took it to 0.2%.
"""
from __future__ import annotations

from pathlib import Path


def _graph(tmp_path: Path, files: dict):
    code = tmp_path / "code"
    for rel, text in files.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    from lynx.graph import GraphLayer
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".cs"])
    layer.rebuild(force=True)
    return layer._graph


def _bases(G, child: str) -> list:
    return sorted((G.nodes[v].get("label"), d.get("confidence")) for u, v, d in G.edges(data=True)
                  if d.get("relation") == "inherits" and G.nodes[u].get("label") == child)


def test_a_base_is_a_type_not_a_method_or_a_namespace_of_that_name(tmp_path):
    G = _graph(tmp_path, {
        "Shapes/Shape.cs": "namespace Shapes;\npublic class Shape { }\n",
        "Tools/Painter.cs": "namespace Tools;\npublic class Painter { public void Shape() { } }\n",
        "Circle.cs": "using Shapes;\nnamespace App;\npublic class Circle : Shape { }\n",
    })
    assert _bases(G, "Circle") == [("Shape", "resolved")]


def test_a_base_outside_the_codebase_links_to_no_namesake(tmp_path):
    # `Window` is Avalonia's: the codebase's own Window lives in a namespace
    # the file does not import, so no edge at all.
    G = _graph(tmp_path, {
        "Tests/Window.cs": "namespace Graphics.Tests;\npublic class Window { }\n",
        "About.cs": "using Avalonia.Controls;\nnamespace Editor;\npublic class AboutWindow : Window { }\n",
    })
    assert _bases(G, "AboutWindow") == []


def test_project_usings_and_aliases_make_a_base_visible(tmp_path):
    # A csproj `<Using Include="Docs" />` holds for every file of the
    # project; `using Step = Steps.Step;` names Step's namespace.
    G = _graph(tmp_path, {
        "Docs/IUndo.cs": "namespace Docs;\npublic interface IUndo { }\n",
        "Steps/Step.cs": "namespace Steps;\npublic class Step { }\n",
        "App/App.csproj": '<Project Sdk="Microsoft.NET.Sdk">\n  <ItemGroup>\n    <Using Include="Docs" />\n  </ItemGroup>\n</Project>\n',
        "App/Edit.cs": "namespace App;\npublic class Edit : IUndo { }\n",
        "App/Move.cs": "using Step = Steps.Step;\nnamespace App;\npublic class Move : Step { }\n",
    })
    assert _bases(G, "Edit") == [("IUndo", "resolved")]
    assert _bases(G, "Move") == [("Step", "resolved")]


def test_partial_declarations_are_one_type(tmp_path):
    G = _graph(tmp_path, {
        "Loop.A.cs": "namespace Engine;\npublic partial class Loop { }\n",
        "Loop.B.cs": "namespace Engine;\npublic partial class Loop { }\n",
        "Game.cs": "namespace Engine.Games;\npublic class Game : Loop { }\n",
    })
    bases = _bases(G, "Game")
    assert bases and {c for _, c in bases} == {"resolved"}, bases


def _calls(G, caller: str) -> list:
    return sorted(G.nodes[v].get("label") for u, v, d in G.edges(data=True)
                  if d.get("relation") == "calls" and G.nodes[u].get("label") == caller)


CALLS = {
    "Net/Server.cs": ("namespace Net;\npublic class Server {\n  public void Poll() { }\n"
                      "  public void Run() { Poll(); }\n}\n"),
    "Other/Pump.cs": "namespace Other;\npublic class Pump { public void Poll() { } public void Empty() { } }\n",
    "Engine/Loop.cs": ("namespace Engine;\npublic class Systems { public void Add<T>() { } }\n"
                       "public static class LoopExtensions { public static void AddBullets(this Systems s) { } }\n"),
    "Game.cs": ("using Net;\nusing Engine;\nnamespace Game;\npublic class Match {\n"
                "  private Server _server;\n"
                "  public void Tick(Systems systems) {\n"
                "    _server.Poll();\n    var other = new Server(); other.Run();\n"
                "    systems.Add<Match>();\n    systems.AddBullets();\n    Assert.Empty(systems);\n  }\n}\n"),
}


def test_a_csharp_call_binds_by_the_receivers_type_not_by_name(tmp_path):
    # `Poll()` in Server is Server's own, not Pump's namesake; `_server.Poll()`
    # and `other.Run()` go to the declared types; Assert is xUnit's, so its
    # `Empty` is not the codebase's Pump.Empty.
    G = _graph(tmp_path, CALLS)
    assert _calls(G, "Server.Run") == ["Server.Poll"]
    assert _calls(G, "Match.Tick") == ["LoopExtensions.AddBullets", "Server.Poll", "Server.Run", "Systems.Add"]


def test_a_pattern_variable_has_the_type_it_was_tested_from(tmp_path):
    # `Panels is { } panels`, `host is var h` and a `switch` take the tested
    # property's or parameter's type, written `Docking.IHost` from a namespace
    # that reaches it as Docking: `panels.Restore()` is the host's, not the
    # one visible Restore a receiver of no known type would fall to.
    # `o is Docking.Dock { } d` names Dock and types d.
    G = _graph(tmp_path, {
        "Docking/Host.cs": ("namespace App.Docking;\npublic interface IHost { void Restore(int l); }\n"
                            "public class Dock { public void Restore(int l) { } }\n"),
        "Docs/Doc.cs": "namespace App.Docs;\npublic abstract class Doc { public abstract void Restore(byte[] s); }\n",
        "Shell/Shell.cs": ("using App.Docs;\nnamespace App.Shell;\npublic class Shell {\n"
                           "  public Docking.IHost? Panels { get; set; }\n"
                           "  public void Switch(object o, Docking.IHost host) {\n"
                           "    if (Panels is { } panels) panels.Restore(1);\n"
                           "    if (host is var h) h.Restore(2);\n"
                           "    switch (Panels) { case { } s: s.Restore(3); break; }\n"
                           "    if (o is Docking.Dock { } d) d.Restore(4);\n  }\n}\n"),
    })
    assert _calls(G, "Shell.Switch") == ["Dock.Restore", "IHost.Restore"]
    assert ("Shell.Switch", "Dock") in _uses(G)
    assert ("Shell", "IHost") in _uses(G), "a property typed Docking.IHost uses IHost"


def test_an_extension_on_a_type_outside_the_codebase_binds_from_a_typed_receiver(tmp_path):
    # Seen on a real library: `place.Right()` on a Matrix4x4 went to no edge,
    # so the extension class was "used by nothing". `place` is a `var` taken
    # from a method of the type; `param` and `_field` are written Matrix4x4.
    # A Right of the codebase's own Rect, visible too, is not the matrix's;
    # the Vector3 receiver and the extension of a namespace the file does
    # not import bind to nothing.
    G = _graph(tmp_path, {
        "Geo/Rect.cs": "namespace Geo;\npublic class Rect { public float Right() => 0; public float Up() => 0; }\n",
        "Far/Axes.cs": ("using System.Numerics;\nnamespace Far;\n"
                        "public static class FarAxes { public static Vector3 Back(this Matrix4x4 m) => default; }\n"),
        "App/Preview.cs": ("using System.Numerics;\nusing Geo;\nnamespace App;\npublic class Preview {\n"
                           "  internal static Matrix4x4 PlaceOf(int e) => default;\n"
                           "  Matrix4x4 _field;\n"
                           "  public void Draw(Matrix4x4 param, Vector3 v) {\n"
                           "    var place = PlaceOf(1);\n    place.Right();\n    param.Up();\n"
                           "    _field.Forward();\n    v.Right();\n    param.Back();\n  }\n}\n"
                           "internal static class MatrixAxes {\n"
                           "  public static Vector3 Right(this in Matrix4x4 m) => default;\n"
                           "  public static Vector3 Up(this in Matrix4x4 m) => default;\n"
                           "  public static Vector3 Forward(this Matrix4x4 m) => default;\n}\n"),
    })
    assert _calls(G, "Preview.Draw") == ["MatrixAxes.Forward", "MatrixAxes.Right", "MatrixAxes.Up", "Preview.PlaceOf"]


def test_a_generic_extension_is_no_extension_of_a_type_named_t(tmp_path):
    # Seen on a real library: `pass.Schedule(n, batch)` on a `T pass` went to
    # every `Schedule<T>(this T job)` the file sees, by the letter T alone.
    # Which one applies is in their `where` constraints, not in a name.
    G = _graph(tmp_path, {
        "Jobs/Jobs.cs": ("namespace Jobs;\npublic interface IJob { }\npublic interface IJobFor { }\n"
                         "public static class IJobExtensions { public static void Schedule<T>(this T job) where T : struct, IJob { } }\n"
                         "public static class IJobForExtensions {\n"
                         "  public static void Schedule<T>(this T job, int n, int batch) where T : struct, IJobFor { }\n}\n"),
        "Mesh/Simplify.cs": ("using Jobs;\nnamespace Mesh;\npublic static class Simplify {\n"
                             "  static void For<T>(int n, T pass) where T : struct, IJobFor { pass.Schedule(n, 64); }\n}\n"),
    })
    assert _calls(G, "Simplify.For") == []


def test_a_var_takes_no_type_from_overloads_that_return_different_ones(tmp_path):
    # `Make(1)` and `Make("a")` return Server and Pump: `x` has no one type,
    # and `x.Poll()` stays unbound rather than picking one of them.
    G = _graph(tmp_path, {
        "Net/Server.cs": "namespace Net;\npublic class Server { public void Poll() { } }\n",
        "Net/Pump.cs": "namespace Net;\npublic class Pump { public void Poll() { } }\n",
        "Net/Maker.cs": ("namespace Net;\npublic class Maker {\n  Server Make(int a) => null;\n  Pump Make(string a) => null;\n"
                         "  public void Go() { var x = Make(1); x.Poll(); }\n}\n"),
    })
    assert "Server.Poll" not in _calls(G, "Maker.Go") and "Pump.Poll" not in _calls(G, "Maker.Go")


def test_a_var_from_a_generic_method_takes_no_type_parameter_for_a_type(tmp_path):
    # `Read<GraphDef>(..)` returns T: `def` is a GraphDef, not a "T", and
    # `def.Attach()` is still the one Attach the file sees.
    G = _graph(tmp_path, {
        "Graphs/GraphDef.cs": "namespace Graphs;\npublic class GraphDef { public GraphDef Attach() => this; }\n",
        "Graphs/GraphJson.cs": ("namespace Graphs;\npublic static class GraphJson {\n"
                                "  static T Read<T>(string json) where T : new() => new T();\n"
                                "  public static GraphDef Load(string json) { var def = Read<GraphDef>(json); return def.Attach(); }\n}\n"),
    })
    assert _calls(G, "GraphJson.Load") == ["GraphDef.Attach", "GraphJson.Read"]


def test_a_type_nested_in_another_class_does_not_hide_the_one_a_using_brings(tmp_path):
    # Seen on a real library: a test of the namespace nests a stand-in
    # `Session` in another test class; `Session` in a test file of that
    # namespace is the library's, which `using Net.Sessions;` brings, for a
    # receiver as for a base. A type nested in a base is the derived type's own.
    G = _graph(tmp_path, {
        "Net/Session.cs": "namespace Net.Sessions;\npublic sealed class Session { public void TransitionTo(int s) { } }\n",
        "Tests/Crypto.cs": ("namespace Net.Tests;\npublic class CryptoTests {\n"
                            "  sealed class Session { public void TransitionTo(int s) { } }\n}\n"),
        "Tests/States.cs": ("using Net.Sessions;\nnamespace Net.Tests;\npublic class StateTests {\n"
                            "  static Session NewSession() => null;\n"
                            "  public void Moves() { var s = NewSession(); s.TransitionTo(1); }\n}\n"),
        "Tests/Base.cs": ("namespace Net.Tests;\npublic class Fixture { public class Probe { public void Go() { } } }\n"
                          "public class Uses : Fixture { Probe _p; public void Run() { _p.Go(); } }\n"),
    })
    assert _calls(G, "StateTests.Moves") == ["Session.TransitionTo", "StateTests.NewSession"]
    assert _bases(G, "Uses") == [("Fixture", "resolved")]
    assert _calls(G, "Uses.Run") == ["Fixture.Probe.Go"]


def test_a_nested_type_is_seen_through_an_alias_a_using_static_or_its_outer_name(tmp_path):
    # Seen on a real library: test files share a fixture nested in another
    # test class, by `using Rig = ...Tests.Rig;` or `using static
    # ...TicketLimitsTests;`, and a format writes `ProbeFile.Crc32C.Of(..)`.
    G = _graph(tmp_path, {
        "Tests/Flush.cs": ("namespace Net.Tests;\npublic sealed class FlushTests {\n"
                           "  internal sealed class Rig { public void Pump() { } }\n}\n"),
        "Tests/Limits.cs": ("namespace Net.Tests;\npublic sealed class LimitsTests {\n"
                            "  internal sealed class Recorder { public void Enqueue() { } }\n}\n"),
        "Tests/Other.cs": ("using Rig = Net.Tests.FlushTests.Rig;\nusing static Net.Tests.LimitsTests;\nnamespace Net.Tests.More;\n"
                           "public sealed class OtherTests {\n"
                           "  public void Go(Rig rig, Recorder inner) { rig.Pump(); inner.Enqueue(); }\n}\n"),
        "Probes/ProbeFile.cs": ("namespace Probes;\npublic static class ProbeFile {\n"
                                "  public static class Crc32C { public static uint Of(uint c) => c; }\n}\n"),
        "Probes/Writer.cs": "namespace Probes;\npublic static class Writer { public static uint Sum() => ProbeFile.Crc32C.Of(0); }\n",
        "Probes/Shape.cs": "namespace Probes;\npublic static class Shape { public static int Of(int x) => x; }\n",
        # `Map.Definitions.Layer()`: Map a property of a partial type, declared
        # in another file, and Definitions a property named after its type
        "Maps/Definitions.cs": "namespace Maps;\npublic class Definitions { public int Layer(int id) => id; }\n",
        "Maps/Grid.cs": "namespace Maps;\npublic class Grid { public int Layer(int id) => id; }\n",
        "Maps/Editor.cs": "namespace Maps;\npublic partial class Editor { public Level Map { get; } }\npublic class Level { public Definitions Definitions { get; } }\n",
        "Maps/Editor.Bake.cs": "namespace Maps;\npublic partial class Editor { public int Bake() => Map.Definitions.Layer(1); }\n",
    })
    assert _calls(G, "OtherTests.Go") == ["FlushTests.Rig.Pump", "LimitsTests.Recorder.Enqueue"]
    assert _calls(G, "Writer.Sum") == ["ProbeFile.Crc32C.Of"]
    assert _calls(G, "Editor.Bake") == ["Definitions.Layer"]


CLASS_OVER_INTERFACE = {
    "Ui/ISource.cs": "namespace Ui;\npublic interface ISource { void SetFrame(int f); }\n",
    "Tests/Keys.cs": ("using Ui;\nnamespace Tests;\npublic class KeysTests {\n"
                      "  private class Keys : ISource { public void SetFrame(int f) { } }\n"
                      "  private sealed class Scrubbed : Keys, ISource { public void Scrub(int f) { SetFrame(f); } }\n}\n"),
}


def test_a_class_member_wins_over_the_interface_it_implements(tmp_path):
    # Seen on a real library: `SetFrame(f)` in a type deriving from `Keys`
    # and naming `ISource` again went to Keys.SetFrame in one process and to
    # ISource.SetFrame in the next, by the order of a set. C# binds the class's.
    G = _graph(tmp_path, CLASS_OVER_INTERFACE)
    assert _calls(G, "KeysTests.Scrubbed.Scrub") == ["KeysTests.Keys.SetFrame"]


def test_the_class_over_interface_choice_holds_for_every_hash_seed(tmp_path):
    import subprocess
    import sys
    import textwrap
    script = tmp_path / "seed.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        from pathlib import Path
        sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / "src")!r})
        from lynx.graph import GraphLayer
        code = Path(sys.argv[1]) / "code"
        for rel, text in {CLASS_OVER_INTERFACE!r}.items():
            (code / rel).parent.mkdir(parents=True, exist_ok=True)
            (code / rel).write_text(text, encoding="utf-8")
        layer = GraphLayer(storage_dir=Path(sys.argv[1]) / "graph", codebase_path=code, supported_extensions=[".cs"])
        layer.rebuild(force=True)
        G = layer._graph
        print(sorted(G.nodes[v]["label"] for u, v, d in G.edges(data=True)
                     if d.get("relation") == "calls" and G.nodes[u].get("label") == "KeysTests.Scrubbed.Scrub"))
    """), encoding="utf-8")
    seen = set()
    for seed in range(6):
        run = tmp_path / f"s{seed}"
        out = subprocess.run([sys.executable, str(script), str(run)], capture_output=True, text=True,
                             env={**__import__("os").environ, "PYTHONHASHSEED": str(seed)}, check=True)
        seen.add(out.stdout.strip().splitlines()[-1])
    assert seen == {"['KeysTests.Keys.SetFrame']"}


def test_an_inherited_method_is_found_in_the_base(tmp_path):
    # Bases are resolved before calls: `base.Start()`, `BaseOnly()` and
    # `_child.BaseOnly()` all live in BaseServer.
    G = _graph(tmp_path, {
        "Net/BaseServer.cs": "namespace Net;\npublic class BaseServer { public virtual void Start() { } public void BaseOnly() { } }\n",
        "Net/ChildServer.cs": ("namespace Net;\npublic class ChildServer : BaseServer {\n"
                               "  public override void Start() { }\n  public void Boot() { base.Start(); BaseOnly(); }\n}\n"),
        "Game/Runner.cs": "using Net;\nnamespace Game;\npublic class Runner {\n  private ChildServer _srv;\n  public void Go() { _srv.BaseOnly(); }\n}\n",
    })
    assert _calls(G, "ChildServer.Boot") == ["BaseServer.BaseOnly", "BaseServer.Start"]
    assert _calls(G, "Runner.Go") == ["BaseServer.BaseOnly"]


def test_an_update_to_a_base_list_rebinds_the_inherited_calls_elsewhere(tmp_path):
    code = tmp_path / "code"
    files = {
        "Net/BaseServer.cs": "namespace Net;\npublic class BaseServer { public void BaseOnly() { } }\n",
        "Net/ChildServer.cs": "namespace Net;\npublic class ChildServer : BaseServer { }\n",
        "Game/Runner.cs": "using Net;\nnamespace Game;\npublic class Runner {\n  private ChildServer _srv;\n  public void Go() { _srv.BaseOnly(); }\n}\n",
    }
    for rel, text in files.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    from lynx.graph import GraphLayer
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".cs"])
    layer.rebuild(force=True)
    assert _calls(layer.graph, "Runner.Go") == ["BaseServer.BaseOnly"]
    (code / "Net" / "ChildServer.cs").write_text("namespace Net;\npublic class ChildServer { }\n", encoding="utf-8")
    layer.update_file(str(code / "Net" / "ChildServer.cs"))
    assert _calls(layer.graph, "Runner.Go") == [], "ChildServer no longer inherits BaseOnly"


def test_an_update_drops_a_type_reference_that_became_ambiguous(tmp_path):
    code = tmp_path / "code"
    files = {
        "W1/Rain.cs": "namespace W1;\npublic class Rain { }\n",
        "Setup.cs": "using W1;\nusing W2;\nnamespace Game;\npublic class Setup { public object Make() => new Rain(); }\n",
    }
    for rel, text in files.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    from lynx.graph import GraphLayer
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".cs"])
    layer.rebuild(force=True)
    uses = lambda: [(layer.graph.nodes[u].get("label"), layer.graph.nodes[v].get("label"))  # noqa: E731
                    for u, v, d in layer.graph.edges(data=True) if d.get("relation") == "uses_type"]
    assert uses() == [("Setup.Make", "Rain")]
    (code / "W2").mkdir()
    (code / "W2" / "Rain.cs").write_text("namespace W2;\npublic class Rain { }\n", encoding="utf-8")
    layer.update_file(str(code / "W2" / "Rain.cs"))
    assert uses() == [], "two visible Rain types: the reference is ambiguous and gets no edge"


def test_a_type_named_by_new_typeof_generics_and_signatures_is_used(tmp_path):
    # A system registered as `Add<Rain>()` or `typeof(Fog)` is used even if
    # nothing calls its methods: those references are `uses_type` edges.
    G = _graph(tmp_path, {
        "Weather/Kinds.cs": ("namespace Weather;\npublic class Rain { }\npublic class Fog { }\npublic class Wind { }\n"
                             "public class Hail { }\npublic class Snow { }\n"),
        "Other/Rain.cs": "namespace Other;\npublic class Rain { }\n",
        "Setup.cs": ("using Weather;\nnamespace Game;\npublic class Setup {\n  private Snow _snow;\n"
                     "  public Hail Make(Wind w) {\n    systems.Add<Rain>();\n    var t = typeof(Fog);\n"
                     "    return new Hail();\n  }\n}\n"),
    })
    used = sorted((G.nodes[u].get("label"), G.nodes[v].get("label"), (G.nodes[v].get("file") or "").replace("\\", "/").split("/")[-2])
                  for u, v, d in G.edges(data=True) if d.get("relation") == "uses_type")
    assert used == [("Setup", "Snow", "Weather"), ("Setup.Make", "Fog", "Weather"), ("Setup.Make", "Hail", "Weather"),
                    ("Setup.Make", "Rain", "Weather"), ("Setup.Make", "Wind", "Weather")], used


def _uses(G) -> list:
    return sorted((G.nodes[u].get("label"), G.nodes[v].get("label"))
                  for u, v, d in G.edges(data=True) if d.get("relation") == "uses_type")


def test_every_place_a_type_is_written_is_a_use(tmp_path):
    # Attributes (`[Marker]` is MarkerAttribute), a field's generic arguments
    # and initializer, a base's generic argument, a constraint, locals,
    # casts, `as`, `catch`, arrays, `default`, tuples.
    kinds = ["MarkerAttribute", "Key", "Val", "Info", "Arg", "IRule", "Local", "Cast", "AsT", "MyEx", "Elem",
             "Def", "Left"]
    G = _graph(tmp_path, {
        "Kinds.cs": "namespace K;\n" + "".join(f"public class {k} {{ }}\n" for k in kinds) + "public class Base<T> { }\n",
        "Setup.cs": ("using K;\nnamespace Game;\n[Marker]\npublic class Setup<T> : Base<Arg> where T : IRule {\n"
                     "  private Dictionary<Key, Val> _m = new() { [1] = new Info() };\n"
                     "  public void Run(object o) {\n"
                     "    Local l = null; var c = (Cast)o; var z = o as AsT; var a = new Elem[3];\n"
                     "    var d = default(Def); (Left x, int y) t = default;\n"
                     "    try { } catch (MyEx e) { }\n  }\n}\n"),
    })
    used = _uses(G)
    assert {v for u, v in used if u == "Setup"} == {"MarkerAttribute", "Key", "Val", "Info", "Arg", "IRule"}, used
    assert {v for u, v in used if u == "Setup.Run"} == {"Local", "Cast", "AsT", "Elem", "Def", "Left", "MyEx"}, used


def test_two_nested_types_of_one_name_are_each_their_outers(tmp_path):
    G = _graph(tmp_path, {
        "Runners.cs": ("namespace Work;\npublic class SharedRunner {\n  public object Add() => new Registration();\n"
                       "  private sealed class Registration { }\n}\n"
                       "public class StepRunner {\n  public object Add() => new Registration();\n"
                       "  private sealed class Registration { }\n}\n"),
    })
    assert _uses(G) == [("SharedRunner.Add", "SharedRunner.Registration"), ("StepRunner.Add", "StepRunner.Registration")]


def test_a_nested_type_named_in_a_field_of_its_outer_type_is_used(tmp_path):
    # `Dictionary<int, MsgInfo>` named only Dictionary, which is not the
    # codebase's: MsgInfo looked unused.
    G = _graph(tmp_path, {
        "Codec.cs": ("namespace Net;\npublic static class Codec {\n  private record struct MsgInfo(int Length);\n"
                     "  private static readonly Dictionary<int, MsgInfo> Info = new();\n}\n"),
    })
    assert _uses(G) == [("Codec", "Codec.MsgInfo")]


def test_a_field_of_the_base_type_does_not_hide_the_inheritance(tmp_path):
    G = _graph(tmp_path, {
        "Node.cs": "namespace Tree;\npublic class Node { }\npublic class Group : Node { private Node _first; }\n",
    })
    assert _bases(G, "Group") == [("Node", "resolved")]


def test_an_extension_block_holds_methods_not_one_long_function(tmp_path):
    G = _graph(tmp_path, {
        "Ext.cs": ("namespace Util;\npublic static class SizeExtensions {\n"
                   "  extension(int value) {\n    public int Twice() => value * 2;\n    public int Half() => value / 2;\n  }\n}\n"),
    })
    labels = {d.get("label") for _, d in G.nodes(data=True) if d.get("kind") == "function"}
    assert "SizeExtensions.Twice" in labels and "SizeExtensions.Half" in labels, labels
    assert "SizeExtensions.extension" not in labels


# A file with a statement left half written, as it is while someone types it:
# the grammar puts the whole class into an ERROR node, as loose tokens
# (`public`, `class`, `Box`, the base list, `{`, the members, `}`). A newer
# grammar did the same to a whole 2,400-line class of a real library over a
# valid line, and the class and everything it owned left the graph.
HALF_WRITTEN = (
    "namespace A;\n\n"
    "public class Base { }\n\n"
    "public sealed class Box : Base\n{\n"
    "    private int _n;\n\n"
    "    public Box(int n) { _n = n; }\n\n"
    "    public void Bad() { if (x) else }\n\n"
    "    public int Count() => _n;\n}\n"
)


def test_a_class_the_grammar_left_in_pieces_is_put_back_together(tmp_path):
    # (`Bad` swallows `Count` and the closing brace: that much is the grammar's.)
    G = _graph(tmp_path, {"Box.cs": HALF_WRITTEN})
    box = [n for n, d in G.nodes(data=True) if d.get("label") == "Box" and d.get("kind") == "class"]
    assert box, "the class is in the graph"
    owned = sorted(G.nodes[v]["label"] for _, v, d in G.out_edges(box[0], data=True) if d.get("relation") == "contains")
    assert owned == ["Box.Bad", "Box.Box"]
    assert _bases(G, "Box") == [("Base", "resolved")]


def test_a_csharp_base_is_never_a_python_class_of_its_name(tmp_path):
    # A Python class has no namespace, as a global C# type has none: in a
    # source with both, the C# file's `Item` from `using Game.Data;` is the
    # C# one, never the Python tool's.
    code = tmp_path / "code"
    files = {
        "Data/Item.cs": "namespace Game.Data;\npublic class Item { }\n",
        "tools/item.py": "class Item:\n    pass\n",
        "Sword.cs": "using Game.Data;\nnamespace Game;\npublic class Sword : Item { }\n",
    }
    for rel, text in files.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    from lynx.graph import GraphLayer
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".cs", ".py"])
    layer.rebuild(force=True)
    G = layer._graph
    edges = [(G.nodes[v].get("file", ""), d.get("confidence")) for u, v, d in G.edges(data=True)
             if d.get("relation") == "inherits" and G.nodes[u].get("label") == "Sword"]
    assert len(edges) == 1 and edges[0][0].endswith("Item.cs") and edges[0][1] == "resolved", edges


# A project sees the types of the projects it references, directly or through
# others, and no other: a benchmark's global `BenchContent.Add` is not what a
# library's `Context.Current.Add(1)` calls, and the benchmark's own global
# `Logbook` is not the library's. On a 1.4-million-line library 4,449 calls
# and type uses went to a project the caller's project does not reference,
# and drew cycles between src, tests and benchmarks that the build forbids.
def _proj(*refs):
    items = "".join(f'    <ProjectReference Include="{r}" />\n' for r in refs)
    return f'<Project Sdk="Microsoft.NET.Sdk">\n  <ItemGroup>\n{items}  </ItemGroup>\n</Project>\n'


PROJECTS = {
    "src/Core/Core.csproj": _proj(),
    "src/Core/Log.cs": "namespace Core;\npublic class Logbook { public void Write() { } }\n",
    "src/Atlas/Atlas.csproj": _proj(r"..\Core\Core.csproj"),
    "src/Atlas/Reader.cs": ("using Core;\nnamespace Atlas;\npublic class Reader {\n"
                            "  public void Read(Logbook log) { Context.Current.Add(1); log.Write(); }\n}\n"),
    "bench/Bench/Bench.csproj": _proj(r"..\..\src\Atlas\Atlas.csproj"),
    "bench/Bench/Program.cs": ("public static class BenchContent { public static void Add(int x) { } }\n"
                               "public class Logbook { }\n"
                               "public static class Run { public static void Go(Atlas.Reader r, Core.Logbook l) { } }\n"),
    "tools/Tool/Tool.csproj": _proj(r"$(RepoRoot)src\Core\Core.csproj"),
    "tools/Tool/Probe.cs": "public class Probe { public void Poke() { Context.Current.Add(2); } }\n",
}


def test_a_project_sees_only_the_projects_it_references(tmp_path):
    G = _graph(tmp_path, PROJECTS)
    assert _calls(G, "Reader.Read") == ["Logbook.Write"], "a call bound into a project Atlas does not reference"
    used = {(G.nodes[u].get("label"), Path(G.nodes[v].get("file")).name) for u, v, d in G.edges(data=True)
            if d.get("relation") == "uses_type"}
    assert ("Reader.Read", "Log.cs") in used and ("Reader.Read", "Program.cs") not in used, used
    # Bench reaches Core through Atlas.
    assert {("Run.Go", "Reader.cs"), ("Run.Go", "Log.cs")} <= used, used
    # A reference the graph cannot read leaves the project's lookup as it was.
    assert _calls(G, "Probe.Poke") == ["BenchContent.Add"]


def _tree(root: Path, files: dict):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


def test_the_project_file_is_read_as_msbuild_reads_it(tmp_path):
    import os
    from lynx.graph.builder import msbuild_project_refs
    root = tmp_path / "repo"
    app = (
        '<Project Sdk="Microsoft.NET.Sdk">\n'
        "  <!-- <ProjectReference Include=\"..\\Old\\Old.csproj\" /> -->\n"
        "  <ItemGroup>\n"
        "    <ProjectReference Condition=\"'$(TargetFramework)'=='net8.0'\" Include=\"..\\Lib\\Lib.csproj\" />\n"
        "    <ProjectReference Include='..\\Net\\Net.csproj;..\\Io\\Io.csproj' />\n"
        "    <Compile Include=\"$(MSBuildThisFileDirectory)..\\Common\\Version.cs\" Link=\"Version.cs\" />\n"
        "    <Compile Include=\"Inner\\**\\*.cs\" />\n"
        "  </ItemGroup>\n"
        "  <Import Project=\"$(MSBuildToolsPath)\\Microsoft.CSharp.targets\" />\n"
        "  <Import Project=\"..\\Shared\\Shared.projitems\" Label=\"Shared\" />\n"
        "  <Import Project=\"..\\build\\refs.props\" />\n"
        "</Project>\n")
    _tree(root, {
        "src/App/App.csproj": app,
        "src/build/refs.props": '<Project><ItemGroup><ProjectReference Include="..\\Data\\Data.csproj" /></ItemGroup></Project>\n',
        "src/Shared/Shared.projitems": "<Project />\n",
        "Directory.Build.props": '<Project><ItemGroup><ProjectReference Include="tools\\T.csproj" /></ItemGroup></Project>\n',
    })
    app_dir = str(root / "src" / "App")
    refs, linked = msbuild_project_refs(app_dir, str(root))
    up = lambda *p: os.path.normpath(os.path.join(str(root), *p))
    assert refs == {up("src", "Lib"), up("src", "Net"), up("src", "Io"), up("src", "Data"), up("src", "App", "tools")}
    assert linked == {up("src", "Common", "Version.cs"), up("src", "Shared", "Shared.projitems")}
    # the folder above the root is not read, whatever the case of the drive letter
    (tmp_path / "Directory.Build.props").write_text(
        '<Project><ItemGroup><ProjectReference Include="Outside.csproj" /></ItemGroup></Project>\n', encoding="utf-8")
    other_case = str(root)[0].swapcase() + str(root)[1:]
    assert msbuild_project_refs(app_dir, other_case)[0] == refs


def test_outside_files_by_pattern_link_their_folder_and_an_unknown_property_sees_everything(tmp_path):
    import os
    from lynx.graph.builder import msbuild_project_refs
    root = tmp_path / "repo"
    _tree(root, {"App/App.csproj": '<Project><ItemGroup><Compile Include="..\\Shared\\**\\*.cs" /></ItemGroup></Project>\n'})
    assert msbuild_project_refs(str(root / "App"), str(root)) == (set(), {os.path.join(str(root), "Shared", "*")})
    for i, item in enumerate(('<Compile Include="$(SdkDir)Source\\*.cs" />', '<ProjectReference Include="..\\*\\*.csproj" />')):
        other = tmp_path / f"r{i}"
        _tree(other, {"App/App.csproj": f"<Project><ItemGroup>{item}</ItemGroup></Project>\n"})
        assert msbuild_project_refs(str(other / "App"), str(other)) is None, item


def test_one_qualified_name_in_two_projects_is_two_types(tmp_path):
    # Partial declarations of a name are one type, but only within one
    # project: the call binds to the Pool of the project App references.
    G = _graph(tmp_path, {
        "Core/Core.csproj": _proj(),
        "Core/Pool.cs": "namespace Game;\npublic static class Pool { public static void Rent() { } }\n",
        "Legacy/Legacy.csproj": _proj(),
        "Legacy/Pool.cs": "namespace Game;\npublic static class Pool { public static void Rent() { } }\n",
        "App/App.csproj": _proj(r"..\Core\Core.csproj"),
        "App/Unit.cs": "namespace Game;\npublic class Unit { public void Spawn() { Pool.Rent(); } }\n",
    })
    targets = sorted(Path(G.nodes[v]["file"]).parent.name for u, v, d in G.edges(data=True)
                     if d.get("relation") == "calls" and G.nodes[u].get("label", "").endswith("Unit.Spawn"))
    assert targets == ["Core"], targets
