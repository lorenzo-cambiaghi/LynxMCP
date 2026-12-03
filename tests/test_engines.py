"""Game engines' own files (lynx/engines.py): Unity scenes, prefabs and
assets that attach scripts, Godot scenes that attach scripts and connect
signals, and the C# lookup within Unity's assemblies (graph/unity_asm.py)."""
from __future__ import annotations

import json
from pathlib import Path

from lynx import engines

GUID_PLAYER = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
GUID_SPAWN = "0f1e2d3c4b5a69788796a5b4c3d2e1f0"
GUID_DATA = "11112222333344445555666677778888"


def _write(root: Path, files: dict):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


def _meta(guid):
    return f"fileFormatVersion: 2\nguid: {guid}\nMonoImporter:\n  serializedVersion: 2\n"


SCENE = f"""%YAML 1.1
%TAG !u! tag:unity3d.com,2011:
--- !u!1 &100
GameObject:
  m_Name: Player
  m_Component:
  - component: {{fileID: 200}}
--- !u!114 &200
MonoBehaviour:
  m_GameObject: {{fileID: 100}}
  m_Enabled: 1
  m_Script: {{fileID: 11500000, guid: {GUID_PLAYER}, type: 3}}
  m_Name:
  m_EditorClassIdentifier:
  speed: 3
--- !u!1 &300
GameObject:
  m_Name: Spawner
--- !u!114 &400
MonoBehaviour:
  m_GameObject: {{fileID: 300}}
  m_Script: {{fileID: 11500000, guid: {GUID_SPAWN}, type: 3}}
  m_Name:
--- !u!114 &500
MonoBehaviour:
  m_GameObject: {{fileID: 300}}
  m_Script: {{fileID: 11500000, guid: ffffffffffffffffffffffffffffffff, type: 3}}
"""

ASSET = f"""%YAML 1.1
--- !u!114 &11400000
MonoBehaviour:
  m_GameObject: {{fileID: 0}}
  m_Script: {{fileID: 11500000, guid: {GUID_DATA}, type: 3}}
  m_Name: EnemyStats
"""


def test_unity_scenes_prefabs_and_assets_name_the_scripts_they_attach(tmp_path):
    _write(tmp_path, {
        "Assets/Scripts/Player.cs": "public class Player : MonoBehaviour { }\n",
        "Assets/Scripts/Player.cs.meta": _meta(GUID_PLAYER),
        "Assets/Scripts/Spawner.cs": "public class Spawner : MonoBehaviour { }\n",
        "Assets/Scripts/Spawner.cs.meta": _meta(GUID_SPAWN),
        "Assets/Scripts/Stats.cs": "public class Stats : ScriptableObject { }\n",
        "Assets/Scripts/Stats.cs.meta": _meta(GUID_DATA),
        "Assets/Scripts/Unused.cs": "public class Unused : MonoBehaviour { }\n",
        "Assets/Scenes/Main.unity": SCENE,
        "Assets/Prefabs/Hero.prefab": SCENE.replace("m_Name: Player", "m_Name: Hero"),
        "Assets/Data/EnemyStats.asset": ASSET,
        # A variant whose GameObject lives in its base prefab: no name here,
        # and the empty m_Name of the component is not the next line.
        "Assets/Prefabs/HeroVariant.prefab": ("%YAML 1.1\n--- !u!114 &7\nMonoBehaviour:\n"
                                              "  m_GameObject: {fileID: 999}\n"
                                              f"  m_Script: {{fileID: 11500000, guid: {GUID_PLAYER}, type: 3}}\n"
                                              "  m_Name: \n  m_EditorClassIdentifier: \n"),
        "Library/Cache/Old.prefab": SCENE,
    })
    idx = engines.engine_index(str(tmp_path))
    assert idx["scripts"] == {
        "Assets/Scripts/Player.cs": [("Assets/Prefabs/Hero.prefab", "Hero"), ("Assets/Prefabs/HeroVariant.prefab", ""),
                                     ("Assets/Scenes/Main.unity", "Player")],
        "Assets/Scripts/Spawner.cs": [("Assets/Prefabs/Hero.prefab", "Spawner"),
                                      ("Assets/Scenes/Main.unity", "Spawner")],
        "Assets/Scripts/Stats.cs": [("Assets/Data/EnemyStats.asset", "EnemyStats")],
    }, "a script missing from the project, and Unity's Library, say nothing"
    assert idx["assets_read"] == 4


def test_the_index_does_not_follow_the_order_a_folder_is_listed_in(tmp_path, monkeypatch):
    """Windows lists a folder by name, Linux in no order: the same project
    gives the same index either way."""
    import os
    _write(tmp_path, {
        "Assets/Scripts/Player.cs": "public class Player : MonoBehaviour { }\n",
        "Assets/Scripts/Player.cs.meta": _meta(GUID_PLAYER),
        "Assets/Scenes/Main.unity": SCENE,
        "Assets/Prefabs/Hero.prefab": SCENE.replace("m_Name: Player", "m_Name: Hero"),
        "Assets/Prefabs/Boss.prefab": SCENE.replace("m_Name: Player", "m_Name: Boss"),
    })

    def backwards(top):
        names = os.listdir(top)
        dirs = sorted((n for n in names if os.path.isdir(os.path.join(top, n))), reverse=True)
        files = sorted((n for n in names if not os.path.isdir(os.path.join(top, n))), reverse=True)
        yield top, dirs, files
        for d in dirs:  # the caller's pruning of `dirs` holds, as in os.walk
            yield from backwards(os.path.join(top, d))

    by_name = engines.engine_index(str(tmp_path))
    monkeypatch.setattr(engines.os, "walk", backwards)
    assert engines.engine_index(str(tmp_path)) == by_name
    assert [scene for scene, _ in by_name["scripts"]["Assets/Scripts/Player.cs"]] == [
        "Assets/Prefabs/Boss.prefab", "Assets/Prefabs/Hero.prefab", "Assets/Scenes/Main.unity"]


GODOT_SCENE ="""[gd_scene load_steps=3 format=3 uid="uid://abc"]

[ext_resource type="Script" path="res://scripts/player.gd" id="1_pl"]
[ext_resource type="Script" path="res://scripts/Hud.cs" id="2_hud"]
[ext_resource type="Texture2D" path="res://icon.svg" id="3_ic"]
[ext_resource type="Script" path="res://scripts/panel.gd" id="4_pn"]

[node name="Main" type="Node2D"]

[node name="Player" type="CharacterBody2D" parent="."]
script = ExtResource("1_pl")

[node name="Hud" type="CanvasLayer" parent="."]
script = ExtResource("2_hud")

[node name="Button" type="Button" parent="Hud"]

[node name="Panel" type="Panel" parent="Hud"]
script = ExtResource("4_pn")

[connection signal="pressed" from="Hud/Button" to="Hud" method="OnStartPressed"]
[connection signal="body_entered" from="Player" to="Player" method="_on_body_entered"]
[connection signal="visibility_changed" from="Hud/Panel" to="Hud/Panel" method="_on_shown"]
"""


def test_godot_scenes_attach_scripts_and_call_handlers_by_name(tmp_path):
    _write(tmp_path, {
        "game/project.godot": "[application]\n",
        "game/scripts/player.gd": "extends CharacterBody2D\nfunc _on_body_entered(b):\n\tpass\n",
        "game/scripts/Hud.cs": "public partial class Hud : CanvasLayer { void OnStartPressed() { } }\n",
        "game/scenes/main.tscn": GODOT_SCENE,
    })
    idx = engines.engine_index(str(tmp_path))
    assert idx["scripts"] == {"game/scripts/player.gd": [("game/scenes/main.tscn", "Player")],
                              "game/scripts/Hud.cs": [("game/scenes/main.tscn", "Hud")],
                              "game/scripts/panel.gd": [("game/scenes/main.tscn", "Panel")]}
    assert idx["handlers"] == {"game/scripts/Hud.cs": {"OnStartPressed"},
                               "game/scripts/player.gd": {"_on_body_entered"},
                               "game/scripts/panel.gd": {"_on_shown"}}, "a node under another: its path"


def test_godot_resources_instanced_scenes_and_the_godot_3_format(tmp_path):
    _write(tmp_path, {
        "project.godot": "[application]\n",
        "items/item.gd": "extends Resource\nclass_name ItemData\n",
        "items/sword.tres": ('[gd_resource type="Resource" script_class="ItemData" load_steps=2 format=3]\n\n'
                             '[ext_resource type="Script" path="res://items/item.gd" id="1_it"]\n\n'
                             '[resource]\nscript = ExtResource("1_it")\nname = "Sword"\n'),
        "enemy/enemy.tscn": ('[gd_scene load_steps=3 format=2]\n\n'
                             '[ext_resource path="res://enemy/enemy.gd" type="Script" id=1]\n'
                             '[ext_resource path="res://enemy/eye.gd" type="Script" id=2]\n\n'
                             '[node name="Enemy Root" type="Area2D"]\ntags = [\n["boss"]\n]\n'
                             'script = ExtResource( 1 )\n\n'
                             '[node name="Eye" type="Sprite" parent="."]\nscript = ExtResource( 2 )\n'),
        "levels/level.tscn": ('[gd_scene format=3]\n\n'
                              '[ext_resource type="PackedScene" path="res://enemy/enemy.tscn" id="1_en"]\n\n'
                              '[node name="Level" type="Node2D"]\n\n'
                              '[node name="Boss" parent="." instance=ExtResource("1_en")]\n\n'
                              '[node name="Timer" type="Timer" parent="."]\n\n'
                              '[connection signal="timeout" from="Timer" to="Boss" method="_on_tick"]\n'
                              '[connection signal="timeout" from="Timer" to="Boss/Eye" method="_on_blink"]\n'),
        "levels/hard.tscn": ('[gd_scene format=3]\n\n'
                             '[ext_resource type="PackedScene" path="res://enemy/enemy.tscn" id="1_en"]\n\n'
                             '[node name="Hard" instance=ExtResource("1_en")]\n\n'
                             '[connection signal="area_entered" from="." to="Eye" method="_on_seen"]\n'),
    })
    idx = engines.engine_index(str(tmp_path))
    assert idx["scripts"]["items/item.gd"] == [("items/sword.tres", "sword")], "a resource's own script"
    assert idx["scripts"]["enemy/enemy.gd"] == [("enemy/enemy.tscn", "Enemy Root")], \
        "Godot 3, a name with a space, a value over several lines"
    assert idx["handlers"] == {"enemy/enemy.gd": {"_on_tick"}, "enemy/eye.gd": {"_on_blink", "_on_seen"}}, \
        "a signal to an instanced scene, to a node inside it, and to a node of the scene a scene inherits"


def test_a_godot_header_keeps_quotes_brackets_and_spaces_inside_its_values():
    kind, fields = engines._tscn_header(
        '[node name="Big \\"B\\"" parent="." groups=["a ]", "b"] instance=ExtResource( 1 )]')
    assert kind == "node"
    assert fields == {"name": 'Big "B"', "parent": ".", "groups": '["a ]", "b"]', "instance": "ExtResource( 1 )"}
    assert engines._tscn_header('[node name="open]') == ("", {}), "a quote that never closes"


def test_godot_3_instances_and_the_nearest_instance_of_a_node(tmp_path):
    def scene(*ext, nodes):
        head = "".join(f'[ext_resource path="res://{p}" type="{t}" id={i}]\n' for i, (p, t) in enumerate(ext, 1))
        return "[gd_scene load_steps=3 format=2]\n\n" + head + "\n" + nodes

    _write(tmp_path, {
        "project.godot": "[application]\n",
        "boss.tscn": scene(("boss.gd", "Script"), ("eye.gd", "Script"),
                           nodes='[node name="Boss" type="Node2D"]\nscript = ExtResource( 1 )\n\n'
                                 '[node name="Eye" type="Sprite" parent="."]\nscript = ExtResource( 2 )\n'),
        "level.tscn": scene(("boss.tscn", "PackedScene"),
                            nodes='[node name="Level" type="Node2D"]\n\n'
                                  '[node name="Big Boss" parent="." groups=[ "foes", "big" ] '
                                  'instance=ExtResource( 1 )]\n\n'
                                  '[connection signal="go" from="." to="Big Boss" method="_on_go"]\n'
                                  '[connection signal="go" from="." to="Big Boss/Eye" method="_on_peek"]\n'),
        "hard.tscn": scene(("boss.tscn", "PackedScene"),
                           nodes='[node name="Hard" instance=ExtResource( 1 )]\n\n'
                                 '[connection signal="go" from="." to="." method="_on_hard"]\n'),
        "new_eye.tscn": scene(("new_eye.gd", "Script"),
                              nodes='[node name="Eye" type="Sprite"]\nscript = ExtResource( 1 )\n'),
        "child.tscn": scene(("hard.tscn", "PackedScene"), ("new_eye.tscn", "PackedScene"),
                            nodes='[node name="Child" instance=ExtResource( 1 )]\n\n'
                                  '[node name="Eye" parent="." instance=ExtResource( 2 )]\n\n'
                                  '[connection signal="go" from="." to="Eye" method="_on_new_look"]\n'),
    })
    handlers = engines.engine_index(str(tmp_path))["handlers"]
    assert handlers["boss.gd"] == {"_on_go", "_on_hard"}, "Godot 3 writes ExtResource( 1 ) in a header"
    assert handlers["eye.gd"] == {"_on_peek"}
    assert handlers["new_eye.gd"] == {"_on_new_look"}, "a scene's own instance before the scene it inherits"


def test_engine_callbacks_are_named():
    assert {"Update", "OnTriggerEnter2D", "OnInspectorGUI", "_ready", "_physics_process", "_Ready"} <= \
        engines.ENGINE_CALLBACKS
    assert "Run" not in engines.ENGINE_CALLBACKS


# ----------------------------------------------------------------------
# assemblies
# ----------------------------------------------------------------------

def _asmdef(name, refs=(), auto=True):
    return json.dumps({"name": name, "references": list(refs), "autoReferenced": auto})


def test_an_asmdef_sees_what_it_references_and_nothing_else(tmp_path):
    from lynx.graph.unity_asm import UnityAssemblies
    _write(tmp_path, {
        "Assets/Core/Core.asmdef": _asmdef("Game.Core"),
        "Assets/Core/Core.asmdef.meta": _meta("c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0"),
        "Assets/Core/Log.cs": "",
        "Assets/Gameplay/Gameplay.asmdef": _asmdef("Game.Play", ["GUID:c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0c0"]),
        "Assets/Gameplay/Deep/Unit.cs": "",
        "Assets/Tools/Tools.asmdef": _asmdef("Game.Tools", ["Game.Play"], auto=False),
        "Assets/Tools/Probe.cs": "",
        "Assets/Extra/Extra.asmref": json.dumps({"reference": "Game.Core"}),
        "Assets/Extra/More.cs": "",
        "Assets/Scripts/Main.cs": "",
    })
    asm = UnityAssemblies(str(tmp_path))
    f = lambda rel: str(tmp_path / rel)  # noqa: E731
    assert asm.sees(f("Assets/Gameplay/Deep/Unit.cs"), f("Assets/Core/Log.cs")) is True, "by GUID"
    assert asm.sees(f("Assets/Core/Log.cs"), f("Assets/Gameplay/Deep/Unit.cs")) is False
    assert asm.sees(f("Assets/Tools/Probe.cs"), f("Assets/Core/Log.cs")) is False, "references do not carry on"
    assert asm.sees(f("Assets/Gameplay/Deep/Unit.cs"), f("Assets/Extra/More.cs")) is True, "an asmref joins Core"
    assert asm.sees(f("Assets/Core/Log.cs"), f("Assets/Scripts/Main.cs")) is False, "Assembly-CSharp is no one's"
    assert asm.sees(f("Assets/Scripts/Main.cs"), f("Assets/Core/Log.cs")) is True
    assert asm.sees(f("Assets/Scripts/Main.cs"), f("Assets/Tools/Probe.cs")) is False, "autoReferenced false"
    assert asm.sees(f("Assets/Scripts/Main.cs"), f("Assets/Scripts/Other.cs")) is None, "not the asmdefs' to say"


def test_a_call_in_an_asmdef_binds_only_into_the_assemblies_it_references(tmp_path):
    from lynx.graph import GraphLayer
    code = tmp_path / "code"
    _write(code, {
        "Assets/Core/Core.asmdef": _asmdef("Game.Core"),
        "Assets/Core/Pool.cs": "namespace Game { public static class Pool { public static void Rent() { } } }\n",
        "Assets/Legacy/Legacy.asmdef": _asmdef("Game.Legacy"),
        "Assets/Legacy/Pool.cs": "namespace Game { public static class Pool { public static void Rent() { } } }\n",
        "Assets/Play/Play.asmdef": _asmdef("Game.Play", ["Game.Core"]),
        "Assets/Play/Unit.cs": "namespace Game { public class Unit { public void Spawn() { Pool.Rent(); } } }\n",
    })
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".cs"])
    layer.rebuild(force=True)
    G = layer._graph
    targets = sorted(Path(G.nodes[v]["file"]).parent.name for u, v, d in G.edges(data=True)
                     if d.get("relation") == "calls" and G.nodes[u].get("label") == "Game.Unit.Spawn")
    assert targets == ["Core"], f"Play does not reference Legacy: {targets}"


# ----------------------------------------------------------------------
# what the rest of Lynx does with it
# ----------------------------------------------------------------------

UNITY = {
    "Assets/Scripts/Player.cs": ("using UnityEngine;\npublic class Player : MonoBehaviour {\n"
                                 "  void Update() { }\n  void OnTriggerEnter2D(Collider2D c) { }\n}\n"),
    "Assets/Scripts/Player.cs.meta": _meta(GUID_PLAYER),
    "Assets/Scripts/Unused.cs": "public class Unused { public void Nothing() { } }\n",
    "Assets/Scripts/Hud.cs": "public class Hud { public void OnStartPressed() { } public void Other() { } }\n",
    "Assets/Scenes/Main.unity": SCENE,
    "game/project.godot": "[application]\n",
    "game/scenes/main.tscn": GODOT_SCENE.replace("res://scripts/Hud.cs", "res://../Assets/Scripts/Hud.cs"),
}


def _layer(tmp_path, files):
    from lynx.graph import GraphLayer
    code = tmp_path / "code"
    _write(code, files)
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".cs"])
    layer.rebuild(force=True)
    return code, layer


def test_dead_code_spares_what_a_scene_attaches_and_what_the_engine_calls(tmp_path):
    from lynx.dead_code import dead_code_of
    code, layer = _layer(tmp_path, UNITY)
    out = dead_code_of(layer.graph, {"path": str(code), "supported_extensions": [".cs"]}, include_low=True)
    labels = {s["label"] for s in out["symbols"]}
    assert "Unused" in labels and "Hud.Other" in labels
    assert not labels & {"Player", "Player.Update", "Player.OnTriggerEnter2D", "Hud.OnStartPressed"}, labels


def _backend(tmp_path, code, layer):
    from lynx.sources.codebase import CodebaseBackend
    b = CodebaseBackend.__new__(CodebaseBackend)
    b.name, b.storage_dir = "game", tmp_path / "store"
    b.source_config = {"path": str(code)}
    b._before_read = lambda: None
    b.graph = layer
    return b


def test_find_usages_lists_the_scenes_that_attach_a_class(tmp_path):
    code, layer = _layer(tmp_path, UNITY)
    b = _backend(tmp_path, code, layer)
    uses = [u for u in b.find_usages("Player") if u.get("source") == "engine"]
    assert [(Path(u["file"]).name, u["symbol"], u["kind"], u["edge_relation"]) for u in uses] == [
        ("Main.unity", "Player", "GameObject", "attaches")]
    from lynx._format import _format_usage_results
    assert "Player [GameObject] attaches it" in _format_usage_results("Player", uses, root=str(code))


def test_the_hook_says_where_a_script_is_attached_without_waiting_for_the_scan(tmp_path):
    from lynx.file_context import read_lines
    code, layer = _layer(tmp_path, UNITY)
    b = _backend(tmp_path, code, layer)
    assert b.engine_index(wait=False) == {"scripts": {}, "handlers": {}, "assets_read": 0}, "nothing waits"
    b.__dict__["_engine"]["job"].join(30)
    assert b.engine_index(wait=False)["scripts"]["Assets/Scripts/Player.cs"] == [("Assets/Scenes/Main.unity", "Player")]
    lines = read_lines({"engine_uses": [("Assets/Scenes/Main.unity", "Player"), ("Assets/Prefabs/Hero.prefab", "Hero")]})
    assert lines == ["Attached in 2 scenes, prefabs or assets: Assets/Scenes/Main.unity (Player), "
                     "Assets/Prefabs/Hero.prefab (Hero). They save its serialized fields: one renamed or removed "
                     "loses the values they hold."]
