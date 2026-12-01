"""What a game engine's own files say about the code.

A Unity scene or prefab attaches a script by the GUID of its `.meta` file,
never by its name, and a Godot scene attaches a script by its `res://` path
and connects a node's signal to a method by name in a string. The graph,
which reads code, sees none of it: a component that only a scene uses has
no reference in the code, and a signal handler is called by nobody. So dead
code reported them, `find_usages` said nothing of the scenes, and an agent
editing a component did not know which scenes carry it.

This module reads those files, with no engine running and no model:

- Unity: every `*.cs.meta` gives a script's GUID; every scene, prefab,
  ScriptableObject asset and animator controller lists its MonoBehaviours
  with the GUID of their script (`m_Script: {fileID: 11500000, guid: ...}`)
  and the GameObject they sit on, whose `m_Name` names it.
- Godot: every `.tscn` / `.tres` lists its scripts as `ext_resource`, the
  nodes they are attached to, and its `[connection]` lines, each naming the
  method a signal calls on the node it is connected to.

And the names an engine calls by itself: Unity's messages (`Awake`,
`Update`, `OnTriggerEnter`...) and Godot's callbacks (`_ready`, `_process`).
"""
from __future__ import annotations

import os
import re
from typing import Iterable, Optional

UNITY_MESSAGES = frozenset({
    "Awake", "Start", "Update", "FixedUpdate", "LateUpdate", "OnEnable", "OnDisable", "OnDestroy",
    "OnValidate", "Reset", "OnGUI", "OnApplicationQuit", "OnApplicationPause", "OnApplicationFocus",
    "OnBecameVisible", "OnBecameInvisible", "OnCollisionEnter", "OnCollisionStay", "OnCollisionExit",
    "OnCollisionEnter2D", "OnCollisionStay2D", "OnCollisionExit2D", "OnTriggerEnter", "OnTriggerStay",
    "OnTriggerExit", "OnTriggerEnter2D", "OnTriggerStay2D", "OnTriggerExit2D", "OnControllerColliderHit",
    "OnMouseDown", "OnMouseUp", "OnMouseUpAsButton", "OnMouseEnter", "OnMouseExit", "OnMouseOver",
    "OnMouseDrag", "OnDrawGizmos", "OnDrawGizmosSelected", "OnRenderObject", "OnPreRender", "OnPostRender",
    "OnPreCull", "OnRenderImage", "OnWillRenderObject", "OnAnimatorMove", "OnAnimatorIK",
    "OnParticleCollision", "OnParticleTrigger", "OnParticleSystemStopped", "OnParticleUpdateJobScheduled",
    "OnTransformChildrenChanged", "OnTransformParentChanged", "OnRectTransformDimensionsChange",
    "OnBeforeTransformParentChanged", "OnCanvasGroupChanged", "OnCanvasHierarchyChanged",
    "OnDidApplyAnimationProperties", "OnJointBreak", "OnJointBreak2D", "OnAudioFilterRead",
    "OnConnectedToServer", "OnDisconnectedFromServer", "OnServerInitialized",
    # Editor classes
    "OnInspectorGUI", "OnSceneGUI", "OnPreviewGUI", "OnHeaderGUI", "OnWizardCreate", "OnWizardUpdate",
    "OnWizardOtherButton", "OnFocus", "OnLostFocus", "OnHierarchyChange", "OnProjectChange",
    "OnSelectionChange", "OnInspectorUpdate", "CreateGUI", "OnPostprocessAllAssets", "OnPreprocessBuild",
    "OnPostprocessBuild",
    # ISerializationCallbackReceiver and friends, called by the engine
    "OnBeforeSerialize", "OnAfterDeserialize",
})
GODOT_CALLBACKS = frozenset({
    "_ready", "_process", "_physics_process", "_input", "_unhandled_input", "_unhandled_key_input",
    "_shortcut_input", "_enter_tree", "_exit_tree", "_notification", "_draw", "_init", "_gui_input",
    "_get_configuration_warnings", "_integrate_forces", "_to_string", "_get", "_set", "_get_property_list",
    "_validate_property", "_property_can_revert", "_property_get_revert", "_can_drop_data", "_drop_data",
    "_get_drag_data", "_make_custom_tooltip", "_has_point", "_run",
    # Godot C#
    "_Ready", "_Process", "_PhysicsProcess", "_Input", "_UnhandledInput", "_EnterTree", "_ExitTree",
    "_Notification", "_Draw", "_GuiInput", "_IntegrateForces",
})
ENGINE_CALLBACKS = UNITY_MESSAGES | GODOT_CALLBACKS

UNITY_ASSETS = (".unity", ".prefab", ".asset", ".controller")
GODOT_SCENES = (".tscn", ".tres")
MAX_BYTES = 30_000_000

_GUID = re.compile(r"^guid:\s*([0-9a-fA-F]{32})", re.M)
_DOC = re.compile(r"^--- !u!(\d+) &(-?\d+)", re.M)
_SCRIPT = re.compile(r"m_Script:\s*\{fileID:\s*11500000,\s*guid:\s*([0-9a-fA-F]{32})")
_GAMEOBJECT = re.compile(r"m_GameObject:\s*\{fileID:\s*(-?\d+)\}")
_NAME = re.compile(r"^[ \t]*m_Name:[ \t]*(.*)$", re.M)
_EXT = re.compile(r'^\[ext_resource\b([^\]]*)\]', re.M)
_ATTR = re.compile(r'(\w+)\s*=\s*(?:"([^"]*)"|([^\s\]]+))')
_SECTION = re.compile(r'^\[(node|connection|sub_resource|resource|gd_scene|gd_resource)\b([^\]]*)\]', re.M)
_SCRIPT_PROP = re.compile(r'^script\s*=\s*ExtResource\(\s*"?([^")\s]+)"?\s*\)', re.M)


def _rel(path: str, root: str) -> Optional[str]:
    try:
        rel = os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        return None
    return None if rel.startswith("..") else rel


def _walk(root: str, suffixes: tuple, ignored: Iterable[str] = ()) -> list:
    out = []
    ignored = tuple(f.strip("/") for f in ignored if f.strip("/"))
    for dirpath, dirs, files in os.walk(root):
        rel_dir = _rel(dirpath, root) or ""
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("Library", "Temp", "Logs", "obj", "bin",
                                                                           "node_modules", ".godot", ".import")
                   and not any(f"/{frag}/" in f"/{rel_dir}/{d}/" for frag in ignored)]
        for name in files:
            if name.lower().endswith(suffixes):
                out.append(os.path.join(dirpath, name))
    return out


def unity_scripts(root: str, ignored: Iterable[str] = ()) -> dict:
    """GUID (lower case) -> source-relative path of each C# script with a
    `.meta` file."""
    out = {}
    for meta in _walk(root, (".cs.meta",), ignored):
        try:
            with open(meta, encoding="utf-8", errors="replace") as fh:
                m = _GUID.search(fh.read(4096))
        except OSError:
            continue
        rel = _rel(meta[:-len(".meta")], root)
        if m and rel:
            out[m.group(1).lower()] = rel
    return out


def unity_uses(text: str, scripts: dict) -> list:
    """[(script rel, GameObject or asset name)] for each MonoBehaviour of a
    Unity YAML file whose script is in `scripts`."""
    docs = list(_DOC.finditer(text))
    names: dict = {}
    behaviours = []
    for i, m in enumerate(docs):
        body = text[m.end():docs[i + 1].start() if i + 1 < len(docs) else len(text)]
        cls, fid = m.group(1), m.group(2)
        if cls == "1":
            n = _NAME.search(body)
            if n:
                names[fid] = n.group(1).strip()
        elif cls == "114":
            s = _SCRIPT.search(body)
            if not s:
                continue
            go = _GAMEOBJECT.search(body)
            own = _NAME.search(body)
            behaviours.append((s.group(1).lower(), go.group(1) if go else "0", own.group(1).strip() if own else ""))
    out = []
    for guid, go, own in behaviours:
        rel = scripts.get(guid)
        if rel:
            out.append((rel, names.get(go) or own))
    return out


def _attrs(text: str) -> dict:
    return {m.group(1): (m.group(2) if m.group(2) is not None else m.group(3)) for m in _ATTR.finditer(text)}


def godot_uses(text: str, scene_path: str, root: str) -> tuple:
    """([(script rel, node name)], {script rel: {handler method names}}) of a
    Godot scene or resource."""
    project = os.path.dirname(scene_path)
    while project and not os.path.exists(os.path.join(project, "project.godot")):
        parent = os.path.dirname(project)
        if parent == project:
            project = os.path.dirname(scene_path)
            break
        project = parent
    ext = {}
    for m in _EXT.finditer(text):
        a = _attrs(m.group(1))
        path = a.get("path") or ""
        if path.startswith("res://") and path.lower().endswith((".gd", ".cs")):
            rel = _rel(os.path.join(project, path[len("res://"):]), root)
            if rel:
                ext[a.get("id", "")] = rel
    sections = list(_SECTION.finditer(text))
    node_script: dict = {}   # node path -> script rel
    uses, handlers = [], {}
    for i, m in enumerate(sections):
        body = text[m.end():sections[i + 1].start() if i + 1 < len(sections) else len(text)]
        a = _attrs(m.group(2))
        if m.group(1) == "node":
            name, parent = a.get("name", ""), a.get("parent")
            path = "." if parent is None else (name if parent == "." else f"{parent}/{name}")
            s = _SCRIPT_PROP.search(body)
            if s and s.group(1) in ext:
                node_script[path] = ext[s.group(1)]
                uses.append((ext[s.group(1)], name))
        elif m.group(1) == "connection":
            target = node_script.get(a.get("to", ""))
            if target and a.get("method"):
                handlers.setdefault(target, set()).add(a["method"])
    return uses, handlers


def engine_index(root: str, ignored: Iterable[str] = ()) -> dict:
    """{"scripts": {script rel: [(scene or asset rel, object name)]},
    "handlers": {script rel: {method names a scene's signal calls}},
    "assets_read": n} for the Unity and Godot files under `root`."""
    root = os.path.normpath(os.path.abspath(root))
    out: dict = {"scripts": {}, "handlers": {}, "assets_read": 0}
    unity = _walk(root, UNITY_ASSETS, ignored)
    godot = _walk(root, GODOT_SCENES, ignored)
    scripts = unity_scripts(root, ignored) if unity else {}
    for path in unity + godot:
        try:
            if os.path.getsize(path) > MAX_BYTES:
                continue
            with open(path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue
        rel = _rel(path, root)
        if rel is None:
            continue
        out["assets_read"] += 1
        if path.lower().endswith(UNITY_ASSETS):
            if "11500000" not in text:
                continue
            found = unity_uses(text, scripts)
        else:
            found, handlers = godot_uses(text, path, root)
            for script, methods in handlers.items():
                out["handlers"].setdefault(script, set()).update(methods)
        for script, name in found:
            entry = (rel, name)
            lst = out["scripts"].setdefault(script, [])
            if entry not in lst:
                lst.append(entry)
    return out
