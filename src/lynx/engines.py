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
  nodes or resources they are attached to, the scenes it instances, and its
  `[connection]` lines, each naming the method a signal calls on the node it
  is connected to, which may sit inside an instanced scene.

And the names an engine calls by itself: Unity's messages (`Awake`,
`Update`, `OnTriggerEnter`...) and Godot's callbacks (`_ready`, `_process`).
"""
from __future__ import annotations

import os
import re
from typing import Iterable, NamedTuple, Optional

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
        # In name order: Windows lists a folder that way, Linux in no order,
        # and the scenes of a script come out in the order they are read.
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("Library", "Temp", "Logs", "obj", "bin",
                                                                                 "node_modules", ".godot", ".import")
                         and not any(f"/{frag}/" in f"/{rel_dir}/{d}/" for frag in ignored))
        for name in sorted(files):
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


_TSCN_SECTIONS = frozenset({"gd_scene", "gd_resource", "ext_resource", "sub_resource", "resource", "node",
                            "connection", "editable"})


_HEADER_KEY = re.compile(r"\s*(\w+)\s*=\s*")


def _quoted(text: str, i: int) -> tuple:
    """The string whose opening quote is at `i`, unescaped, and the index past
    its closing quote; ValueError when it never closes."""
    out, i = [], i + 1
    while i < len(text):
        c = text[i]
        if c == '"':
            return "".join(out), i + 1
        if c == "\\" and i + 1 < len(text):
            i += 1
            c = text[i]
        out.append(c)
        i += 1
    raise ValueError("unclosed quote")


def _bare(text: str, i: int) -> tuple:
    """A value without quotes around it, up to the first space outside its
    brackets and strings: `1`, `ExtResource( 1 )`, `["a", "b"]`."""
    start, depth = i, 0
    while i < len(text):
        c = text[i]
        if c == '"':
            i = _quoted(text, i)[1]
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c.isspace() and depth <= 0:
            break
        i += 1
    return text[start:i], i


def _tscn_header(line: str) -> tuple:
    """`[node name="Hud" parent="."]` -> ("node", {"name": "Hud", "parent": "."}).
    A quoted value may hold spaces; an unquoted one runs to the first space
    outside its brackets, so Godot 3's `instance=ExtResource( 1 )` is one value."""
    kind, _, rest = line.strip()[1:-1].strip().partition(" ")
    fields, i = {}, 0
    try:
        while i < len(rest):
            key = _HEADER_KEY.match(rest, i)
            if key is None:
                break
            i = key.end()
            value, i = (_quoted if rest[i:i + 1] == '"' else _bare)(rest, i)
            fields[key.group(1)] = value
    except ValueError:  # an unclosed quote: the header is not read
        return "", {}
    return kind, fields


def _resource_ref(value: str) -> Optional[str]:
    """`ExtResource("1_pl")` (Godot 4) or `ExtResource( 1 )` (Godot 3) -> its id."""
    value = value.strip()
    if not (value.startswith("ExtResource(") and value.endswith(")")):
        return None
    return value[len("ExtResource("):-1].strip().strip("\"'") or None


def _godot_project(scene_path: str) -> str:
    """The folder of the project.godot above a scene, where `res://` points;
    the scene's own folder when there is none."""
    folder = os.path.dirname(scene_path)
    while True:
        if os.path.exists(os.path.join(folder, "project.godot")):
            return folder
        up = os.path.dirname(folder)
        if up == folder:
            return os.path.dirname(scene_path)
        folder = up


class GodotFile(NamedTuple):
    """What one `.tscn` or `.tres` says, its paths relative to the source."""
    uses: list       # [(script rel, the node, resource or file that carries it)]
    attached: dict   # node path from the scene root -> script rel
    instances: dict  # node path -> rel of the scene instanced there
    links: list      # [(node path a signal is connected to, method name)]


def read_godot(text: str, file_path: str, root: str) -> GodotFile:
    """A Godot scene or resource, read line by line: a `[...]` header opens a
    section, and a `script = ExtResource(...)` line in it attaches a script,
    to a node, to the file's own resource (`.tres`) or to an embedded one."""
    project = _godot_project(file_path)
    stem = os.path.splitext(os.path.basename(file_path))[0]
    scripts: dict = {}      # ext_resource id -> script rel
    scenes: dict = {}       # ext_resource id -> scene rel
    out = GodotFile([], {}, {}, [])
    owner = None            # (node path or None, name) of the section whose lines follow
    for raw in text.splitlines():
        line = raw.strip()
        kind, fields = _tscn_header(line) if line.startswith("[") and line.endswith("]") else ("", {})
        if kind in _TSCN_SECTIONS:  # not a line of a value written over several lines
            owner = None
            if kind == "ext_resource":
                res = fields.get("path", "")
                rel = _rel(os.path.join(project, res[len("res://"):]), root) if res.startswith("res://") else None
                ext = os.path.splitext(res)[1].lower()
                if rel and ext in (".gd", ".cs"):
                    scripts[fields.get("id", "")] = rel
                elif rel and ext in (".tscn", ".scn"):
                    scenes[fields.get("id", "")] = rel
            elif kind == "node":
                # A NodePath from the root: the root is ".", its children
                # their name, the others their parent's path and their name.
                name = fields.get("name", "")
                path = "." if "parent" not in fields else "/".join(
                    p for p in (fields["parent"], name) if p != ".")
                owner = (path, name)
                inner = scenes.get(_resource_ref(fields.get("instance", "")) or "")
                if inner:
                    out.instances[path] = inner
            elif kind == "resource":
                owner = (None, stem)
            elif kind == "sub_resource":
                owner = (None, f"{stem}::{fields.get('id', '')}")
            elif kind == "connection":
                out.links.append((fields.get("to", ""), fields.get("method", "")))
        elif owner is not None and line.partition("=")[0].strip() == "script":
            script = scripts.get(_resource_ref(line.partition("=")[2]) or "")
            if script:
                if owner[0] is not None:
                    out.attached[owner[0]] = script
                out.uses.append((script, owner[1]))
    return out


def _godot_script_at(files: dict, scene: str, path: str, depth: int = 0) -> Optional[str]:
    """The script of the node at `path` in `scene`, looking into the scenes
    instanced there: in main.tscn, `Enemy/Sprite` is `Sprite` of the
    enemy.tscn instanced as `Enemy`, and `Enemy` is that scene's root.
    The nearest instance wins: the node itself, then the nodes above it,
    and the scene this one inherits (instanced at ".") comes last."""
    f = files.get(scene)
    if f is None or depth > 16:  # a scene instancing itself, through others
        return None
    if path in f.attached:
        return f.attached[path]
    at, rest = path, "."
    while at != ".":
        inner = f.instances.get(at)
        got = _godot_script_at(files, inner, rest, depth + 1) if inner else None
        if got:
            return got
        at, _, step = at.rpartition("/")
        at, rest = at or ".", step if rest == "." else f"{step}/{rest}"
    inner = f.instances.get(".")
    return _godot_script_at(files, inner, path, depth + 1) if inner else None


def engine_index(root: str, ignored: Iterable[str] = ()) -> dict:
    """{"scripts": {script rel: [(scene or asset rel, object name)]},
    "handlers": {script rel: {method names a scene's signal calls}},
    "assets_read": n} for the Unity and Godot files under `root`."""
    root = os.path.normpath(os.path.abspath(root))
    out: dict = {"scripts": {}, "handlers": {}, "assets_read": 0}
    unity = _walk(root, UNITY_ASSETS, ignored)
    godot = _walk(root, GODOT_SCENES, ignored)
    scripts = unity_scripts(root, ignored) if unity else {}
    godot_files: dict = {}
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
            godot_files[rel] = read_godot(text, path, root)
            found = godot_files[rel].uses
        for script, name in found:
            entry = (rel, name)
            lst = out["scripts"].setdefault(script, [])
            if entry not in lst:
                lst.append(entry)
    # A signal calls its method on the script of the node it is connected to,
    # which may come from another scene instanced there: all are read first.
    for rel, f in godot_files.items():
        for target, method in f.links:
            script = _godot_script_at(godot_files, rel, target) if method else None
            if script:
                out["handlers"].setdefault(script, set()).add(method)
    return out
