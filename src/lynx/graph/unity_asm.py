"""Unity's assemblies, as its `.asmdef` files declare them, for the C# lookup.

In a Unity project the compiler does not see every script: each folder with
an `.asmdef` file (and the folders an `.asmref` adds to it) is an assembly
of its own, and its code can name only what is in it and in the assemblies
its `references` list names, directly; references do not carry on. The
scripts outside every asmdef form `Assembly-CSharp`, which sees the
assemblies that let themselves be referenced automatically
(`autoReferenced`, true unless set false) and which no asmdef can reference.

The graph used to bind a name in an asmdef to any type of that name in the
project, as it did across MSBuild projects before their references were
read (graph/builder.py, `msbuild_project_refs`).
"""
from __future__ import annotations

import json
import os
import re
from typing import Optional

_GUID = re.compile(r"^guid:\s*([0-9a-fA-F]{32})", re.M)


def _json(path: str) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            data = json.loads(fh.read())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _guid(path: str) -> str:
    try:
        with open(path + ".meta", encoding="utf-8", errors="replace") as fh:
            m = _GUID.search(fh.read(4096))
    except OSError:
        return ""
    return m.group(1).lower() if m else ""


class UnityAssemblies:
    """The assemblies of the Unity projects under a root: which folder
    belongs to which, and which can see which."""

    def __init__(self, root: str):
        self.root = os.path.normpath(os.path.abspath(str(root)))
        self.folder_of: dict = {}   # normcase folder with an asmdef/asmref -> assembly key
        self.refs: dict = {}        # assembly key -> set of assembly keys it references
        self.auto: dict = {}        # assembly key -> autoReferenced
        self._dir_cache: dict = {}
        self._file_cache: dict = {}  # path as the graph has it -> assembly key
        by_name, by_guid, pending, asmrefs = {}, {}, {}, []
        for dirpath, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in (
                "Library", "Temp", "Logs", "obj", "bin", "node_modules")]
            for name in files:
                low = name.lower()
                full = os.path.join(dirpath, name)
                if low.endswith(".asmdef"):
                    data = _json(full)
                    if data is None:
                        continue
                    key = os.path.normcase(dirpath)
                    self.folder_of[key] = key
                    asm = str(data.get("name") or os.path.splitext(name)[0])
                    by_name[asm] = key
                    g = _guid(full)
                    if g:
                        by_guid[g] = key
                    self.auto[key] = data.get("autoReferenced", True) is not False
                    pending[key] = [str(r) for r in (data.get("references") or []) if isinstance(r, str)]
                elif low.endswith(".asmref"):
                    data = _json(full)
                    if data is not None and isinstance(data.get("reference"), str):
                        asmrefs.append((os.path.normcase(dirpath), data["reference"]))

        def resolve(ref: str) -> Optional[str]:
            if ref.upper().startswith("GUID:"):
                return by_guid.get(ref[5:].strip().lower())
            return by_name.get(ref)

        for key, refs in pending.items():
            self.refs[key] = {k for k in (resolve(r) for r in refs) if k}
        for folder, ref in asmrefs:
            target = resolve(ref)
            if target:
                self.folder_of[folder] = target

    def __bool__(self) -> bool:
        return bool(self.refs)

    def assembly_of(self, path: str) -> str:
        """The assembly key of a file, "" for Assembly-CSharp (no asmdef)."""
        hit = self._file_cache.get(path)
        if hit is not None:
            return hit
        d = os.path.normcase(os.path.dirname(os.path.normpath(os.path.abspath(path))))
        walked = []
        found = ""
        while True:
            if d in self._dir_cache:
                found = self._dir_cache[d]
                break
            walked.append(d)
            if d in self.folder_of:
                found = self.folder_of[d]
                break
            parent = os.path.dirname(d)
            if parent == d or not d.startswith(os.path.normcase(self.root)):
                break
            d = parent
        for w in walked:
            self._dir_cache[w] = found
        self._file_cache[path] = found
        return found

    def sees(self, from_file: str, to_file: str) -> Optional[bool]:
        """Whether code in `from_file` can name what `to_file` declares, by
        the assemblies; None when neither file is in an asmdef assembly (the
        rule is not Unity's to say)."""
        a, b = self.assembly_of(from_file), self.assembly_of(to_file)
        if not a and not b:
            return None
        if a == b:
            return True
        if not a:
            return self.auto.get(b, True)  # Assembly-CSharp sees what references itself automatically
        if not b:
            return False                    # no asmdef can reference Assembly-CSharp
        return b in self.refs.get(a, set())
