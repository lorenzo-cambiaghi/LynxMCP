"""Code nothing reaches: the functions, methods and types of a source that
no call, type use or base names, and the files made only of them.

Two tests, both needed:

- the graph: no `calls`, `uses_type` or `inherits` edge comes to the symbol
  from anywhere else;
- the text: the symbol's name appears once in every file of the source,
  code, docs and configuration alike: in its own declaration and nowhere
  else.

The second is what keeps the list honest. A name a framework calls by
convention (`Update`, `setUp`, `OnEnable`) is written in many files; an
override shares its base's name; a handler wired in XAML or a type loaded
by its name from JSON or a string is written there too. None of those is
reported, whatever the graph missed.

Each finding has a tier:

- high: private by convention (a leading underscore, or `private` on its
  declaration line);
- medium: public, so code outside the source could still use it (a
  library's API);
- low: something may call it by a route the code does not show, so it is
  listed only when asked: a decorator or an attribute on the line above
  (`@app.route`, `[MenuItem]`); `override` or `partial` on its declaration
  (an outside base, a source generator); a method of a type with a base the
  graph could not resolve (a framework's class, which may call it); or a
  name that is a sibling's with a short capitalised prefix (`IsModeBrush`
  beside `ModeBrush`, `WhyNotBakeRules` beside `BakeRules`), the pairs a
  command system finds by name.

A file is reported when every symbol it declares is, and no other file
imports it. Tests, docs and data are not reported. No model, no execution.
"""
from __future__ import annotations

import os
import re
from collections import Counter

from .file_kinds import SECONDARY_SUFFIXES, is_test_path

# Files read for the text test besides the source's own code: where a name
# can be written without the graph seeing a reference.
TEXT_EXTENSIONS = (".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".xml", ".toml", ".cfg", ".ini",
                   ".csproj", ".props", ".targets", ".sln", ".html", ".htm", ".xaml", ".axaml", ".uxml",
                   ".uss", ".config", ".gradle", ".properties", ".plist", ".asmdef")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Names a runtime or a test runner calls without the code naming them.
# The C# ones are contracts the compiler binds by name: foreach, using,
# await, deconstruction, interpolated string handlers, records.
_RUNTIME = frozenset({"main", "Main", "__init__", "__main__", "__new__", "setUp", "tearDown",
                      "setUpClass", "tearDownClass", "setup", "teardown", "<anonymous>",
                      "GetEnumerator", "MoveNext", "Reset", "Dispose", "DisposeAsync", "Deconstruct",
                      "GetAwaiter", "GetResult", "OnCompleted", "UnsafeOnCompleted", "AppendLiteral",
                      "AppendFormatted", "PrintMembers", "ToString", "Equals", "GetHashCode", "CompareTo",
                      "Finalize", "GetPinnableReference", "Slice"})
_DEP = ("calls", "uses_type", "inherits")
_NAMESPACES = frozenset({"namespace_declaration", "file_scoped_namespace_declaration", "namespace_definition"})
_IMPORT = ("imports", "imports_from")
MAX_BYTES = 2_000_000


def word_counts(files) -> Counter:
    """How many times each identifier-like word is written across `files`."""
    counts: Counter = Counter()
    for f in files:
        try:
            if os.path.getsize(f) > MAX_BYTES:
                continue
            with open(f, encoding="utf-8", errors="replace") as fh:
                counts.update(_WORD.findall(fh.read()))
        except OSError:
            continue
    return counts


def _rel(path: str, root: str):
    try:
        rel = os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        return None
    return None if rel.startswith("..") else rel


def _members_reached(G, nid) -> bool:
    """Whether code outside a type reaches one of its members."""
    members = {v for _, v, e in G.out_edges(nid, data=True) if e.get("relation") == "contains"}
    for m in members:
        for u, _, e in G.in_edges(m, data=True):
            if e.get("relation") in _DEP and u not in members and u != nid:
                return True
    return False


_ACCESSOR = ("Get", "Set", "Is", "Can", "Has", "On")


def _companion(name: str, siblings, counts) -> bool:
    """`IsModeBrush` beside `ModeBrush`, `WhyNotBakeRules` beside
    `BakeRules`: a short capitalised prefix on another name of the file, the
    kind of pair a command system finds by name. Or an accessor whose name
    without its prefix is written somewhere: `GetShowsTooltip` of an
    attached property that XAML sets as `ShowsTooltip`."""
    for p in _ACCESSOR:
        if name.startswith(p) and len(name) > len(p) + 2 and name[len(p)].isupper() and counts.get(name[len(p):], 0):
            return True
    for s in siblings:
        if len(s) >= 3 and s != name and name.endswith(s):
            prefix = name[:-len(s)]
            if 1 < len(prefix) <= 8 and prefix[0].isupper():
                return True
    return name.startswith("On") and name.endswith(("Changed", "Changing"))


def _outside_base(G, f, label, owners) -> bool:
    """A method of a type that names more bases than the graph resolved: one
    of them is outside the codebase and may call it. The bases are the ones
    the parser read (`bases` on the type), not a guess from its line."""
    if "." not in label:
        return False
    owner = owners.get((f, label.rsplit(".", 1)[0]))
    if owner is None:
        return False
    listed = G.nodes[owner].get("bases") or 0
    resolved = sum(1 for _, _, e in G.out_edges(owner, data=True) if e.get("relation") == "inherits")
    return listed > resolved


def dead_code_of(G, source_config: dict, *, target: str = "", include_low: bool = False,
                 limit: int = 100, hold=None) -> dict:
    """`find` over a codebase source: its code files and its text files,
    with the source's own ignore rules, are what the names are counted in.
    With `hold` (a context giving the graph held still), the graph is held
    only for `find`: reading every file comes first, with nothing held."""
    from .fs_scan import list_candidate_files
    files = list_candidate_files(source_config["path"],
                                 list(source_config.get("supported_extensions") or ()) + list(TEXT_EXTENSIONS),
                                 source_config.get("ignored_path_fragments") or (),
                                 source_config.get("ignored_globs") or ())
    from .engines import engine_index
    engine = engine_index(source_config["path"], source_config.get("ignored_path_fragments") or ())
    counts = word_counts(files)
    import contextlib
    with (hold() if hold is not None else contextlib.nullcontext(G)) as held:
        out = find(held, source_config["path"], counts, target=target, include_low=include_low, limit=limit,
                   engine=engine)
    out["files_read"] = len(files) + engine["assets_read"]
    return out


def find(G, root: str, counts: Counter, *, target: str = "", include_low: bool = False,
         limit: int = 100, engine: dict | None = None) -> dict:
    """The symbols and files of `target` (a folder of the source, '' for all)
    that nothing reaches, by the two tests above. `engine` (lynx/engines.py)
    adds what a game engine reaches: a script a scene or prefab attaches,
    the methods a scene's signals call, and the callbacks the engine calls
    by name (`Update`, `_ready`)."""
    from .engines import ENGINE_CALLBACKS
    attached = (engine or {}).get("scripts") or {}
    handlers = (engine or {}).get("handlers") or {}
    root = os.path.normpath(os.path.abspath(str(root)))
    t = (target or "").replace("\\", "/").strip("/")
    lines_cache: dict = {}

    def line_of(path, n):
        if path not in lines_cache:
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    lines_cache[path] = fh.read().splitlines()
            except OSError:
                lines_cache[path] = []
        rows = lines_cache[path]
        return rows[n - 1] if 0 < n <= len(rows) else ""

    def attributed(path, n):
        """A decorator or an attribute on the declaration at line n: on its
        own first line (C# and Java put attributes inside the node), or in
        the lines above it, comments skipped, back to the end of the
        statement before (an attribute may take several lines)."""
        if line_of(path, n).lstrip().startswith(("[", "@")):
            return True
        k, seen = n - 1, 0
        while k > 0 and seen < 12:
            s = line_of(path, k).strip()
            if not s:
                return False
            if s.startswith(("@", "[")):
                return True
            if not s.startswith(("//", "#", "/*", "*")) and s.endswith((";", "}", "{")):
                return False
            k -= 1
            seen += 1
        return False

    found: dict = {}
    by_file: dict = {}
    file_ids: dict = {}
    names_in: dict = {}   # rel -> the simple names declared in the file
    owners: dict = {}     # (file, type label) -> type node
    for nid, d in G.nodes(data=True):
        if d.get("kind") in ("function", "class") and d.get("file"):
            r = _rel(d["file"], root)
            if r is not None:
                names_in.setdefault(r, set()).add((d.get("label") or "").rsplit(".", 1)[-1])
                if d.get("kind") == "class":
                    owners[(d["file"], d.get("label"))] = nid
    for nid, d in G.nodes(data=True):
        kind = d.get("kind")
        f = d.get("file")
        if kind == "file" and f:
            r = _rel(f, root)
            if r is not None:
                file_ids[r] = nid
            continue
        if kind not in ("function", "class") or not f or d.get("subkind") in _NAMESPACES:
            continue
        rel = _rel(f, root)
        if rel is None or is_test_path(rel) or rel.lower().endswith(SECONDARY_SUFFIXES):
            continue
        if t and t != "." and not (rel == t or rel.startswith(t + "/")):
            continue
        label = d.get("label") or ""
        name = label.rsplit(".", 1)[-1]
        by_file.setdefault(rel, []).append(nid)
        if name in _RUNTIME or (name.startswith("__") and name.endswith("__")):
            continue
        if kind == "function" and (name in ENGINE_CALLBACKS or name in handlers.get(rel, ())):
            continue  # the engine calls it by name, or a scene's signal does
        if kind == "class" and rel in attached and name == os.path.splitext(os.path.basename(rel))[0]:
            continue  # a scene or prefab attaches its script
        if "." in label and label.rsplit(".", 2)[-2] == name:
            continue  # a constructor: called by `new` on its type
        if any(e.get("relation") in _DEP and u != nid for u, _, e in G.in_edges(nid, data=True)):
            continue
        if kind == "class" and _members_reached(G, nid):
            continue  # a static class of extension methods: its name is never written, its members are called
        if counts.get(name, 0) != 1:
            continue
        start = d.get("start_line") or 0
        decl = line_of(f, start)
        if (attributed(f, start)
                or re.search(r"\b(override|partial)\b", decl)
                # a private member is no base's to call or override
                or (kind == "function" and not re.search(r"\bprivate\b", decl)
                    and _outside_base(G, f, label, owners))
                or _companion(name, names_in.get(rel, ()), counts)):
            tier = "low"
        elif name.startswith("_") or re.search(r"\bprivate\b", decl):
            tier = "high"
        else:
            tier = "medium"
        found[nid] = {"label": label, "kind": kind, "file": rel, "line": start, "tier": tier,
                      "evidence": f"no call, type use or base reaches it; `{name}` is written only in its own declaration"}
    # A member of a type that is itself reported says nothing more.
    reported_types = {v["label"] for v in found.values() if v["kind"] == "class"}
    symbols = [v for v in found.values()
               if not ("." in v["label"] and v["label"].rsplit(".", 1)[0] in reported_types and v["kind"] == "function")]
    files = []
    for rel, nids in by_file.items():
        if not all(n in found for n in nids):
            continue
        fid = file_ids.get(rel)
        if fid is not None and any(e.get("relation") in _IMPORT for _, _, e in G.in_edges(fid, data=True)):
            continue
        tiers = {found[n]["tier"] for n in nids}
        files.append({"path": rel, "symbols": len(nids),
                      "tier": "low" if "low" in tiers else "medium" if "medium" in tiers else "high"})
    keep = ("high", "medium", "low") if include_low else ("high", "medium")
    order = {"high": 0, "medium": 1, "low": 2}
    symbols = sorted((s for s in symbols if s["tier"] in keep), key=lambda s: (order[s["tier"]], s["file"], s["line"]))
    files = sorted((f for f in files if f["tier"] in keep), key=lambda f: (order[f["tier"]], f["path"]))
    tally = Counter(s["tier"] for s in symbols)
    return {"target": t or ".", "symbols": symbols[:limit], "files": files[:limit],
            "counts": {k: tally.get(k, 0) for k in keep}, "total": len(symbols)}
