"""Single-file graph extraction over a tree-sitter AST.

For one file, produce:
  - nodes: classes and functions/methods defined in the file
  - edges: containment (class → method), imports (file → module/symbol),
           and *intra-file* calls (caller_id → callee_id)
  - raw_calls: unresolved callees (the callee name was not found in the
           current file's symbol table). The builder resolves these later
           against the global symbol index built across all files.

Design notes
------------
- We REUSE the parser cache from `lynx.chunking` via `parse_file()`. That
  way every file is parsed exactly once even when both the chunker and the
  graph layer process the same source.
- Rules are declarative (`LangGraphRules`) so adding a language is a matter
  of listing the AST node types we care about; the walker logic is shared.
- Cross-file resolution is intentionally NOT here. Keeping it out means
  this module is pure (no I/O, no global state) and trivially testable.
- We do NOT extract every node-type some other tool might want (concept
  nodes, hyper-edges, semantic_similar_to). The graph is built to answer
  three concrete questions: "who calls X", "what does X call", "what does
  this file import". Anything else is out of scope.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import os
import sys
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

from ..chunking import declared_name, parse_file, script_class_path
from . import cs_recovery


# ---------------------------------------------------------------------------
# ID generation (stable, deterministic, cross-file)
# ---------------------------------------------------------------------------
#
# `_make_id` mirrors graphify/extract.py:_make_id byte for byte. The per-file
# part fed to it does not: graphify's `parent.stem` merges files that share a
# directory name and a file name, so ours carries a digest of the whole path
# (see `_file_id_stem`), and file and symbol IDs differ from graphify's.

_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)
_REPEAT_UNDERSCORE = re.compile(r"_+")


def _make_id(*parts: str) -> str:
    """Build a stable node ID from one or more name parts.

    NFKC-normalize so composed and decomposed Unicode collapse to the same
    ID. Lowercase so case-only renames don't bifurcate the node. Strip
    everything that isn't `\\w`. Empty / whitespace-only parts are dropped
    before joining.
    """
    combined = "_".join(p.strip("_.") for p in parts if p)
    combined = unicodedata.normalize("NFKC", combined)
    cleaned = _NON_WORD.sub("_", combined)
    cleaned = _REPEAT_UNDERSCORE.sub("_", cleaned)
    return cleaned.strip("_").casefold()


def _file_stem(path: str) -> str:
    """Return `parent.name + "." + stem`: the file's label in the graph."""
    p = Path(path)
    parent = p.parent.name
    if parent and parent not in (".", ""):
        return f"{parent}.{p.stem}"
    return p.stem


def _file_id_stem(path: str) -> str:
    """What the IDs of a file and of its symbols are built from: the label
    plus a digest of the whole path, so they are unique per file.

    The label alone is not. Every Unity package has a Runtime/AssemblyInfo.cs,
    two packages can each have a tests/test_utils.py with a `test_parse`, and
    a shared ID merges the two files, or the two functions, into one node:
    one set of callers, one blast radius, for two different things. Windows
    paths are case-folded first, since casing does not tell files apart there.
    """
    digest = hashlib.sha256(os.path.normcase(path).encode("utf-8")).hexdigest()[:8]
    return f"{_file_stem(path)}.{digest}"


# ---------------------------------------------------------------------------
# Language rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LangGraphRules:
    """Declarative rules for one language. The walker is shared.

    Each field is a *set of AST node types*; matching is done by exact
    string comparison against `node.type`.
    """

    # Container nodes (class, struct, namespace, module, ...) — we recurse
    # INTO them and prefix nested chunk names with the container's name.
    container_types: frozenset

    # Top-level function / method / constructor declarations — these become
    # graph nodes (kind="function").
    function_types: frozenset

    # File-level import statements (handled via `import_handler`).
    import_types: frozenset

    # Call expressions — the walker scans function bodies looking for these.
    call_types: frozenset

    # Field name to read the callee subtree from a call node. Default
    # matches Python / JS / Go / Rust / Swift / Kotlin / Java.
    call_function_field: str = "function"

    # Member-style accessors (`obj.foo`, `obj->foo`, `obj::foo`). When the
    # callee subtree's type is in this set, treat it as a method call and
    # read the method name from `call_accessor_field`.
    call_accessor_types: frozenset = frozenset()
    call_accessor_field: str = "name"

    # Grammars that keep the receiver as a field of the call node itself
    # (Java `method_invocation`: `object`, `name`). A call with that field is
    # a member call; without it Java's `list.add()` was a plain call to the
    # one project method named `add`.
    call_receiver_field: Optional[str] = None

    # A declaration whose value is a function is a function too, named by
    # the declaration: `const pickActor = (x) => ...`, `f = () => ...` in a
    # class body. Until 2026-11-22 these had no node, so a TS/JS codebase
    # written with arrow functions had no callers or callees for them.
    declarator_types: frozenset = frozenset()
    function_value_types: frozenset = frozenset()

    # Some grammars (PHP `member_call_expression`, `scoped_call_expression`)
    # don't wrap the callee in an accessor node — instead the method name is
    # a direct field on the call node itself. List those call types here.
    direct_member_call_types: frozenset = frozenset()
    # None: the call node has no name field and the method name is its
    # first identifier child (GDScript `attribute_call`, `base_call`).
    direct_member_call_field: Optional[str] = "name"

    # When walking a function body, do NOT recurse into nested chunks of
    # these types — nested function definitions are independent callers.
    function_boundary_types: frozenset = frozenset()

    # Custom import extractor. Signature:
    #   handler(node, source: bytes, file_id: str, edges: list, file_path: str)
    # Each handler appends edges to the list. The default handler skips
    # nodes it does not recognize so unsupported languages still build a
    # partial graph (functions + intra-file calls).
    import_handler: Optional[Callable] = None

    # Custom inheritance extractor. Signature:
    #   handler(container_node, source: bytes, container_id: str,
    #           file_path: str, raw_inherits: list)
    # Each handler appends entries to raw_inherits with shape:
    #   {"child": container_id, "base_name": "<name>",
    #    "base_kind": "extends"|"implements"|"extends_or_implements",
    #    "file": file_path, "line": int}
    # The builder later resolves base_name against the global symbol index
    # and emits `inherits` edges with the same confidence policy as calls.
    # Languages without a class-extension model (C, Go) leave this None.
    inheritance_handler: Optional[Callable] = None

    # Custom container-scan hook for languages where containers can show up
    # under unusual wrappers (e.g. C# file-scoped namespace). Optional.
    extra_container_hook: Optional[Callable] = None


# ---------------------------------------------------------------------------
# Helpers (shared across handlers)
# ---------------------------------------------------------------------------


def _text(node, source: bytes) -> str:
    return source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _name_of(node, source: bytes) -> Optional[str]:
    """Best-effort symbol name extraction.

    1. Prefer `node.child_by_field_name("name")` — this is what every
       tree-sitter grammar uses when there's exactly one canonical name
       field on the declaration. Critical for C# method_declaration which
       has two `identifier` children (return type + name).
    2. Fall back to the first non-keyword child for grammars that don't
       expose a `name` field (Ruby `class` has `constant`, etc.).
    """
    nm = node.child_by_field_name("name")
    if nm is not None:
        return _text(nm, source)
    if node.type == "function_definition" and node.child_by_field_name("declarator") is not None:
        # C and C++ name a function inside its declarators.
        nm = declared_name(node.child_by_field_name("declarator"))
        if nm:
            return nm
    # Generic fallback: first child that looks like an identifier.
    for c in node.children:
        if c.type in ("identifier", "constant", "type_identifier",
                      "simple_identifier", "name", "qualified_name",
                      "property_identifier", "field_identifier"):
            return _text(c, source)
    return None


# ---------------------------------------------------------------------------
# Import handlers (one per language family)
# ---------------------------------------------------------------------------
#
# Each handler is intentionally minimal — we extract enough to build a
# qualitative import graph ("file X depends on module Y") without trying
# to resolve every path alias / extension rewrite the way graphify does.


# What an import may resolve to, and a cache of file-system lookups, for one
# builder operation (a rebuild, one file's update). `accepts` says whether a
# path is a file of the index (inside the codebase, a supported extension,
# not ignored): an import naming a file outside it is unresolved, as for a
# package, instead of a stub named after that file. Without a context (an
# isolated extract_file) every existing file is accepted and nothing cached.
_ACCEPTS: contextvars.ContextVar = contextvars.ContextVar("lynx_graph_accepts", default=None)
_STATS: contextvars.ContextVar = contextvars.ContextVar("lynx_graph_stats", default=None)


@contextlib.contextmanager
def resolution_context(accepts: Optional[Callable[[str], bool]] = None):
    """Imports resolve only to files `accepts` admits, and file-system
    lookups are cached until the block ends (the tree does not change during
    one builder operation)."""
    a = _ACCEPTS.set(accepts)
    s = _STATS.set({})
    try:
        yield
    finally:
        _ACCEPTS.reset(a)
        _STATS.reset(s)


def _stat(kind: str, path: str) -> bool:
    cache = _STATS.get()
    key = (kind, path)
    if cache is not None and key in cache:
        return cache[key]
    hit = os.path.isfile(path) if kind == "f" else os.path.exists(path)
    if cache is not None:
        cache[key] = hit
    return hit


def _is_file(path: str) -> bool:
    return _stat("f", path)


def _exists(path: str) -> bool:
    return _stat("e", path)


def _admitted(path: str) -> bool:
    accepts = _ACCEPTS.get()
    if accepts is None:
        return True
    cache = _STATS.get()
    key = ("a", path)
    if cache is not None and key in cache:
        return cache[key]
    hit = accepts(path)
    if cache is not None:
        cache[key] = hit
    return hit


def _memo(kind: str, file_path: str, module: str, resolve: Callable[[], Optional[str]]) -> Optional[str]:
    """What an import resolves to depends only on the importing file's
    folder and the specifier: within one builder operation every file of a
    folder importing `three` or `./util` asks once."""
    cache = _STATS.get()
    if cache is None:
        return resolve()
    key = (kind, os.path.dirname(os.path.abspath(file_path)), module)
    if key not in cache:
        cache[key] = resolve()
    return cache[key]


_PY_ROOT_MARKERS = ("pyproject.toml", "setup.py", "setup.cfg", ".git")
_PY_ROOT_LEVELS = 4
_PY_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ()))


def _python_module_file(base: str, parts: list) -> Optional[str]:
    """`base/a/b/__init__.py` (a package) or `base/a/b.py`, as Python's path
    finder prefers them; None when neither exists."""
    path = os.path.join(base, *parts)
    for c in (os.path.join(path, "__init__.py"), path + ".py", path + ".pyi"):
        if _is_file(c):
            c = os.path.normpath(os.path.abspath(c))
            return c if _admitted(c) else None
    return None


def _python_roots(file_path: str) -> list:
    """Where an absolute import of `file_path` is looked for: the folder that
    holds its outermost package, then up to _PY_ROOT_LEVELS folders above,
    each also with `src/` (the src layout), stopping at a project root
    marker. Bounded so a lookup never wanders far outside the project."""
    d = os.path.dirname(os.path.abspath(file_path))
    while _is_file(os.path.join(d, "__init__.py")):
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    roots = []
    for _ in range(_PY_ROOT_LEVELS + 1):
        roots += [d, os.path.join(d, "src")]
        if any(_exists(os.path.join(d, m)) for m in _PY_ROOT_MARKERS):
            break
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return roots


def _resolve_python_module(file_path: str, module: str) -> Optional[str]:
    """The project file a Python import names: `.engine` and `..pkg.x`
    relative to the importing file's package, `pkg.engine` from the roots
    above. None for the standard library, installed packages and anything
    not on disk."""
    return _memo("py", file_path, module, lambda: _resolve_python_module_uncached(file_path, module))


def _resolve_python_module_uncached(file_path: str, module: str) -> Optional[str]:
    dots = len(module) - len(module.lstrip("."))
    parts = [p for p in module[dots:].split(".") if p]
    if dots:
        base = os.path.dirname(os.path.abspath(file_path))
        for _ in range(dots - 1):
            base = os.path.dirname(base)
        if not parts:
            init = os.path.normpath(os.path.join(base, "__init__.py"))
            return init if _is_file(init) and _admitted(init) else None
        return _python_module_file(base, parts)
    if not parts or parts[0] in _PY_STDLIB:
        return None
    for root in _python_roots(file_path):
        hit = _python_module_file(root, parts)
        if hit:
            return hit
    return None


def _python_import_edge(file_id: str, file_path: str, module: str, relation: str) -> Optional[dict]:
    resolved = _resolve_python_module(file_path, module)
    if resolved is None and not module.lstrip("."):
        return None
    return {
        "source": file_id,
        "target": (_make_id(_file_id_stem(resolved)) if resolved
                   else unresolved_import_target(file_path, module)),
        "relation": relation,
        "module": module,
    }


def _spec(edges: list, relation: str, module: str, item: bool = False, reexport: bool = False) -> None:
    """Record an import the file tries, resolved or not (see `import_specs`
    in extract_file): what the incremental path needs to redo it when a
    file appears or goes."""
    edges.append({"relation": "_spec", "spec": [relation, module, item, reexport]})


def _handle_python_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    # import_statement: `import a.b.c` or `import a as alias`
    # import_from_statement: `from a.b import c, d`, `from . import x`
    # A project module points at its file, as relative TS/JS imports do since
    # E26: until 2026-11-22 every Python import was an "external" stub, the
    # project's own included (338 of 338 in Lynx's source), so the graph
    # could not say which file imports which.
    if node.type == "import_statement":
        for c in node.children:
            if c.type in ("dotted_name", "aliased_import"):
                # For aliased_import, the imported module is the first child.
                target = c
                if c.type == "aliased_import":
                    target = c.child_by_field_name("name") or c.children[0]
                mod = _text(target, source).strip()
                if mod:
                    _spec(edges, "imports", mod)
                    edge = _python_import_edge(file_id, file_path, mod, "imports")
                    if edge:
                        edges.append(edge)
    elif node.type == "import_from_statement":
        mod_node = node.child_by_field_name("module_name")
        if mod_node is None:
            return
        mod = _text(mod_node, source).strip()
        if not mod:
            return
        _spec(edges, "imports_from", mod)
        edge = _python_import_edge(file_id, file_path, mod, "imports_from")
        if edge:
            edges.append(edge)
        # `from pkg import engine` and `from . import engine` may name
        # submodules: each one found on disk is imported too.
        for c in node.children:
            if c is mod_node or c.start_byte == mod_node.start_byte:
                continue
            if c.type not in ("dotted_name", "aliased_import"):
                continue
            name_node = c.child_by_field_name("name") if c.type == "aliased_import" else c
            name = _text(name_node or c, source).strip()
            if not name:
                continue
            sub = mod + name if mod.endswith(".") else f"{mod}.{name}"
            _spec(edges, "imports_from", sub, item=True)
            if _resolve_python_module(file_path, sub):
                edges.append(_python_import_edge(file_id, file_path, sub, "imports_from"))


_JS_MODULE_EXTS = (".ts", ".tsx", ".mts", ".cts", ".d.ts", ".js", ".jsx", ".mjs", ".cjs")

# Files whose code reaches another file's symbols only through an import Lynx
# resolves to that file: ES modules. The builder lets `obj.f()` in these
# files land only on methods of the files they import. Not in other
# languages: C# sees a whole namespace without a `using` per file, GDScript a
# `class_name` from anywhere, Python an object of a class it never imported.
# Applying the rule to them (2026-11-22, commit 658a935) dropped every
# cross-file member call they had: `a.Foo()` in C#, `m.move()` in GDScript.
IMPORT_SCOPED_EXTS = frozenset(_JS_MODULE_EXTS)


def _resolve_module_base(base: str) -> Optional[str]:
    """The file an ES module path (absolute, without resolution rules
    applied yet) names, as the TypeScript and Node resolvers find it: the
    path as written, with an extension added, a `.js` written for a `.ts`
    source (TypeScript's ES module convention), or the folder's `index`."""
    base = os.path.normpath(base)
    stem, ext = os.path.splitext(base)
    candidates = []
    if ext in _JS_MODULE_EXTS:
        candidates.append(base)
        if ext in (".js", ".jsx", ".mjs", ".cjs"):
            candidates += [stem + ".ts", stem + ".tsx", stem + ".mts", stem + ".cts"]
    candidates += [base + e for e in _JS_MODULE_EXTS]
    candidates += [os.path.join(base, "index" + e) for e in _JS_MODULE_EXTS]
    for c in candidates:
        if _is_file(c):
            c = os.path.normpath(os.path.abspath(c))
            return c if _admitted(c) else None
    return None


def _resolve_relative_module(file_path: str, raw: str) -> Optional[str]:
    """The file a relative ES module specifier names; None when no such file
    exists."""
    return _resolve_module_base(os.path.join(os.path.dirname(file_path), raw))


_TSCONFIG_NAMES = ("tsconfig.json", "jsconfig.json")
_TSCONFIG_LEVELS = 8
_tsconfig_cache: dict = {}


def _jsonc(text: str):
    """tsconfig.json is JSON with comments and trailing commas."""
    import json
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j
            continue
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        else:
            out.append(c)
        i += 1
    return json.loads(_TRAILING_COMMA.sub(r"\1", "".join(out)))


_TRAILING_COMMA = re.compile(r",(\s*[}\]])")


def _tsconfig_options(path: str, depth: int = 0) -> dict:
    """compilerOptions.baseUrl and .paths of a tsconfig, following a relative
    `extends`, with baseUrl made absolute and paths' base recorded."""
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return {}
    hit = _tsconfig_cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    try:
        data = _jsonc(Path(path).read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        data = {}
    here = os.path.dirname(path)
    opts: dict = {}
    ext = data.get("extends") if isinstance(data, dict) else None
    if isinstance(ext, str) and ext.startswith(".") and depth < 3:
        parent = os.path.normpath(os.path.join(here, ext))
        if not parent.endswith(".json"):
            parent += ".json"
        opts = dict(_tsconfig_options(parent, depth + 1))
    co = data.get("compilerOptions") if isinstance(data, dict) else None
    if isinstance(co, dict):
        if isinstance(co.get("baseUrl"), str):
            opts["baseUrl"] = os.path.normpath(os.path.join(here, co["baseUrl"]))
        if isinstance(co.get("paths"), dict):
            opts["paths"] = co["paths"]
            opts["paths_base"] = opts.get("baseUrl") or here
    if "paths" in opts and "baseUrl" in opts:
        opts["paths_base"] = opts["baseUrl"]
    _tsconfig_cache[path] = (mtime, opts)
    return opts


def _nearest_tsconfig(file_path: str) -> Optional[str]:
    d = os.path.dirname(os.path.abspath(file_path))
    for _ in range(_TSCONFIG_LEVELS):
        for name in _TSCONFIG_NAMES:
            c = os.path.join(d, name)
            if _is_file(c):
                return c
        if _exists(os.path.join(d, ".git")):
            return None
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent
    return None


def _resolve_aliased_module(file_path: str, raw: str) -> Optional[str]:
    """A non-relative specifier through the nearest tsconfig/jsconfig:
    `paths` patterns (`@/*` -> `src/*`), then `baseUrl`. None when neither
    names a project file, as for a package (`three`, `react`)."""
    cfg = _nearest_tsconfig(file_path)
    if cfg is None:
        return None
    opts = _tsconfig_options(cfg)
    paths = opts.get("paths") or {}
    for pattern, targets in paths.items():
        if not isinstance(targets, list):
            continue
        if "*" in pattern:
            prefix, _star, suffix = pattern.partition("*")
            if not (raw.startswith(prefix) and raw.endswith(suffix) and len(raw) >= len(prefix) + len(suffix)):
                continue
            star = raw[len(prefix):len(raw) - len(suffix)]
        elif raw != pattern:
            continue
        else:
            star = ""
        for target in targets:
            if isinstance(target, str):
                hit = _resolve_module_base(os.path.join(opts["paths_base"], target.replace("*", star)))
                if hit:
                    return hit
    if opts.get("baseUrl"):
        return _resolve_module_base(os.path.join(opts["baseUrl"], raw))
    return None


def _resolve_js_module(file_path: str, raw: str) -> Optional[str]:
    if raw.startswith("."):
        return _memo("js", file_path, raw, lambda: _resolve_relative_module(file_path, raw))
    return _memo("js", file_path, raw, lambda: _resolve_aliased_module(file_path, raw))


def resolve_import(importer: str, module: str) -> Optional[str]:
    """The project file an import in `importer` names, for the languages
    whose imports Lynx resolves (TS/JS relative specifiers, Python); None
    otherwise. Shared by the extractor and the builder's incremental path,
    so an update gives the graph a full rebuild would."""
    ext = os.path.splitext(importer)[1].lower()
    if ext in _JS_MODULE_EXTS:
        return _resolve_js_module(importer, module)
    if ext in (".py", ".pyi"):
        return _resolve_python_module(importer, module)
    return None


def unresolved_import_target(importer: str, module: str) -> str:
    """The stub an import points at while it names no project file: the
    importer and the specifier for a relative one (each is its own), the
    top-level package otherwise (`three`, `numpy`, `os`)."""
    ext = os.path.splitext(importer)[1].lower()
    if module.startswith("."):
        return _make_id(importer, module)
    if ext in (".py", ".pyi"):
        return _make_id(module.split(".")[0])
    return _make_id(module.split("/")[0])


def file_name_keys(abs_path: str) -> set:
    """The names an import may call a file by, case-folded (on Windows
    `./widget` resolves to Widget.ts): its stem, and for an `index` or
    `__init__` its folder's name."""
    stem = os.path.basename(abs_path).split(".")[0].casefold()
    keys = {stem}
    if stem in ("index", "__init__"):
        keys.add(os.path.basename(os.path.dirname(abs_path)).casefold())
    return keys


def import_key(module: str, importer: str) -> Optional[str]:
    """The last name in an import, case-folded: what `file_name_keys` of
    the file it names would hold. None for a language whose imports Lynx
    does not resolve."""
    ext = os.path.splitext(importer)[1].lower()
    if ext in _JS_MODULE_EXTS:
        return module.rstrip("/").split("/")[-1].split(".")[0].casefold()
    if ext in (".py", ".pyi"):
        return module.lstrip(".").split(".")[-1].casefold()
    return None


def import_via_alias(module: str, importer: str) -> bool:
    """A non-relative TS/JS specifier that the importer's tsconfig `paths`
    may map to any file, under any name (`~lib` -> lib/index.ts)."""
    if module.startswith(".") or os.path.splitext(importer)[1].lower() not in _JS_MODULE_EXTS:
        return False
    cfg = _nearest_tsconfig(importer)
    for key in ((_tsconfig_options(cfg).get("paths") or {}) if cfg else {}):
        prefix, star, suffix = key.partition("*")
        if module == key or (star and module.startswith(prefix) and module.endswith(suffix)):
            return True
    return False


def import_could_name(module: str, importer: str, abs_path: str) -> bool:
    """Cheap test before resolving: can `module` (written in `importer`) name
    the file `abs_path` at all? A prefilter may let through more than
    resolves, never less. Keeps the incremental path from resolving every
    import of the standard library on each file save."""
    key = import_key(module, importer)
    if key is None:
        return False
    if os.path.splitext(importer)[1].lower() in (".py", ".pyi") and not key:
        # `from . import x` names the package itself, its __init__.py.
        return os.path.basename(abs_path).split(".")[0] == "__init__"
    if key in file_name_keys(abs_path) or key in ("", ".."):
        return True
    return import_via_alias(module, importer)


def _handle_js_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    # import_statement covers ES module imports. The module specifier is the
    # single `string` child of the import. `export { x } from "./y"` and
    # `export * from "./y"` (a barrel) import too, and are marked so that a
    # file importing the barrel reaches what it re-exports.
    reexport = node.type == "export_statement"
    if reexport and node.child_by_field_name("source") is None:
        return
    if node.type not in ("import_statement", "export_statement"):
        return
    for c in node.children:
        if c.type == "string":
            raw = _text(c, source).strip().strip('"').strip("'")
            if not raw:
                continue
            # A relative import points at the file it names, so "which files
            # import X" and every query built on it see the project's own
            # dependencies. Until 2026-11-22 it pointed at a stub made of the
            # importing path and the specifier: on a 214k-line TypeScript game
            # all 5,663 project imports were "external", 5,534 of them files
            # in the index. Bare specifiers stay packages.
            _spec(edges, "imports_from", raw, reexport=reexport)
            resolved = _resolve_js_module(file_path, raw)
            target = (_make_id(_file_id_stem(resolved)) if resolved
                      else unresolved_import_target(file_path, raw))
            edge = {
                "source": file_id,
                "target": target,
                "relation": "imports_from",
                "module": raw,
            }
            if reexport:
                edge["reexport"] = True
            edges.append(edge)
            return


def _handle_csharp_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    if node.type != "using_directive":
        return
    # `global using X;` holds for every file of the project, not only this one.
    is_global = any(not c.is_named and _text(c, source) == "global" for c in node.children)
    children = list(node.children)
    # `using Script = Game.Data.Script;`: the module is what follows `=`,
    # the name before it is only the alias.
    alias = None
    for i, c in enumerate(children):
        if not c.is_named and _text(c, source) == "=":
            alias = _text(children[i - 1], source).strip() if i else None
            children = children[i + 1:]
            break
    for c in children:
        if c.type in ("qualified_name", "identifier", "generic_name"):
            mod = _text(c, source).strip()
            if mod:
                edge = {
                    "source": file_id,
                    "target": _make_id(mod),
                    "relation": "imports",
                    "module": mod,
                }
                if is_global:
                    edge["global"] = True
                if alias:
                    edge["alias"] = alias
                edges.append(edge)
                return


def _handle_java_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    if node.type != "import_declaration":
        return
    # Walk children until we find a (possibly nested) scoped_identifier or identifier.
    def collect(n) -> str:
        if n.type in ("identifier",):
            return _text(n, source)
        if n.type == "scoped_identifier":
            scope = n.child_by_field_name("scope")
            name = n.child_by_field_name("name")
            left = collect(scope) if scope else ""
            right = collect(name) if name else ""
            return f"{left}.{right}" if left and right else (left or right)
        # Fallback
        return _text(n, source).strip(";").strip()
    for c in node.children:
        if c.type in ("scoped_identifier", "identifier"):
            mod = collect(c).strip(".")
            if mod:
                edges.append({
                    "source": file_id,
                    "target": _make_id(mod),
                    "relation": "imports",
                    "module": mod,
                })
                return


def _handle_go_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    # import_declaration wraps import_spec or import_spec_list.
    if node.type != "import_declaration":
        return
    def emit_spec(spec_node):
        path_node = spec_node.child_by_field_name("path")
        if path_node is None:
            for c in spec_node.children:
                if c.type == "interpreted_string_literal":
                    path_node = c
                    break
        if path_node is None:
            return
        raw = _text(path_node, source).strip().strip('"')
        if raw:
            edges.append({
                "source": file_id,
                "target": _make_id(raw),
                "relation": "imports",
                "module": raw,
            })
    for c in node.children:
        if c.type == "import_spec":
            emit_spec(c)
        elif c.type == "import_spec_list":
            for sub in c.children:
                if sub.type == "import_spec":
                    emit_spec(sub)


def _handle_rust_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    if node.type != "use_declaration":
        return
    arg = node.child_by_field_name("argument")
    if arg is None:
        for c in node.children:
            if c.type in ("scoped_use_list", "scoped_identifier", "identifier", "use_list"):
                arg = c
                break
    if arg is None:
        return
    raw = _text(arg, source).split("::")[0].strip()
    if raw:
        edges.append({
            "source": file_id,
            "target": _make_id(raw),
            "relation": "imports",
            "module": _text(arg, source).strip(";").strip(),
        })


def _handle_c_include(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    if node.type != "preproc_include":
        return
    path_node = node.child_by_field_name("path")
    if path_node is None:
        for c in node.children:
            if c.type in ("string_literal", "system_lib_string"):
                path_node = c
                break
    if path_node is None:
        return
    raw = _text(path_node, source).strip().strip('"').strip("<>")
    if raw:
        edges.append({
            "source": file_id,
            "target": _make_id(raw),
            "relation": "imports",
            "module": raw,
        })


def _handle_ruby_require(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    # Ruby has no import node. `require "foo"` is a regular call. We only
    # treat top-level calls whose method name matches a known loader.
    if node.type != "call":
        return
    method = node.child_by_field_name("method")
    if method is None:
        for c in node.children:
            if c.type == "identifier":
                method = c
                break
    if method is None or _text(method, source) not in ("require", "require_relative", "load", "autoload"):
        return
    args = node.child_by_field_name("arguments")
    if args is None:
        for c in node.children:
            if c.type == "argument_list":
                args = c
                break
    if args is None:
        return
    for c in args.children:
        if c.type == "string":
            for cc in c.children:
                if cc.type == "string_content":
                    raw = _text(cc, source).strip()
                    if raw:
                        edges.append({
                            "source": file_id,
                            "target": _make_id(raw),
                            "relation": "imports",
                            "module": raw,
                        })
            return


def _handle_php_use(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    if node.type != "namespace_use_declaration":
        return
    for c in node.children:
        if c.type == "namespace_use_clause":
            # The clause wraps a qualified_name (or name) — take its text.
            for cc in c.children:
                if cc.type in ("qualified_name", "name"):
                    mod = _text(cc, source).strip()
                    if mod:
                        edges.append({
                            "source": file_id,
                            "target": _make_id(mod),
                            "relation": "imports",
                            "module": mod,
                        })


def _handle_kotlin_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    if node.type != "import":
        return
    for c in node.children:
        if c.type in ("qualified_identifier", "identifier"):
            mod = _text(c, source).strip()
            if mod:
                edges.append({
                    "source": file_id,
                    "target": _make_id(mod),
                    "relation": "imports",
                    "module": mod,
                })
                return


def _handle_swift_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    if node.type != "import_declaration":
        return
    for c in node.children:
        if c.type in ("identifier", "simple_identifier"):
            mod = _text(c, source).strip()
            if mod:
                edges.append({
                    "source": file_id,
                    "target": _make_id(mod),
                    "relation": "imports",
                    "module": mod,
                })
                return


# ---------------------------------------------------------------------------
# Inheritance handlers (one per language family)
# ---------------------------------------------------------------------------
#
# Each handler is called by the walker once for every container node (class /
# interface / struct / trait / ...). It appends entries to `raw_inherits` for
# every base type listed on the declaration; the builder resolves the names
# cross-file with the same policy as calls (1 match → resolved, N → ambiguous,
# 0 → drop). The single relation emitted on resolved edges is "inherits"; the
# distinction between extends-a-class vs implements-an-interface (when the
# language exposes it) is preserved in the edge attribute `base_kind`.
#
# Conservative behavior across grammars: we extract the *innermost identifier*
# of each base expression (so generics like `List<T>` resolve as `List`, and
# qualified names like `System.Collections.IList` resolve as `IList`). Better
# than nothing; the global symbol index handles the rest.


def _innermost_identifier(node, source: bytes) -> Optional[str]:
    """Walk a base-type expression down to its innermost identifier.

    Handles `List<T>` (returns `List`), `System.Foo.Bar` (returns `Bar`),
    `Container[int]` (returns `Container`), `a::b::C` (returns `C`).
    Returns None when no usable name can be extracted.
    """
    # Direct leaf identifier types.
    if node.type in ("identifier", "type_identifier", "simple_identifier",
                     "constant", "name", "property_identifier"):
        text = _text(node, source).strip()
        return text or None

    # Try a `name` field first — common across grammars.
    name_field = node.child_by_field_name("name")
    if name_field is not None and name_field is not node:
        out = _innermost_identifier(name_field, source)
        if out:
            return out

    # Qualified/scoped/attribute access: the rightmost child is the leaf name.
    if node.type in (
        "qualified_name", "scoped_identifier", "scoped_type_identifier",
        "attribute", "member_expression", "navigation_expression",
        "qualified_identifier",
    ):
        named = [c for c in node.children if c.is_named]
        if named:
            out = _innermost_identifier(named[-1], source)
            if out:
                return out

    # Generic / subscript wrappers: prefer the first identifier-ish child.
    if node.type in ("generic_name", "generic_type", "subscript",
                     "parameterized_type"):
        named = [c for c in node.children if c.is_named]
        if named:
            out = _innermost_identifier(named[0], source)
            if out:
                return out

    # Last-resort: walk children once looking for any direct identifier.
    for c in node.children:
        if c.is_named and c.type in (
            "identifier", "type_identifier", "simple_identifier",
            "constant", "name", "property_identifier",
        ):
            text = _text(c, source).strip()
            if text:
                return text
    return None


def _handle_csharp_inheritance(container_node, source: bytes,
                               container_id: str, file_path: str,
                               raw_inherits: list) -> None:
    """C#: `class Foo : Bar, IBaz, Generic<T> { ... }`. The base list is a
    `base_list` child of the class/struct/interface declaration. The grammar
    does not distinguish a class extension from interface implementation
    syntactically, so we emit every entry with `base_kind="extends_or_implements"`.
    """
    if container_node.type not in (
        "class_declaration", "struct_declaration", "interface_declaration",
        "record_declaration",
    ):
        return
    base_list = None
    for c in container_node.children:
        if c.type == "base_list":
            base_list = c
            break
    if base_list is None:
        return
    for c in base_list.children:
        if not c.is_named:
            continue
        name = _innermost_identifier(c, source)
        if not name:
            continue
        item = {
            "child": container_id,
            "base_name": name,
            "base_kind": "extends_or_implements",
            "file": file_path,
            "line": c.start_point[0] + 1,
        }
        # `Util.Base` or `global::A.B.Base<T>(args)`: what comes before the
        # name tells which namespace (or enclosing type) the base is in.
        text = re.sub(r"<[^<>]*(?:<[^<>]*>[^<>]*)*>", "", _text(c, source).split("(")[0])
        text = text.replace("global::", "").strip()
        if "." in text and text.rsplit(".", 1)[1].strip() == name:
            item["qualifier"] = text.rsplit(".", 1)[0].strip()
        raw_inherits.append(item)


def _handle_python_inheritance(container_node, source: bytes,
                               container_id: str, file_path: str,
                               raw_inherits: list) -> None:
    """Python: `class Foo(Base, Mixin, generic.Container[int]):`. The bases
    are inside an `argument_list` named child. Python has no formal
    distinction between extends and implements (duck typing); everything is
    `base_kind="extends"`.
    """
    if container_node.type != "class_definition":
        return
    args = None
    for c in container_node.children:
        if c.type == "argument_list":
            args = c
            break
    if args is None:
        return
    for c in args.children:
        if not c.is_named:
            continue
        if c.type == "keyword_argument":
            # `metaclass=X` or similar — not a base class.
            continue
        name = _innermost_identifier(c, source)
        if not name:
            continue
        raw_inherits.append({
            "child": container_id,
            "base_name": name,
            "base_kind": "extends",
            "file": file_path,
            "line": c.start_point[0] + 1,
        })


def _handle_java_inheritance(container_node, source: bytes,
                             container_id: str, file_path: str,
                             raw_inherits: list) -> None:
    """Java separates `extends` (one superclass) from `implements` (N
    interfaces) at the grammar level: fields `superclass` and `super_interfaces`.
    """
    if container_node.type not in ("class_declaration", "interface_declaration",
                                   "enum_declaration"):
        return
    # superclass: extends X
    for c in container_node.children:
        if c.type == "superclass":
            for sub in c.children:
                if sub.is_named and sub.type in (
                    "type_identifier", "scoped_type_identifier",
                    "generic_type",
                ):
                    name = _innermost_identifier(sub, source)
                    if name:
                        raw_inherits.append({
                            "child": container_id,
                            "base_name": name,
                            "base_kind": "extends",
                            "file": file_path,
                            "line": sub.start_point[0] + 1,
                        })
        elif c.type in ("super_interfaces", "extends_interfaces"):
            # Both wrap a `type_list` of interface names.
            for sub in c.children:
                if sub.type == "type_list":
                    for t in sub.children:
                        if not t.is_named:
                            continue
                        name = _innermost_identifier(t, source)
                        if name:
                            raw_inherits.append({
                                "child": container_id,
                                "base_name": name,
                                "base_kind": "implements",
                                "file": file_path,
                                "line": t.start_point[0] + 1,
                            })


def _handle_ts_inheritance(container_node, source: bytes,
                           container_id: str, file_path: str,
                           raw_inherits: list) -> None:
    """TypeScript / TSX / JavaScript: `class_heritage > {extends_clause,
    implements_clause}`. JavaScript only has `extends` (no implements).
    Also handles `abstract_class_declaration`."""
    if container_node.type not in (
        "class_declaration", "abstract_class_declaration",
        "interface_declaration",
    ):
        return
    heritage = None
    for c in container_node.children:
        if c.type == "class_heritage":
            heritage = c
            break
        if c.type == "extends_type_clause":
            # interface_declaration in TS uses a flat extends_type_clause sibling
            heritage = container_node  # treat container itself as heritage source
            break
    bases = []
    if heritage is None:
        return
    if heritage is container_node:
        # Interface case: iterate the container's own extends_type_clause(s)
        for c in container_node.children:
            if c.type == "extends_type_clause":
                for sub in c.children:
                    if sub.is_named and sub.type in (
                        "type_identifier", "nested_type_identifier",
                        "generic_type", "identifier",
                    ):
                        name = _innermost_identifier(sub, source)
                        if name:
                            bases.append((name, "extends", sub))
    else:
        for clause in heritage.children:
            if clause.type == "extends_clause":
                kind = "extends"
            elif clause.type == "implements_clause":
                kind = "implements"
            else:
                continue
            for sub in clause.children:
                if not sub.is_named:
                    continue
                # Skip the literal 'extends'/'implements' keywords.
                if sub.type in ("extends", "implements"):
                    continue
                if sub.type in (
                    "identifier", "type_identifier", "nested_type_identifier",
                    "generic_type", "member_expression",
                ):
                    name = _innermost_identifier(sub, source)
                    if name:
                        bases.append((name, kind, sub))
    for name, kind, node in bases:
        raw_inherits.append({
            "child": container_id,
            "base_name": name,
            "base_kind": kind,
            "file": file_path,
            "line": node.start_point[0] + 1,
        })


def _handle_cpp_inheritance(container_node, source: bytes,
                            container_id: str, file_path: str,
                            raw_inherits: list) -> None:
    """C++: `class Foo : public Bar, protected Baz { ... }`. The bases live
    in a `base_class_clause` child."""
    if container_node.type not in ("class_specifier", "struct_specifier"):
        return
    base_clause = None
    for c in container_node.children:
        if c.type == "base_class_clause":
            base_clause = c
            break
    if base_clause is None:
        return
    for c in base_clause.children:
        if not c.is_named:
            continue
        # Each base may be wrapped or be a direct identifier/qualified_identifier.
        name = _innermost_identifier(c, source)
        if not name:
            continue
        raw_inherits.append({
            "child": container_id,
            "base_name": name,
            "base_kind": "extends_or_implements",  # C++ doesn't formally split
            "file": file_path,
            "line": c.start_point[0] + 1,
        })


def _handle_kotlin_inheritance(container_node, source: bytes,
                               container_id: str, file_path: str,
                               raw_inherits: list) -> None:
    """Kotlin: `class Foo : Bar(), IBaz { ... }`. Bases live in a
    `delegation_specifier` list under the class_declaration."""
    if container_node.type not in ("class_declaration", "object_declaration"):
        return
    # tree-sitter-kotlin uses `delegation_specifiers` wrapper sometimes; iterate.
    for c in container_node.children:
        if c.type in ("delegation_specifier", "user_type", "constructor_invocation"):
            name = _innermost_identifier(c, source)
            if name:
                raw_inherits.append({
                    "child": container_id,
                    "base_name": name,
                    "base_kind": "extends_or_implements",
                    "file": file_path,
                    "line": c.start_point[0] + 1,
                })
        elif c.type == "delegation_specifiers":
            for sub in c.children:
                if sub.is_named:
                    name = _innermost_identifier(sub, source)
                    if name:
                        raw_inherits.append({
                            "child": container_id,
                            "base_name": name,
                            "base_kind": "extends_or_implements",
                            "file": file_path,
                            "line": sub.start_point[0] + 1,
                        })


def _handle_swift_inheritance(container_node, source: bytes,
                              container_id: str, file_path: str,
                              raw_inherits: list) -> None:
    """Swift: `class Foo: Bar, ProtocolP { ... }`. The list of base types
    is exposed as `inheritance_specifier` children."""
    if container_node.type not in ("class_declaration", "protocol_declaration"):
        return
    for c in container_node.children:
        if c.type in ("inheritance_specifier", "user_type", "type_inheritance_clause"):
            # type_inheritance_clause wraps inheritance_specifier list
            if c.type == "type_inheritance_clause":
                for sub in c.children:
                    if sub.is_named:
                        name = _innermost_identifier(sub, source)
                        if name:
                            raw_inherits.append({
                                "child": container_id,
                                "base_name": name,
                                "base_kind": "extends_or_implements",
                                "file": file_path,
                                "line": sub.start_point[0] + 1,
                            })
            else:
                name = _innermost_identifier(c, source)
                if name:
                    raw_inherits.append({
                        "child": container_id,
                        "base_name": name,
                        "base_kind": "extends_or_implements",
                        "file": file_path,
                        "line": c.start_point[0] + 1,
                    })


def _handle_php_inheritance(container_node, source: bytes,
                            container_id: str, file_path: str,
                            raw_inherits: list) -> None:
    """PHP: `class Foo extends Bar implements IBaz, IQux`. The base class
    is in `base_clause` and interfaces in `class_interface_clause`."""
    if container_node.type not in ("class_declaration", "interface_declaration",
                                   "trait_declaration"):
        return
    for c in container_node.children:
        if c.type == "base_clause":
            for sub in c.children:
                if sub.is_named and sub.type in ("name", "qualified_name"):
                    name = _innermost_identifier(sub, source)
                    if name:
                        raw_inherits.append({
                            "child": container_id,
                            "base_name": name,
                            "base_kind": "extends",
                            "file": file_path,
                            "line": sub.start_point[0] + 1,
                        })
        elif c.type == "class_interface_clause":
            for sub in c.children:
                if sub.is_named and sub.type in ("name", "qualified_name"):
                    name = _innermost_identifier(sub, source)
                    if name:
                        raw_inherits.append({
                            "child": container_id,
                            "base_name": name,
                            "base_kind": "implements",
                            "file": file_path,
                            "line": sub.start_point[0] + 1,
                        })


def _handle_ruby_inheritance(container_node, source: bytes,
                             container_id: str, file_path: str,
                             raw_inherits: list) -> None:
    """Ruby: `class Foo < Bar`. Single superclass via the `superclass` field."""
    if container_node.type != "class":
        return
    sup = container_node.child_by_field_name("superclass")
    if sup is None:
        return
    # superclass node wraps a constant / scope_resolution.
    for c in sup.children:
        if c.is_named:
            name = _innermost_identifier(c, source)
            if name:
                raw_inherits.append({
                    "child": container_id,
                    "base_name": name,
                    "base_kind": "extends",
                    "file": file_path,
                    "line": c.start_point[0] + 1,
                })
                return
    name = _innermost_identifier(sup, source)
    if name:
        raw_inherits.append({
            "child": container_id,
            "base_name": name,
            "base_kind": "extends",
            "file": file_path,
            "line": sup.start_point[0] + 1,
        })


def _handle_rust_inheritance(container_node, source: bytes,
                             container_id: str, file_path: str,
                             raw_inherits: list) -> None:
    """Rust: trait implementation `impl Trait for Type { ... }`. The
    container_types for Rust include `impl_item`, which has a `trait` field
    and a `type` field. We emit an `implements` edge from the *type* to the
    *trait* — i.e. Type-implements-Trait. That's the analog of "Type is a
    concrete realization of Trait" that callers want.
    """
    if container_node.type != "impl_item":
        return
    trait = container_node.child_by_field_name("trait")
    type_node = container_node.child_by_field_name("type")
    if trait is None or type_node is None:
        return
    trait_name = _innermost_identifier(trait, source)
    if not trait_name:
        return
    # Important: the `child` of the inherits relation should be the concrete
    # *type* (the implementer), not the impl block itself. The walker
    # registered the impl block as `container_id` though, and at the symbol
    # index level the type may or may not be defined in the same file.
    # Practical compromise: emit the edge with `child=container_id` (the impl
    # block, named `impl_<TraitName>_<TypeName>` via _name_of fallback).
    # Cross-file resolution via the type name as a separate `_inherits` base.
    type_name = _innermost_identifier(type_node, source)
    raw_inherits.append({
        "child": container_id,
        "base_name": trait_name,
        "base_kind": "implements",
        "file": file_path,
        "line": container_node.start_point[0] + 1,
        # Annotate with the impl's own type so queries can map back.
        "impl_target_type": type_name,
    })


def _handle_scala_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    """Scala: `import a.b.C` / `import a.b.{C, D}`. The dotted prefix is a
    sequence of `path` fields; emit one `imports` edge labelled with the full
    dotted module path, targeting its first segment (best-effort, like the
    other languages)."""
    if node.type != "import_declaration":
        return
    parts = [_text(c, source).strip() for c in node.children_by_field_name("path")]
    parts = [p for p in parts if p]
    if not parts:
        return
    mod = ".".join(parts)
    edges.append({
        "source": file_id,
        "target": _make_id(parts[0]),
        "relation": "imports",
        "module": mod,
    })


def _handle_scala_inheritance(container_node, source: bytes, container_id: str,
                              file_path: str, raw_inherits: list) -> None:
    """Scala: `class A(...) extends Base with Trait1`. The bases live in an
    `extend` field (an `extends_clause`) whose `type` children are the
    supertypes. Scala doesn't syntactically separate class extension from
    trait mixin, so every entry is emitted as `extends`."""
    if container_node.type not in (
        "class_definition", "object_definition", "trait_definition",
    ):
        return
    ext = container_node.child_by_field_name("extend")
    if ext is None:
        return
    for t in ext.children_by_field_name("type"):
        name = _innermost_identifier(t, source)
        if not name:
            continue
        raw_inherits.append({
            "child": container_id,
            "base_name": name,
            "base_kind": "extends",
            "file": file_path,
            "line": t.start_point[0] + 1,
        })


# ---------------------------------------------------------------------------
# Rules table
# ---------------------------------------------------------------------------
#
def _handle_objc_inheritance(container_node, source: bytes,
                             container_id: str, file_path: str,
                             raw_inherits: list) -> None:
    """Objective-C inheritance / protocol adoption:

      @interface Foo : Bar <ProtoA, ProtoB>   → extends Bar, implements ProtoA/B
      @interface Foo (Category) <Proto>         → implements Proto (no superclass)
      @protocol P <NSObject>                     → implements NSObject

    The superclass sits under a `superclass` field; adopted protocols are
    identifiers inside a `parameterized_arguments` (class) or
    `protocol_reference_list` (protocol) child.
    """
    sup = container_node.child_by_field_name("superclass")
    if sup is not None:
        name = _innermost_identifier(sup, source)
        if name:
            raw_inherits.append({
                "child": container_id,
                "base_name": name,
                "base_kind": "extends",
                "file": file_path,
                "line": sup.start_point[0] + 1,
            })
    for c in container_node.children:
        if c.type not in ("parameterized_arguments", "protocol_reference_list"):
            continue
        for t in c.children:
            if not t.is_named:
                continue
            name = _innermost_identifier(t, source)
            if not name:
                continue
            raw_inherits.append({
                "child": container_id,
                "base_name": name,
                "base_kind": "implements",
                "file": file_path,
                "line": t.start_point[0] + 1,
            })


# Keep in sync with `chunking._LANG_RULES`: same language keys, same node
# types where possible. SQL is intentionally absent — its DDL has no
# call/inheritance/import graph to extract. Languages without a graph rule
# (markdown, shaders, JSON, SQL) are simply skipped by `extract_file`.


def _gdscript_res_stem(string_node, source: bytes) -> Optional[str]:
    """`"res://enemies/enemy.gd"` -> `enemy`: the name a script without
    `class_name` goes by (see chunking.gdscript_script_class)."""
    raw = _text(string_node, source).strip().strip("\"'")
    return PurePosixPath(raw).stem or None


def _gdscript_base(extends_node, source: bytes) -> Optional[str]:
    """The base an `extends` names: `Node2D`, `Base.Inner` (-> `Inner`), or
    a script path."""
    for c in extends_node.children:
        if not c.is_named:
            continue
        if c.type == "string":
            return _gdscript_res_stem(c, source)
        if c.type == "type":
            inner = [n for n in c.children if n.is_named]
            c = inner[0] if inner else c
        return _innermost_identifier(c, source)
    return None


def _handle_gdscript_inheritance(container_node, source: bytes,
                                 container_id: str, file_path: str,
                                 raw_inherits: list) -> None:
    """GDScript: `class Inner extends Base:`, or for the script itself an
    `extends` line at the top (alone or after `class_name X`)."""
    if container_node.type == "class_definition":
        ext = container_node.child_by_field_name("extends")
    else:
        ext = None
        for c in container_node.children:
            if c.type == "extends_statement":
                ext = c
                break
            if c.type == "class_name_statement" and c.child_by_field_name("extends"):
                ext = c.child_by_field_name("extends")
                break
    if ext is None:
        return
    base = _gdscript_base(ext, source)
    if base:
        raw_inherits.append({
            "child": container_id,
            "base_name": base,
            "base_kind": "extends",
            "file": file_path,
            "line": ext.start_point[0] + 1,
        })


def _handle_gdscript_import(node, source: bytes, file_id: str, edges: list, file_path: str) -> None:
    """GDScript has no import statement. A file depends on another through
    `preload("res://...")` / `load(...)`, usually in a top-level const, and
    through `extends "res://..."`."""
    target = None
    if node.type == "extends_statement":
        target = next((c for c in node.children if c.type == "string"), None)
    elif node.type == "call":
        callee = next((c for c in node.children if c.is_named), None)
        if callee is None or callee.type != "identifier" \
                or _text(callee, source) not in ("preload", "load"):
            return
        args = node.child_by_field_name("arguments")
        if args is not None:
            target = next((c for c in args.children if c.type == "string"), None)
    if target is None:
        return
    raw = _text(target, source).strip().strip("\"'")
    if raw:
        edges.append({
            "source": file_id,
            "target": _make_id(raw),
            "relation": "imports",
            "module": raw,
        })


GRAPH_RULES: dict = {
    "python": LangGraphRules(
        container_types=frozenset({"class_definition"}),
        function_types=frozenset({"function_definition"}),
        import_types=frozenset({"import_statement", "import_from_statement"}),
        call_types=frozenset({"call"}),
        call_function_field="function",
        call_accessor_types=frozenset({"attribute"}),
        call_accessor_field="attribute",
        function_boundary_types=frozenset({"function_definition"}),
        import_handler=_handle_python_import,
        inheritance_handler=_handle_python_inheritance,
    ),
    "javascript": LangGraphRules(
        container_types=frozenset({"class_declaration"}),
        function_types=frozenset({"function_declaration", "method_definition", "generator_function_declaration"}),
        import_types=frozenset({"import_statement", "export_statement"}),
        declarator_types=frozenset({"variable_declarator", "public_field_definition", "field_definition"}),
        function_value_types=frozenset({"arrow_function", "function_expression", "function", "generator_function"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"member_expression"}),
        call_accessor_field="property",
        function_boundary_types=frozenset({"function_declaration", "method_definition", "arrow_function", "function_expression"}),
        import_handler=_handle_js_import,
        inheritance_handler=_handle_ts_inheritance,  # same class_heritage shape
    ),
    "typescript": LangGraphRules(
        container_types=frozenset({"class_declaration", "abstract_class_declaration",
                                   "interface_declaration", "namespace_declaration", "module"}),
        function_types=frozenset({"function_declaration", "method_definition", "abstract_method_signature"}),
        import_types=frozenset({"import_statement", "export_statement"}),
        declarator_types=frozenset({"variable_declarator", "public_field_definition", "field_definition"}),
        function_value_types=frozenset({"arrow_function", "function_expression", "function", "generator_function"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"member_expression"}),
        call_accessor_field="property",
        function_boundary_types=frozenset({"function_declaration", "method_definition", "arrow_function", "function_expression"}),
        import_handler=_handle_js_import,
        inheritance_handler=_handle_ts_inheritance,
    ),
    "tsx": LangGraphRules(
        container_types=frozenset({"class_declaration", "abstract_class_declaration",
                                   "interface_declaration", "namespace_declaration"}),
        function_types=frozenset({"function_declaration", "method_definition"}),
        import_types=frozenset({"import_statement", "export_statement"}),
        declarator_types=frozenset({"variable_declarator", "public_field_definition", "field_definition"}),
        function_value_types=frozenset({"arrow_function", "function_expression", "function", "generator_function"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"member_expression"}),
        call_accessor_field="property",
        function_boundary_types=frozenset({"function_declaration", "method_definition", "arrow_function", "function_expression"}),
        import_handler=_handle_js_import,
        inheritance_handler=_handle_ts_inheritance,
    ),
    "c_sharp": LangGraphRules(
        container_types=frozenset({
            "class_declaration", "interface_declaration", "struct_declaration",
            "record_declaration", "enum_declaration", "namespace_declaration",
            "file_scoped_namespace_declaration",
        }),
        function_types=frozenset({
            "method_declaration", "constructor_declaration", "destructor_declaration",
            "property_declaration", "indexer_declaration", "operator_declaration",
        }),
        import_types=frozenset({"using_directive"}),
        call_types=frozenset({"invocation_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"member_access_expression"}),
        call_accessor_field="name",
        function_boundary_types=frozenset({"method_declaration", "constructor_declaration", "local_function_statement"}),
        import_handler=_handle_csharp_import,
        inheritance_handler=_handle_csharp_inheritance,
    ),
    "java": LangGraphRules(
        container_types=frozenset({"class_declaration", "interface_declaration", "enum_declaration"}),
        function_types=frozenset({"method_declaration", "constructor_declaration"}),
        import_types=frozenset({"import_declaration"}),
        call_types=frozenset({"method_invocation"}),
        call_function_field="name",  # Java's method_invocation uses field "name" directly
        call_accessor_types=frozenset(),  # No accessor wrapping; "object" field is the receiver
        call_accessor_field="name",
        call_receiver_field="object",
        function_boundary_types=frozenset({"method_declaration", "constructor_declaration"}),
        import_handler=_handle_java_import,
        inheritance_handler=_handle_java_inheritance,
    ),
    "go": LangGraphRules(
        container_types=frozenset(),
        function_types=frozenset({"function_declaration", "method_declaration"}),
        import_types=frozenset({"import_declaration"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"selector_expression"}),
        call_accessor_field="field",
        function_boundary_types=frozenset({"function_declaration", "method_declaration", "func_literal"}),
        import_handler=_handle_go_import,
    ),
    "rust": LangGraphRules(
        container_types=frozenset({"impl_item", "mod_item", "trait_item"}),
        function_types=frozenset({"function_item"}),
        import_types=frozenset({"use_declaration"}),
        # Rust splits regular calls (`f()`) from method calls (`x.m()`) into
        # different node types. We accept both as call edges.
        call_types=frozenset({"call_expression", "method_call_expression"}),
        call_function_field="function",  # call_expression
        call_accessor_types=frozenset({"field_expression"}),
        call_accessor_field="field",
        function_boundary_types=frozenset({"function_item", "closure_expression"}),
        import_handler=_handle_rust_import,
        inheritance_handler=_handle_rust_inheritance,
    ),
    "c": LangGraphRules(
        container_types=frozenset(),
        function_types=frozenset({"function_definition"}),
        import_types=frozenset({"preproc_include"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"field_expression"}),
        call_accessor_field="field",
        function_boundary_types=frozenset({"function_definition"}),
        import_handler=_handle_c_include,
    ),
    "cpp": LangGraphRules(
        container_types=frozenset({"class_specifier", "struct_specifier", "namespace_definition"}),
        function_types=frozenset({"function_definition"}),
        import_types=frozenset({"preproc_include"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"field_expression"}),
        call_accessor_field="field",
        function_boundary_types=frozenset({"function_definition", "lambda_expression"}),
        import_handler=_handle_c_include,
        inheritance_handler=_handle_cpp_inheritance,
    ),
    "objc": LangGraphRules(
        container_types=frozenset({
            "class_interface", "class_implementation", "protocol_declaration",
        }),
        function_types=frozenset({"method_declaration", "method_definition"}),
        import_types=frozenset({"preproc_include"}),
        # `[obj msg:arg]` is a message_expression whose selector is the `method`
        # field (no accessor wrapper); plain C `f()` is a call_expression.
        call_types=frozenset({"message_expression", "call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"field_expression"}),
        call_accessor_field="field",
        direct_member_call_types=frozenset({"message_expression"}),
        direct_member_call_field="method",
        function_boundary_types=frozenset({
            "method_declaration", "method_definition", "function_definition",
        }),
        import_handler=_handle_c_include,
        inheritance_handler=_handle_objc_inheritance,
    ),
    "ruby": LangGraphRules(
        container_types=frozenset({"class", "module"}),
        function_types=frozenset({"method", "singleton_method"}),
        # Ruby `require` is a call, not a dedicated import node. We register
        # `call` so the walker emits the require edges via the handler, but
        # the handler is itself a no-op for non-require calls.
        import_types=frozenset({"call"}),
        call_types=frozenset({"call"}),
        call_function_field="method",
        call_accessor_types=frozenset(),
        call_accessor_field="method",
        function_boundary_types=frozenset({"method", "singleton_method"}),
        import_handler=_handle_ruby_require,
        inheritance_handler=_handle_ruby_inheritance,
    ),
    "php": LangGraphRules(
        container_types=frozenset({
            "class_declaration", "interface_declaration", "trait_declaration",
            "namespace_definition",
        }),
        function_types=frozenset({"method_declaration", "function_definition"}),
        import_types=frozenset({"namespace_use_declaration"}),
        # PHP splits regular `f()`, `$o->m()`, and `X::p()` into three node
        # types. function_call_expression has the regular `function` field;
        # the other two expose the method name directly via the `name`
        # field on the call node itself (no accessor wrapping).
        call_types=frozenset({
            "function_call_expression", "member_call_expression", "scoped_call_expression",
        }),
        call_function_field="function",
        direct_member_call_types=frozenset({"member_call_expression", "scoped_call_expression"}),
        direct_member_call_field="name",
        function_boundary_types=frozenset({"method_declaration", "function_definition"}),
        import_handler=_handle_php_use,
        inheritance_handler=_handle_php_inheritance,
    ),
    "kotlin": LangGraphRules(
        container_types=frozenset({"class_declaration", "object_declaration"}),
        function_types=frozenset({"function_declaration", "secondary_constructor"}),
        import_types=frozenset({"import"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"navigation_expression"}),
        call_accessor_field="name",
        function_boundary_types=frozenset({"function_declaration", "lambda_literal"}),
        import_handler=_handle_kotlin_import,
        inheritance_handler=_handle_kotlin_inheritance,
    ),
    "swift": LangGraphRules(
        container_types=frozenset({"class_declaration", "protocol_declaration"}),
        function_types=frozenset({
            "function_declaration", "init_declaration", "deinit_declaration",
            "protocol_function_declaration",
        }),
        import_types=frozenset({"import_declaration"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        call_accessor_types=frozenset({"navigation_expression"}),
        call_accessor_field="suffix",
        function_boundary_types=frozenset({"function_declaration", "init_declaration", "closure_expression"}),
        import_handler=_handle_swift_import,
        inheritance_handler=_handle_swift_inheritance,
    ),
    "scala": LangGraphRules(
        container_types=frozenset({"class_definition", "object_definition", "trait_definition"}),
        function_types=frozenset({"function_definition", "function_declaration"}),
        import_types=frozenset({"import_declaration"}),
        call_types=frozenset({"call_expression"}),
        call_function_field="function",
        # `a.speak()` → function: field_expression → field: identifier.
        call_accessor_types=frozenset({"field_expression"}),
        call_accessor_field="field",
        function_boundary_types=frozenset({"function_definition", "function_declaration"}),
        import_handler=_handle_scala_import,
        inheritance_handler=_handle_scala_inheritance,
    ),
    "lua": LangGraphRules(
        # No classes — function nodes + a call graph. `M.f(...)` resolves via
        # dot_index_expression's `field`; `t:m()` via method_index_expression
        # (last-child fallback). The callee field is `name`, not `function`.
        container_types=frozenset(),
        function_types=frozenset({"function_declaration"}),
        import_types=frozenset(),
        call_types=frozenset({"function_call"}),
        call_function_field="name",
        call_accessor_types=frozenset({"dot_index_expression", "method_index_expression"}),
        call_accessor_field="field",
        function_boundary_types=frozenset({"function_declaration"}),
    ),
    "bash": LangGraphRules(
        # Shell: function nodes + a call graph between defined functions. Every
        # `command` is a candidate call; only those resolving to a defined
        # function become edges (echo/ls/source/... are dropped at resolution).
        # The callee name is the `command_name`'s inner word (last-child fallback).
        container_types=frozenset(),
        function_types=frozenset({"function_definition"}),
        import_types=frozenset(),
        call_types=frozenset({"command"}),
        call_function_field="name",
        call_accessor_types=frozenset({"command_name"}),
        call_accessor_field="name",
        function_boundary_types=frozenset({"function_definition"}),
    ),
    "gdscript": LangGraphRules(
        # The script is a class as well (`script_class` in the chunker rules).
        container_types=frozenset({"class_definition"}),
        function_types=frozenset({"function_definition", "constructor_definition"}),
        import_types=frozenset({"call", "extends_statement"}),
        # `foo()` is a `call` whose callee is its first child (no field);
        # `obj.foo()` ends in an `attribute_call`, `.foo()` (Godot 3 super
        # call) is a `base_call`. Both name the method in their identifier.
        call_types=frozenset({"call", "attribute_call", "base_call"}),
        direct_member_call_types=frozenset({"attribute_call", "base_call"}),
        direct_member_call_field=None,
        # A lambda is anonymous: its calls count for the function around
        # it, as in Python.
        function_boundary_types=frozenset({
            "function_definition", "constructor_definition",
        }),
        import_handler=_handle_gdscript_import,
        inheritance_handler=_handle_gdscript_inheritance,
    ),
}


# Convenience: languages the graph layer can extract structurally. Anything
# not in this set is fed to the chunker only and contributes nothing to the
# graph (no error, just silently skipped).
GRAPH_LANGUAGES = frozenset(GRAPH_RULES.keys())


# ---------------------------------------------------------------------------
# Call resolution
# ---------------------------------------------------------------------------


def _extract_callee(call_node, rules: LangGraphRules, source: bytes) -> "Optional[tuple[str, bool]]":
    """Return `(callee_name, is_member)` or None when we can't identify a callee.

    `is_member` is True for `obj.foo()` style calls — the resolver gives
    these lower priority to avoid false positives across the codebase.
    """
    # Grammars where the call node itself exposes the method name as a
    # direct field (PHP member_call_expression / scoped_call_expression).
    # We treat these as member calls without descending into an accessor.
    if call_node.type in rules.direct_member_call_types:
        if rules.direct_member_call_field is None:
            name_node = next((c for c in call_node.children
                              if c.type == "identifier"), None)
        else:
            name_node = call_node.child_by_field_name(rules.direct_member_call_field)
        if name_node is not None:
            name = _text(name_node, source).strip()
            return (name, True) if name else None
        return None

    callee = call_node.child_by_field_name(rules.call_function_field)

    # Java is a special case: `method_invocation` exposes the method name
    # directly under field `name`, not under a nested "function" field.
    if callee is None and rules.call_function_field == "name":
        callee = call_node.child_by_field_name("name")

    # Kotlin and a few other grammars don't expose a `function` field at
    # all — the callee is just the first named child of the call node
    # (an identifier for direct calls, a navigation_expression for method
    # calls). Fall back to the first named child that looks like one of
    # those forms.
    if callee is None:
        for c in call_node.children:
            if not c.is_named:
                continue
            if c.type in ("identifier", "simple_identifier", "name") \
                    or c.type in rules.call_accessor_types:
                callee = c
                break
    if callee is None:
        return None

    # If the callee is itself an accessor node (`a.b`, `a::b`), the method
    # name lives inside it under `call_accessor_field`.
    if callee.type in rules.call_accessor_types:
        method = callee.child_by_field_name(rules.call_accessor_field)
        if method is not None:
            name = _text(method, source).strip()
            return (name, True) if name else None
        # Some grammars don't expose a field — fall back to the LAST named child.
        named_children = [c for c in callee.children if c.is_named]
        if named_children:
            name = _text(named_children[-1], source).strip()
            return (name, True) if name else None
        return None

    # `Add<Bullets>()`: a generic method called by its name.
    if callee.type == "generic_name":
        ident = next((c for c in callee.children if c.type == "identifier"), None)
        name = _text(ident, source).strip() if ident is not None else ""
        return (name, False) if name else None

    # Plain identifier — direct call `foo()`, unless the call node holds a
    # receiver of its own (Java `obj.foo()`).
    if callee.type in ("identifier", "simple_identifier", "name"):
        name = _text(callee, source).strip()
        member = bool(rules.call_receiver_field
                      and call_node.child_by_field_name(rules.call_receiver_field) is not None)
        return (name, member) if name else None

    # Fallback: try child_by_field_name("name") on the callee subtree.
    nm = callee.child_by_field_name("name")
    if nm is not None:
        name = _text(nm, source).strip()
        return (name, False) if name else None

    return None


def _local_function_names(fn_node, source: bytes) -> frozenset:
    """Names of the functions declared inside a function (closures, local
    functions, `const f = () => ...`), lowercased. A call to one of them is
    a call inside the caller, not to another definition of the same name
    elsewhere: `lift(...)` in `createInput` is its own `const lift`, not
    `lift` of another file."""
    names = set()
    stack = list(fn_node.children)
    while stack:
        n = stack.pop()
        if n.type in ("function_declaration", "generator_function_declaration",
                      "function_definition", "local_function_statement"):
            name = n.child_by_field_name("name")
            if name is not None:
                names.add(_text(name, source).lower())
        elif n.type == "variable_declarator":
            name, value = n.child_by_field_name("name"), n.child_by_field_name("value")
            if (name is not None and value is not None and name.type == "identifier"
                    and value.type in ("arrow_function", "function_expression", "function",
                                       "generator_function")):
                names.add(_text(name, source).lower())
        stack.extend(n.children)
    return frozenset(names)


_CS_TYPE_DECLS = ("class_declaration", "struct_declaration", "record_declaration",
                  "record_struct_declaration", "interface_declaration")
METHOD_LIKE_CS = frozenset({"method_declaration", "constructor_declaration", "property_declaration",
                            "local_function_statement", "operator_declaration", "indexer_declaration"})


def _cs_type_name(node, source: bytes) -> Optional[str]:
    """The simple name of a C# type: `List<int>` List, `Foo?` Foo, `A.B.C`
    C. None for `var`, built-in types, arrays and tuples, whose members are
    not the codebase's."""
    if node is None:
        return None
    t = node.type
    if t == "nullable_type":
        return _cs_type_name(node.named_children[0], source) if node.named_children else None
    if t == "identifier":
        return _text(node, source).strip() or None
    if t == "generic_name":
        ident = next((c for c in node.children if c.type == "identifier"), None)
        return _text(ident, source).strip() if ident is not None else None
    if t == "qualified_name":
        last = node.named_children[-1] if node.named_children else None
        return _cs_type_name(last, source)
    return None


def _cs_type_qualifier(node, source: bytes) -> Optional[str]:
    """What a C# type name is qualified with, as written: `Docking` of
    `Docking.IHost?`, `A.B` of `global::A.B.C<int>`. None for a bare name."""
    if node is not None and node.type == "nullable_type":
        node = node.named_children[0] if node.named_children else None
    q = node.child_by_field_name("qualifier") if node is not None and node.type == "qualified_name" else None
    if q is None:
        return None
    text = _text(q, source).split("::", 1)[-1]
    while "<" in text:
        bare = re.sub(r"<[^<>]*>", "", text)
        if bare == text:
            break
        text = bare
    return re.sub(r"\s+", "", text) or None


def _cs_written_type(node, source: bytes) -> Optional[str]:
    """A C# type's simple name with the qualifier it was written with:
    `Docking.IHost` names the IHost of a namespace the file reaches as
    `Docking`, which a bare `IHost` would not find."""
    tn = _cs_type_name(node, source)
    q = _cs_type_qualifier(node, source) if tn else None
    return f"{q}.{tn}" if q else tn


def _cs_tested(pattern):
    """The expression a C# pattern tests: `x is P`, `switch (x) { case P: }`,
    `x switch { P => .. }`. None for a pattern inside another one."""
    p = pattern.parent
    if p is None:
        return None
    if p.type == "is_pattern_expression":
        return p.child_by_field_name("expression")
    if p.type == "switch_section":
        s = p.parent.parent if p.parent is not None else None
        return s.child_by_field_name("value") if s is not None and s.type == "switch_statement" else None
    if p.type == "switch_expression_arm":
        s = p.parent
        return s.named_children[0] if s is not None and s.type == "switch_expression" and s.named_children else None
    return None


def _cs_declared_types(fn_node, source: bytes, members: dict) -> dict:
    """name -> type name for what a C# method body can name: the enclosing
    type's fields and properties (`members`), then the method's parameters,
    locals (`var x = new T()` included), foreach variables and patterns. A
    type keeps the qualifier it was written with (`Docking.IHost`)."""
    out = dict(members)
    tested = []
    stack = [fn_node]
    while stack:
        n = stack.pop()
        t = n.type
        if t == "parameter":
            name, typ = n.child_by_field_name("name"), n.child_by_field_name("type")
            tn = _cs_written_type(typ, source)
            if name is not None and tn:
                out[_text(name, source)] = tn
        elif t == "variable_declaration":
            typ = n.child_by_field_name("type")
            tn = _cs_written_type(typ, source)
            for d in n.named_children:
                if d.type != "variable_declarator":
                    continue
                name = d.child_by_field_name("name")
                found = tn
                if found is None:
                    made = next((c for c in d.named_children if c.type == "object_creation_expression"), None)
                    found = _cs_written_type(made.child_by_field_name("type"), source) if made is not None else None
                if found is None:
                    # `var place = PlaceOf(..)`: what a method of the type returns
                    made = next((c for c in d.named_children if c.type == "invocation_expression"), None)
                    found = members.get(f"{_cs_own_callee(made, source)}()") if made is not None else None
                if name is not None and found:
                    out[_text(name, source)] = found
        elif t == "foreach_statement":
            left, typ = n.child_by_field_name("left"), n.child_by_field_name("type")
            tn = _cs_written_type(typ, source)
            if left is not None and tn:
                out[_text(left, source)] = tn
        elif t in ("declaration_pattern", "recursive_pattern"):
            name, typ = n.child_by_field_name("name"), n.child_by_field_name("type")
            if name is not None and name.type == "identifier":
                tn = _cs_written_type(typ, source)
                expr = _cs_tested(n) if not tn else None
                if tn:
                    out[_text(name, source)] = tn
                elif expr is not None:
                    # `Panels is { } panels`, `host is var h`: the variable has the tested one's type
                    tested.append((_text(name, source), _text(expr, source).strip().removeprefix("this.")))
        stack.extend(n.children)
    for _ in range(2):                       # `a is { } b` then `b is { } c`
        for name, expr in tested:
            if expr in out:
                out[name] = out[expr]
    return out


def _cs_own_callee(call, source: bytes) -> Optional[str]:
    """The method a C# call names on its own type: `PlaceOf` of `PlaceOf(..)`,
    `this.PlaceOf(..)` and `PlaceOf<T>(..)`. None for a call on anything else."""
    fn = call.child_by_field_name("function")
    if fn is not None and fn.type == "member_access_expression":
        expr = fn.child_by_field_name("expression")
        if expr is None or _text(expr, source).strip() != "this":
            return None
        fn = fn.child_by_field_name("name")
    if fn is not None and fn.type in ("identifier", "generic_name"):
        return _cs_type_name(fn, source)
    return None


def _cs_type_params(node, source: bytes) -> set:
    """The type parameters a C# type or method declares: {T, TKey} of
    `Map<TKey, T>`."""
    plist = next((c for c in node.children if c.type == "type_parameter_list"), None)
    return {_text(n, source).strip() for c in (plist.named_children if plist is not None else ())
            for n in ([c.child_by_field_name("name")] if c.child_by_field_name("name") is not None
                      else [x for x in c.named_children if x.type == "identifier"][:1])}


def _cs_member_types(fn_node, source: bytes, cache: dict) -> dict:
    """Fields, properties and primary-constructor parameters of the type that
    encloses a C# method, by name; and what its methods return, as `Name()`
    (overloads that return different types are left out)."""
    p = fn_node.parent
    while p is not None and p.type not in _CS_TYPE_DECLS:
        p = p.parent
    if p is None:
        return {}
    if p.start_byte in cache:
        return cache[p.start_byte]
    out = {}
    for c in p.children:
        if c.type == "parameter_list":
            for prm in c.named_children:
                name, typ = prm.child_by_field_name("name"), prm.child_by_field_name("type")
                tn = _cs_written_type(typ, source)
                if name is not None and tn:
                    out[_text(name, source)] = tn
        elif c.type == "declaration_list":
            for m in c.named_children:
                if m.type == "property_declaration":
                    name, typ = m.child_by_field_name("name"), m.child_by_field_name("type")
                    tn = _cs_written_type(typ, source)
                    if name is not None and tn:
                        out[_text(name, source)] = tn
                elif m.type in ("field_declaration", "event_field_declaration"):
                    var = next((x for x in m.named_children if x.type == "variable_declaration"), None)
                    if var is None:
                        continue
                    tn = _cs_written_type(var.child_by_field_name("type"), source)
                    for d in var.named_children:
                        name = d.child_by_field_name("name") if d.type == "variable_declarator" else None
                        if name is not None and tn:
                            out[_text(name, source)] = tn
    # A method that returns a type parameter (`T Read<T>()`, or the `T` of a
    # generic type) gives its caller whatever it was asked for: no one type.
    own_params = _cs_type_params(p, source)
    returns = {}
    for c in p.children:
        for m in (c.named_children if c.type == "declaration_list" else ()):
            name = m.child_by_field_name("name") if m.type == "method_declaration" else None
            if name is not None:
                tn = _cs_written_type(m.child_by_field_name("returns"), source)
                returns.setdefault(_text(name, source), set()).add(
                    None if tn in own_params | _cs_type_params(m, source) else tn)
    for name, types in returns.items():
        if len(types) == 1 and None not in types:
            out[f"{name}()"] = next(iter(types))
    cache[p.start_byte] = out
    return out


def _cs_type_ref(source_id: str, type_node, kind: str, source: bytes, raw_calls: list, file_path: str) -> None:
    # `Foo[]`, `Foo*`, `ref Foo` name Foo.
    while type_node is not None and type_node.type in ("array_type", "pointer_type", "ref_type", "scoped_type"):
        type_node = type_node.child_by_field_name("type") or (type_node.named_children[0] if type_node.named_children else None)
    name = _cs_type_name(type_node, source)
    if name and kind == "attribute" and not name.endswith("Attribute"):
        name += "Attribute"          # `[Serializable]` is SerializableAttribute
    if name:
        rc = {"caller": source_id, "callee_name": name, "is_member": False, "file": file_path,
              "line": type_node.start_point[0] + 1, "recv": "typeref", "ref": kind}
        q = _cs_type_qualifier(type_node, source)
        if q:
            rc["qualifier"] = q              # `Docking.IHost`: the IHost the file reaches as Docking
        raw_calls.append(rc)


# Nodes whose `type` field is a type the code depends on: a local's declared
# type, a cast, a caught exception, an array element, a pattern, a tuple
# element, `default(T)`, `sizeof(T)`, a `where T : IFoo` constraint.
_CS_TYPED_NODES = {"variable_declaration": "local", "cast_expression": "cast", "catch_declaration": "catch",
                   "array_creation_expression": "new", "declaration_pattern": "pattern", "recursive_pattern": "pattern",
                   "default_expression": "typeof", "sizeof_expression": "typeof", "tuple_element": "local",
                   "type_parameter_constraint": "constraint"}


def _cs_type_refs(node, source_id: str, source: bytes, raw_calls: list, file_path: str,
                  declared: Optional[dict] = None, declared_kind: str = "local") -> None:
    """The types a C# body names in `new T()`, `typeof(T)`, generic
    arguments (`Add<Bullets>()`, `GetService<T>()`) and static member access
    (`Kind.Rain`, `JsonContext.Default`): the resolver turns them into
    `uses_type` edges, so a type registered or read by its name is not an
    orphan."""
    t = node.type
    if t == "member_access_expression":
        expr = node.child_by_field_name("expression")
        if expr is not None and expr.type == "identifier":
            name = _text(expr, source).strip()
            if name[:1].isupper() and name not in (declared or {}):
                _cs_type_ref(source_id, expr, "static", source, raw_calls, file_path)
        elif expr is not None and expr.type == "generic_name":
            # `Cache<T>.Instance`: a generic type's static member.
            _cs_type_ref(source_id, expr, "static", source, raw_calls, file_path)
    elif t == "object_creation_expression":
        _cs_type_ref(source_id, node.child_by_field_name("type"), "new", source, raw_calls, file_path)
    elif t == "typeof_expression":
        _cs_type_ref(source_id, node.child_by_field_name("type"), "typeof", source, raw_calls, file_path)
    elif t == "type_argument_list":
        for arg in node.named_children:
            _cs_type_ref(source_id, arg, "generic", source, raw_calls, file_path)
    elif t == "attribute":
        _cs_type_ref(source_id, node.child_by_field_name("name"), "attribute", source, raw_calls, file_path)
    elif t == "as_expression":
        _cs_type_ref(source_id, node.child_by_field_name("right"), "cast", source, raw_calls, file_path)
    elif t in _CS_TYPED_NODES:
        kind = declared_kind if t == "variable_declaration" else _CS_TYPED_NODES[t]
        _cs_type_ref(source_id, node.child_by_field_name("type"), kind, source, raw_calls, file_path)


def _cs_walk_type_refs(node, source_id: str, source: bytes, raw_calls: list, file_path: str,
                       declared: Optional[dict] = None, declared_kind: str = "local") -> None:
    """Every type reference in a C# subtree that no function body covers: a
    field with its initializer and attributes, a type's attributes, the
    generic arguments of its bases, its `where` constraints."""
    stack = [node]
    while stack:
        n = stack.pop()
        _cs_type_refs(n, source_id, source, raw_calls, file_path, declared, declared_kind)
        stack.extend(n.children)


def _cs_using_static_refs(root, file_id: str, source: bytes, raw_calls: list, file_path: str) -> None:
    """`using static Game.Look;` names the type Look of namespace Game: its
    members are called bare from then on, so without this the type looks
    unused. A reference from the file node, with the namespace written."""
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type == "using_directive":
            if any(not c.is_named and _text(c, source) == "static" for c in n.children):
                name = next((c for c in n.named_children if c.type in ("qualified_name", "identifier", "generic_name")), None)
                simple = _cs_type_name(name, source) if name is not None else None
                if simple:
                    full = _text(name, source).strip()
                    raw_calls.append({"caller": file_id, "callee_name": simple, "is_member": False, "file": file_path,
                                      "line": name.start_point[0] + 1, "recv": "typeref", "ref": "using",
                                      "qualifier": full.rsplit(".", 1)[0] if "." in full else None})
        elif n.type in ("compilation_unit", "namespace_declaration", "file_scoped_namespace_declaration", "declaration_list"):
            stack.extend(n.children)


def _cs_signature_refs(fn, source_id: str, source: bytes, raw_calls: list, file_path: str) -> None:
    """A C# method's parameter and return types: what it depends on."""
    ret = fn.child_by_field_name("returns")
    if ret is not None:
        _cs_type_ref(source_id, ret, "signature", source, raw_calls, file_path)
    plist = next((c for c in fn.children if c.type == "parameter_list"), None)
    for p in (plist.named_children if plist is not None else ()):
        if p.type == "parameter":
            _cs_type_ref(source_id, p.child_by_field_name("type"), "signature", source, raw_calls, file_path)


def _cs_member_refs(type_node, source_id: str, source: bytes, raw_calls: list, file_path: str) -> None:
    """A C# type's own references: its attributes, the generic arguments of
    its bases, its `where` constraints and primary-constructor parameters,
    its fields (type, generic arguments, initializer, attributes) and its
    property and event types. Methods and properties are function nodes and
    their bodies are walked on their own."""
    body = None
    for c in type_node.children:
        if c.type == "declaration_list":
            body = c
        elif c.type in ("attribute_list", "base_list", "type_parameter_constraints_clause", "parameter_list"):
            _cs_walk_type_refs(c, source_id, source, raw_calls, file_path)
    members = None
    for m in (body.named_children if body is not None else ()):
        if m.type in ("property_declaration", "event_declaration"):
            _cs_type_ref(source_id, m.child_by_field_name("type"), "member", source, raw_calls, file_path)
        elif m.type in ("field_declaration", "event_field_declaration"):
            # `Info.Count` in an initializer is a field, not a type named Info.
            members = members if members is not None else _cs_member_types(m, source, {})
            _cs_walk_type_refs(m, source_id, source, raw_calls, file_path, members, "member")


def _cs_receiver(call_node, source: bytes, declared: dict) -> tuple:
    """What a C# call is made on: ("self",) for `Foo()`, ("this",), ("base",),
    ("type", T) for a variable, field or property of a known type,
    ("static", T) for `Type.Foo()`, ("unknown",) otherwise."""
    callee = call_node.child_by_field_name("function")
    if callee is None or callee.type != "member_access_expression":
        return ("self",)
    expr = callee.child_by_field_name("expression")
    if expr is None:
        return ("unknown",)
    text = _text(expr, source).strip()
    if text in ("this", "base"):
        return (text,)
    if expr.type == "predefined_type":
        return ("static", text)              # `string.Join`: a type outside the codebase
    if expr.type == "identifier":
        if text in declared:
            return ("type", declared[text])
        return ("static", text) if text[:1].isupper() else ("unknown",)
    if expr.type == "member_access_expression":
        inner = expr.child_by_field_name("expression")
        name = expr.child_by_field_name("name")
        if inner is not None and name is not None and _text(inner, source).strip() == "this":
            n = _text(name, source).strip()
            if n in declared:
                return ("type", declared[n])
        # `Splines.SplineEditing.Edited()`: a qualified type, or a static
        # property (`Engine.Instance.Do()`); the resolver tries the type.
        if re.fullmatch(r"[A-Z]\w*(\.[A-Z]\w*)+", text) and text.split(".", 1)[0] not in declared:
            return ("chain", text)               # `ProbeFile.Crc32C`: Crc32C, qualified by ProbeFile
    if expr.type == "generic_name":
        return ("static", _cs_type_name(expr, source) or text)
    return ("unknown",)


# The node types where a function's path through the code forks, by the names
# tree-sitter grammars give them (one set for every language: the names are
# shared, `if_statement` in Python, JavaScript, C# and Java alike). Cyclomatic
# complexity is one more than their count, as lizard and the like reckon it.
BRANCH_TYPES = frozenset({
    "if_statement", "elif_clause", "if_expression", "if_let_expression", "else_if_clause", "if_clause",
    "for_statement", "for_in_statement", "foreach_statement", "enhanced_for_statement",
    "for_expression", "for_range_loop", "for_in_clause",
    "while_statement", "while_expression", "do_statement", "do_while_statement", "repeat_while_statement",
    "loop_expression",
    "case_clause", "switch_case", "switch_section", "case_statement", "match_arm", "when_entry",
    "expression_case", "type_case", "communication_case", "switch_expression_arm",
    "switch_block_statement_group", "switch_rule", "switch_entry",
    "catch_clause", "catch_block", "except_clause", "rescue",
    "conditional_expression", "ternary_expression", "guard_statement",
    "boolean_operator", "conjunction_expression", "disjunction_expression", "nil_coalescing_expression",
})
_SHORT_CIRCUIT = frozenset({"&&", "||", "and", "or", "??", "?:"})
# A case of a multi-way branch. Its default (`default`, `else`, `_`) is the
# path taken when no case is: no decision of its own.
_CASE_TYPES = frozenset({"case_statement", "switch_section", "switch_expression_arm", "match_arm", "when_entry",
                         "switch_entry", "switch_block_statement_group", "switch_rule"})
_DEFAULT_MARKS = frozenset({"default", "default_keyword", "else", "discard"})


def _is_default(case) -> bool:
    for c in case.children:
        if c.type in _DEFAULT_MARKS:
            return True
        if c.type in ("switch_label", "match_pattern") and c.children and c.children[0].type in ("default", "_"):
            return True
    return False


def _branches(body, own: set) -> int:
    """Where a function body forks: the branch nodes above, and each `&&`,
    `||`, `??` and `?:` of a binary expression. The default of a multi-way
    branch is no fork of its own, and a `do` counts as a loop only with its
    `while` (Swift's `do` is a block for `catch`). A function nested in it
    that is a node of its own (its span in `own`) counts for itself; one
    that is not (a Python inner function) is part of this one's paths."""
    n = 0
    stack = list(body.children)
    while stack:
        x = stack.pop()
        t = x.type
        if (x.start_byte, x.end_byte) in own:
            continue
        if t in BRANCH_TYPES:
            if t in _CASE_TYPES and _is_default(x):
                pass
            elif t == "do_statement" and not any(c.type == "while" for c in x.children):
                pass
            else:
                n += 1
        elif t == "binary_expression" and any(c.type in _SHORT_CIRCUIT for c in x.children):
            n += 1
        stack.extend(x.children)
    return n


def _walk_calls(node, caller_id: str, rules: LangGraphRules, source: bytes,
                local_index: dict, edges: list, raw_calls: list, file_path: str,
                local_names: frozenset = frozenset(), file_id: Optional[str] = None,
                cs_declared: Optional[dict] = None, cs_labels: Optional[dict] = None) -> None:
    """Walk a function body, emitting call edges (resolved or raw), and the
    file's imports written inside it. For C# (`cs_declared`, the names the
    body can see and their types) every call goes to the resolver with what
    it is made on, which decides by type, not by name."""
    for child in node.children:
        if cs_declared is not None:
            _cs_type_refs(child, caller_id, source, raw_calls, file_path, cs_declared)
        # An import inside a function (Python's lazy `from .x import y`, kept
        # out of module load for start-up time) is the file's import all the
        # same. The declaration walker never entered function bodies, so on
        # Lynx's own source 163 of its 219 project imports were missing.
        if file_id is not None and child.type in rules.import_types and rules.import_handler is not None:
            rules.import_handler(child, source, file_id, edges, file_path)
        # A function nested in this one (a closure, a callback, an arrow
        # function, a local function) is not a graph node: the declaration
        # walker does not enter function bodies. Its calls are this
        # function's calls. They used to be skipped as "handled at the top
        # level", which nothing did: on a 214k-line TypeScript game the
        # 358-line `createInput`, built of closures, kept 16 of its calls and
        # none to `pickActor`.
        if child.type in rules.call_types:
            extracted = _extract_callee(child, rules, source)
            if extracted is not None and not extracted[1] and extracted[0].lower() in local_names:
                extracted = None             # a function local to the caller
            if extracted is not None and cs_declared is not None:
                callee_name, is_member = extracted
                callee_name = callee_name.split("<", 1)[0].strip()
                recv = _cs_receiver(child, source, cs_declared)
                local = local_index.get(callee_name.lower()) if recv[0] in ("self", "this") else None
                same_type = (local is not None and local != caller_id and cs_labels is not None
                             and cs_labels.get(local, "").rsplit(".", 1)[0] == cs_labels.get(caller_id, "").rsplit(".", 1)[0])
                if same_type:
                    # `Foo()` on a method of the caller's own type, in this file.
                    edges.append({"source": caller_id, "target": local, "relation": "calls",
                                  "confidence": "extracted"})
                elif callee_name:
                    rc = {
                        "caller": caller_id,
                        "callee_name": callee_name,
                        "is_member": is_member,
                        "file": file_path,
                        "line": child.start_point[0] + 1,
                        "recv": recv[0],
                    }
                    if len(recv) > 1 and recv[1]:
                        q, _, simple = recv[1].rpartition(".") if recv[0] in ("type", "chain") else ("", "", recv[1])
                        rc["recv_type"] = simple
                        if q:
                            rc["recv_qualifier"] = q
                    raw_calls.append(rc)
                extracted = None
            if extracted is not None:
                callee_name, is_member = extracted
                callee_key = callee_name.lower()
                target_id = local_index.get(callee_key)
                if target_id is not None and target_id != caller_id:
                    # Resolved within this file, and not a self-reference.
                    edges.append({
                        "source": caller_id,
                        "target": target_id,
                        "relation": "calls",
                        "confidence": "extracted",
                    })
                elif target_id is None:
                    # Callee not defined in this file — defer to the cross-file
                    # resolver (it has the global symbol index + member caution).
                    raw_calls.append({
                        "caller": caller_id,
                        "callee_name": callee_name,
                        "is_member": is_member,
                        "file": file_path,
                        "line": child.start_point[0] + 1,
                    })
                # else: target_id == caller_id — a name-only self match. Drop it.
                #   Node ids are NOT signature-aware, so overloaded methods
                #   (Foo(a) and Foo(a, b)) collapse to a single id; a call from
                #   one overload to another then looks identical to recursion.
                #   A member self-match (obj.Foo() inside Foo) is also an outright
                #   wrong receiver. A self-loop `calls` edge is noise in every
                #   navigation view, so emit nothing rather than guess.
        # Recurse into the children — body / block / expression-statement etc.
        _walk_calls(child, caller_id, rules, source, local_index, edges, raw_calls, file_path,
                    local_names, file_id, cs_declared, cs_labels)


# ---------------------------------------------------------------------------
# Top-level walker
# ---------------------------------------------------------------------------


CSHARP_NAMESPACE_KINDS = frozenset({"namespace_declaration", "file_scoped_namespace_declaration"})


def _csharp_namespaces(nodes: list) -> None:
    """Give every C# type its namespace. A block namespace is in the type's
    label (`P.Q.Bar`); a file-scoped one (`namespace X.Y;`) is a sibling of
    the types that follow it, so their labels do not carry it."""
    spaces = [n for n in nodes if n.get("subkind") in CSHARP_NAMESPACE_KINDS]
    file_scoped = next((n["label"] for n in spaces if n["subkind"] == "file_scoped_namespace_declaration"), "")
    blocks = sorted((n["label"] for n in spaces if n["subkind"] == "namespace_declaration"), key=len, reverse=True)
    for n in nodes:
        if n.get("kind") != "class" or n.get("subkind") in CSHARP_NAMESPACE_KINDS:
            continue
        n["namespace"] = next((b for b in blocks if n["label"].startswith(b + ".")), "") or file_scoped


def _cs_method_facts(fn, source: bytes, extends: Optional[str] = None) -> dict:
    """`static`, and the type an extension method extends: the `this`
    parameter's type, or the type of its C# 14 `extension(T x)` block."""
    out = {}
    if any(c.type == "modifier" and _text(c, source) == "static" for c in fn.children):
        out["static"] = True
    if extends is None:
        plist = next((c for c in fn.children if c.type == "parameter_list"), None)
        first = next((p for p in (plist.named_children if plist is not None else ()) if p.type == "parameter"), None)
        if first is not None and any(c.type == "modifier" and _text(c, source) == "this" for c in first.children):
            extends = _cs_type_name(first.child_by_field_name("type"), source)
            # `Schedule<T>(this T job) where T : IJobFor`: it extends what its
            # constraints admit, not a type named T
            if extends and extends in _cs_type_params(fn, source):
                out["extends_generic"] = True
    if extends:
        out["extends"] = extends
    return out


# The characters an operator or a Ruby method name holds, as words in a
# function's id, which keeps only letters, digits and underscores otherwise:
# `operator==` and `operator+`, `A` and `~A`, `save` and `save!` are
# different functions. Overloads, the same name twice, stay one node.
_SYMBOL_WORDS = {"~": "tilde", "!": "bang", "?": "q", "=": "eq", "<": "lt", ">": "gt", "+": "plus", "-": "minus",
                 "*": "star", "/": "slash", "%": "mod", "&": "amp", "|": "pipe", "^": "caret", "[": "lbr",
                 "]": "rbr", "(": "lp", ")": "rp", ",": "comma"}


def _id_name(name: str) -> str:
    if name.startswith("<") and name.endswith(">"):  # <anonymous>: as before
        return name
    return "".join(f"_{_SYMBOL_WORDS[c]}_" if c in _SYMBOL_WORDS else c for c in name)


def _emit_function(fn, name: str, container_path: list, file_path: str, id_stem: str,
                   nodes: list, edges: list, local_index: dict, function_bodies: list,
                   extra: Optional[dict] = None) -> None:
    qualified = ".".join(container_path + [name]) if container_path else name
    node_id = _make_id(id_stem, ".".join(container_path + [_id_name(name)]))
    nodes.append({
        "id": node_id,
        "label": qualified,
        "kind": "function",
        "subkind": fn.type,
        "file": file_path,
        "start_line": fn.start_point[0] + 1,
        "end_line": fn.end_point[0] + 1,
        "lang_key": None,  # filled in by caller
        **(extra or {}),
    })
    local_index[name.lower()] = node_id
    # Also index the bare leaf (last segment) for member-call resolution.
    local_index.setdefault(name.split(".")[-1].lower(), node_id)
    # If we're inside a container, emit a contains edge.
    if container_path:
        parent_id = _make_id(id_stem, ".".join(container_path))
        edges.append({
            "source": parent_id,
            "target": node_id,
            "relation": "contains",
            "confidence": "extracted",
        })
    function_bodies.append((node_id, fn))


def _walk_declarations(node, rules: LangGraphRules, source: bytes, file_path: str,
                       file_id: str, id_stem: str, container_path: list,
                       nodes: list, edges: list, local_index: dict,
                       function_bodies: list, raw_inherits: list,
                       default_names: Optional[dict] = None) -> None:
    """First pass: collect class/function nodes, contains edges, imports,
    inheritance, and a list of (function_id, body_node) pairs for the call walker.
    `default_names` names declarations the grammar leaves unnamed, by node
    type (GDScript `func _init`).
    """
    default_names = default_names or {}
    # C#: the type declarations an ERROR node holds in pieces, put back together.
    kids = cs_recovery.children(node) if rules.import_handler is _handle_csharp_import else node.children
    for child in kids:
        if child.type in rules.import_types:
            if rules.import_handler is not None:
                rules.import_handler(child, source, file_id, edges, file_path)
            # Note: Ruby's `call` type is both an import_type AND a call_type.
            # We don't `continue` here — falling through lets the same node
            # also be considered as a call within a function body (it isn't
            # at the top level, but the recursive descent handles that).
        if child.type in rules.declarator_types:
            value = child.child_by_field_name("value")
            name_node = child.child_by_field_name("name") or child.child_by_field_name("property")
            if (value is not None and value.type in rules.function_value_types and name_node is not None
                    and name_node.type in ("identifier", "property_identifier", "private_property_identifier")):
                name = _text(name_node, source).strip()
                qualified = ".".join(container_path + [name]) if container_path else name
                node_id = _make_id(id_stem, qualified)
                nodes.append({
                    "id": node_id,
                    "label": qualified,
                    "kind": "function",
                    "subkind": value.type,
                    "file": file_path,
                    "start_line": child.start_point[0] + 1,
                    "end_line": child.end_point[0] + 1,
                    "lang_key": None,
                })
                local_index[name.lower()] = node_id
                if container_path:
                    edges.append({
                        "source": _make_id(id_stem, ".".join(container_path)),
                        "target": node_id,
                        "relation": "contains",
                        "confidence": "extracted",
                    })
                function_bodies.append((node_id, value))
                continue
        if child.type in rules.function_types:
            name = (_name_of(child, source) or default_names.get(child.type)
                    or "<anonymous>")
            if (child.type == "constructor_declaration" and name == "extension"
                    and rules.import_handler is _handle_csharp_import):
                # A C# 14 `extension(T x) { ... }` block parses as a
                # constructor named `extension`: its members are methods of
                # the enclosing type, not one long function (a 669-line
                # "method" in a 1.4M-line library).
                block = next((c for c in child.children if c.type == "block"), None)
                plist = next((c for c in child.children if c.type == "parameter_list"), None)
                first = next((p for p in (plist.named_children if plist is not None else ()) if p.type == "parameter"), None)
                extended = _cs_type_name(first.child_by_field_name("type"), source) if first is not None else None
                for member in (block.named_children if block is not None else ()):
                    if member.type == "local_function_statement":
                        _emit_function(member, _name_of(member, source) or "<anonymous>", container_path,
                                       file_path, id_stem, nodes, edges, local_index, function_bodies,
                                       _cs_method_facts(member, source, extended or ""))
                continue
            extra = _cs_method_facts(child, source) if rules.import_handler is _handle_csharp_import else None
            _emit_function(child, name, container_path, file_path, id_stem, nodes, edges,
                           local_index, function_bodies, extra)
            # Do NOT recurse into a function — its body is walked separately.
            continue
        if child.type in rules.container_types:
            cname = _name_of(child, source) or "<container>"
            qualified = ".".join(container_path + [cname]) if container_path else cname
            container_id = _make_id(id_stem, qualified)
            nodes.append({
                "id": container_id,
                "label": qualified,
                "kind": "class",
                "subkind": child.type,
                "file": file_path,
                "start_line": child.start_point[0] + 1,
                "end_line": child.end_point[0] + 1,
                "lang_key": None,
            })
            local_index[cname.lower()] = container_id
            # Inheritance: collect raw_inherits BEFORE recursing into the
            # container's body — the handler reads the same `child` node
            # for its base list / heritage clause.
            if rules.inheritance_handler is not None:
                rules.inheritance_handler(
                    child, source, container_id, file_path, raw_inherits,
                )
            # Recurse to find nested classes / methods.
            _walk_declarations(
                child, rules, source, file_path, file_id, id_stem,
                container_path + [cname], nodes, edges, local_index,
                function_bodies, raw_inherits, default_names,
            )
            continue
        # Generic recursion for wrapper nodes (decorated_definition,
        # modifiers, namespace bodies that don't appear in container_types,
        # etc.).
        _walk_declarations(
            child, rules, source, file_path, file_id, id_stem,
            container_path, nodes, edges, local_index, function_bodies,
            raw_inherits, default_names,
        )


def extract_file(abs_path: str, content: str) -> "Optional[dict]":
    """Extract graph data for a single file. Returns None if the file has
    no graph rules (markdown, shaders, JSON, etc.) — those files are still
    chunked for the RAG, they just don't contribute to the structural graph.

    Return shape:
        {
          "file_id":   "...",          # node ID for the file itself
          "file":      "/abs/path",
          "lang_key":  "python",
          "nodes":     [ {id, label, kind, subkind, file, start_line, end_line, lang_key}, ... ],
          "edges":     [ {source, target, relation, confidence, ...}, ... ],
          "raw_calls": [ {caller, callee_name, is_member, file, line}, ... ],
        }
    """
    parsed = parse_file(abs_path, content)
    if parsed is None:
        return None
    tree, lang_key, _chunk_rules = parsed
    if lang_key not in GRAPH_RULES:
        return None
    rules = GRAPH_RULES[lang_key]
    source = content.encode("utf-8")

    abs_path_norm = os.path.normpath(os.path.abspath(abs_path))
    stem = _file_stem(abs_path_norm)
    id_stem = _file_id_stem(abs_path_norm)
    file_id = _make_id(id_stem)

    nodes: list = []
    edges: list = []
    local_index: dict = {}
    function_bodies: list = []
    raw_inherits: list = []

    # The file is itself a graph node — gives us something to attach imports to.
    nodes.append({
        "id": file_id,
        "label": stem,
        "kind": "file",
        "subkind": "file",
        "file": abs_path_norm,
        "start_line": 1,
        "end_line": tree.root_node.end_point[0] + 1,
        "lang_key": lang_key,
    })

    # A language whose files are classes (GDScript): the script is a class
    # node, its top-level functions are its methods, and its `extends` is
    # its base. Named as the chunker names it, so both layers agree.
    script_path = script_class_path(tree.root_node, source, _chunk_rules, abs_path_norm)
    if script_path:
        script_id = _make_id(id_stem, script_path[0])
        nodes.append({
            "id": script_id,
            "label": script_path[0],
            "kind": "class",
            "subkind": "script",
            "file": abs_path_norm,
            "start_line": 1,
            "end_line": tree.root_node.end_point[0] + 1,
            "lang_key": lang_key,
        })
        # Declared `class_name BaseEnemy` in enemy_base.gd, the script is
        # still `enemy_base` to an `extends "res://.../enemy_base.gd"`.
        stem = Path(abs_path_norm).stem
        if stem and stem.lower() != script_path[0].lower():
            nodes[-1]["aliases"] = [stem]
        local_index[script_path[0].lower()] = script_id
        if rules.inheritance_handler is not None:
            rules.inheritance_handler(
                tree.root_node, source, script_id, abs_path_norm, raw_inherits,
            )

    _walk_declarations(
        tree.root_node, rules, source, abs_path_norm, file_id, id_stem,
        container_path=script_path, nodes=nodes, edges=edges,
        local_index=local_index, function_bodies=function_bodies,
        raw_inherits=raw_inherits,
        default_names=_chunk_rules.get("default_names"),
    )

    # Fill in lang_key on every node we created.
    for n in nodes:
        if n.get("lang_key") is None:
            n["lang_key"] = lang_key
    if lang_key == "c_sharp":
        _csharp_namespaces(nodes)

    # Second pass: walk every function body collecting call edges.
    raw_calls: list = []
    members_cache: dict = {}
    labels = {n["id"]: n["label"] for n in nodes} if lang_key == "c_sharp" else None
    by_id = {n["id"]: n for n in nodes}
    own = {(b.start_byte, b.end_byte) for _, b in function_bodies}
    for caller_id, body in function_bodies:
        if caller_id in by_id:
            by_id[caller_id]["branches"] = _branches(body, own)
        declared = None
        if lang_key == "c_sharp":
            declared = _cs_declared_types(body, source, _cs_member_types(body, source, members_cache))
            _cs_signature_refs(body, caller_id, source, raw_calls, abs_path_norm)
        _walk_calls(body, caller_id, rules, source, local_index, edges, raw_calls, abs_path_norm,
                    _local_function_names(body, source), file_id, declared, labels)
    if lang_key == "c_sharp":
        # Field and property types, from each type declaration to its node.
        by_line = {(n["start_line"], n["label"].rsplit(".", 1)[-1]): n["id"] for n in nodes
                   if n.get("kind") == "class" and n.get("subkind") not in CSHARP_NAMESPACE_KINDS}
        stack = [tree.root_node]
        while stack:
            n = stack.pop()
            if n.type in _CS_TYPE_DECLS:
                nid = by_line.get((n.start_point[0] + 1, _name_of(n, source) or ""))
                if nid:
                    _cs_member_refs(n, nid, source, raw_calls, abs_path_norm)
            if n.type not in METHOD_LIKE_CS:
                stack.extend(cs_recovery.children(n))
        _cs_using_static_refs(tree.root_node, file_id, source, raw_calls, abs_path_norm)

    # Every import the file tries, resolved or not, travels on its file node:
    # when another file appears or goes, the builder finds the files whose
    # imports could name it from these, and extracts them again.
    specs = sorted({tuple(e["spec"]) for e in edges if e.get("relation") == "_spec"})
    edges = [e for e in edges if e.get("relation") != "_spec"]
    if specs:
        nodes[0]["import_specs"] = [list(s) for s in specs]
    # How many bases each type names, resolved or not: a type that names
    # more than the graph links it to has one outside the code (dead_code).
    named: dict = {}
    for ri in raw_inherits:
        if ri["base_name"] != "object":
            named.setdefault(ri["child"], set()).add(ri["base_name"])
    for n in nodes:
        if n["id"] in named:
            n["bases"] = len(named[n["id"]])

    return {
        "file_id": file_id,
        "file": abs_path_norm,
        "lang_key": lang_key,
        "nodes": nodes,
        "edges": edges,
        "raw_calls": raw_calls,
        "raw_inherits": raw_inherits,
    }
