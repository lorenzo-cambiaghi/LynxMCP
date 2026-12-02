"""AST-aware chunking via tree-sitter, with SentenceSplitter fallback.

Goal: produce chunks aligned with the *structure* of the code — one chunk per
function / method / class — instead of arbitrary token windows that cut across
syntactic boundaries. Embeddings of structurally-coherent units score
meaningfully on similarity searches; embeddings of half-functions don't.

Public entry point: `chunk_file(abs_path, content) -> list[Chunk]`.
A `Chunk` is a small dict with `text` + metadata (symbol name, kind, line
range, language, chunker). The caller converts it into a LlamaIndex TextNode
in the indexing pipeline.

For unsupported file types (markdown, plain text, shader languages, etc.)
we fall back to the existing SentenceSplitter — same behavior as v0.2.

Bumping `CHUNKER_VERSION` invalidates all stored chunks across every source
(it's part of the drift / SHA-cache snapshot), forcing a clean rebuild on
next start. Do this whenever the chunker logic changes in a way that makes
existing chunks incompatible with new ones (boundaries shift, metadata
changes, etc.).
"""
from __future__ import annotations

import bisect
import os
import re
import threading
from pathlib import Path
from typing import Callable, Optional

import tree_sitter
import tree_sitter_bash as ts_bash
import tree_sitter_c as ts_c
import tree_sitter_c_sharp as ts_cs
import tree_sitter_cpp as ts_cpp
import tree_sitter_go as ts_go
import tree_sitter_java as ts_java
import tree_sitter_javascript as ts_js
import tree_sitter_kotlin as ts_kt
import tree_sitter_lua as ts_lua
import tree_sitter_objc as ts_objc
import tree_sitter_php as ts_php
import tree_sitter_python as ts_py
import tree_sitter_ruby as ts_rb
import tree_sitter_rust as ts_rs
import tree_sitter_scala as ts_scala
import tree_sitter_sql as ts_sql
import tree_sitter_swift as ts_sw
import tree_sitter_typescript as ts_ts

try:
    # Wheels exist for Windows x64, Linux x86_64 and macOS arm64 only, so
    # pyproject.toml installs it on those platforms. Elsewhere `.gd` files
    # are indexed as text, like any extension without a grammar.
    import tree_sitter_gdscript as ts_gd
except ImportError:
    ts_gd = None


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Bumping invalidates every cached chunk (existing indexes are flagged with a
# CRITICAL drift and the user is prompted to rebuild). Bump whenever the
# chunking logic changes the boundaries / metadata in a backwards-incompatible
# way.
CHUNKER_VERSION = 6
# History:
#   1 — SentenceSplitter only (pre-M3 era)
#   2 — tree-sitter + fallback, naive _extract_name (took first identifier)
#   3 — _extract_name now uses child_by_field_name("name") so C# method
#       declarations correctly report the method name (not the return type).
#   4 — added Ruby/PHP/Kotlin/Swift; exposed parse_file() helper so the new
#       graph layer can reuse the AST instead of re-parsing every file.
#   5 — a chunk starts at the doc comment above its declaration; a type gets
#       a skeleton chunk (doc, header, fields); the embedding text carries the
#       relative path and the symbol name instead of eight metadata lines.
#       An index of version 4 is re-chunked in place, file by file, and
#       answers throughout (see CodebaseRAG._load_file_hashes).
#   6 — in TypeScript and JavaScript, a function longer than the embedding
#       window gives the named functions declared in its body pieces of
#       their own (`createInput.pickActors`), see LONG_FUNCTION_CHARS; the
#       parts of a split piece carry their own lines instead of the whole
#       parent's span.
# NOTE: a new language (Bash/SQL/Scala/Lua and Objective-C in 1.6.0, GDScript
# later) does NOT bump this: chunks of the other languages are unchanged. The
# SHA cache records `grammar_extensions()`, so the files of an extension that
# gained (or lost) a grammar are re-chunked in place, and only those. A change
# to one language's chunks goes to LANGUAGE_REVISIONS, for the same reason.

# Soft cap on chunk size. Anything bigger gets split with SentenceSplitter so
# huge auto-generated methods don't produce a single 50k-token chunk. The
# embedding model does NOT read all of it (512 tokens, see below); pieces of
# 1,400 characters everywhere were measured and lost more than they gained
# (lynx-zombie-bench E18, E21), so the cap stays and long functions are
# handled by structure instead.
MAX_CHUNK_CHARS = 8000

# The embedding model reads the first 512 tokens of a piece: about 1,440
# characters of code (2.81 characters per token, measured with its own
# tokenizer on The Lost Storm). A function longer than that is unseen past
# that point by the dense half, and BM25 discounts it for its length; on that
# 214k-line game 41% of the indexed tokens were past the window. The named
# functions declared directly in such a function's body (`const pickActors =
# () => ...` in a 358-line `createInput`) get pieces of their own, named after
# both (`createInput.pickActors`); the outer piece keeps the rest, with one
# line standing for each of them. Shorter functions stay whole, as before.
LONG_FUNCTION_CHARS = 1440

# Defaults for the SentenceSplitter fallback (and for over-sized AST chunks).
FALLBACK_CHUNK_SIZE = 1024     # tokens
FALLBACK_CHUNK_OVERLAP = 100   # tokens


# ---------------------------------------------------------------------------
# Per-language rules
# ---------------------------------------------------------------------------
# For each language we declare:
#   - parser_factory: () → tree_sitter.Language
#   - container_types: AST node types we recurse INTO (class, namespace, ...)
#     The container itself does NOT become a chunk; its inner chunks do.
#   - chunk_types: AST node types we emit AS chunks (function, method, ...)
#     We do not recurse into a chunk node — a method inside a method (nested
#     functions in JS for example) becomes part of the outer chunk.
#   - name_node_types: ordered list of child node types to try when extracting
#     a symbol name from a container or chunk node.


def _ts_language(factory: Callable[[], object]) -> tree_sitter.Language:
    """Wrap a per-language module's `language()` call into a tree_sitter.Language."""
    return tree_sitter.Language(factory())



# Chunk types whose long bodies are searched for named inner functions (see
# LONG_FUNCTION_CHARS). Closures are how TypeScript and JavaScript structure a
# long function; other languages keep their long functions whole for now.
_JS_NESTED_PARENTS = frozenset({"function_declaration", "method_definition",
                                "generator_function_declaration"})
_JS_FUNCTION_VALUES = frozenset({"arrow_function", "function_expression", "function",
                                 "generator_function"})

_LANG_RULES: dict = {
    "c_sharp": {
        "parser_factory": lambda: _ts_language(ts_cs.language),
        "container_types": {
            "class_declaration",
            "interface_declaration",
            "struct_declaration",
            "record_declaration",
            "namespace_declaration",
            "file_scoped_namespace_declaration",
        },
        "chunk_types": {
            "method_declaration",
            "constructor_declaration",
            "destructor_declaration",
            "property_declaration",
            "indexer_declaration",
            "operator_declaration",
            "delegate_declaration",
            "event_declaration",
            "enum_declaration",
        },
        # `qualified_name` covers C# namespaces like `MyFramework.Damage`.
        "name_node_types": ["identifier", "type_identifier", "qualified_name"],
    },
    "python": {
        "parser_factory": lambda: _ts_language(ts_py.language),
        "container_types": {"class_definition"},
        "chunk_types": {"function_definition", "decorated_definition"},
        "name_node_types": ["identifier"],
    },
    "typescript": {
        "parser_factory": lambda: _ts_language(ts_ts.language_typescript),
        "nested_function_parents": _JS_NESTED_PARENTS,
        "container_types": {
            "class_declaration",
            "interface_declaration",
            "namespace_declaration",
            "module",
            "internal_module",
        },
        "chunk_types": {
            "function_declaration",
            "method_definition",
            "abstract_method_signature",
            "type_alias_declaration",
            "enum_declaration",
        },
        "name_node_types": ["identifier", "type_identifier", "property_identifier"],
    },
    "tsx": {
        "parser_factory": lambda: _ts_language(ts_ts.language_tsx),
        "nested_function_parents": _JS_NESTED_PARENTS,
        "container_types": {
            "class_declaration",
            "interface_declaration",
            "namespace_declaration",
        },
        "chunk_types": {
            "function_declaration",
            "method_definition",
            "type_alias_declaration",
            "enum_declaration",
        },
        "name_node_types": ["identifier", "type_identifier", "property_identifier"],
    },
    "javascript": {
        "parser_factory": lambda: _ts_language(ts_js.language),
        "nested_function_parents": _JS_NESTED_PARENTS,
        "container_types": {"class_declaration"},
        "chunk_types": {
            "function_declaration",
            "method_definition",
            "generator_function_declaration",
        },
        "name_node_types": ["identifier", "property_identifier"],
    },
    "cpp": {
        "parser_factory": lambda: _ts_language(ts_cpp.language),
        "container_types": {
            "class_specifier",
            "struct_specifier",
            "namespace_definition",
        },
        "chunk_types": {
            "function_definition",
            "template_declaration",
        },
        "name_node_types": ["identifier", "type_identifier", "field_identifier"],
    },
    "c": {
        "parser_factory": lambda: _ts_language(ts_c.language),
        "container_types": set(),  # C has no nesting that we care about
        "chunk_types": {
            "function_definition",
            "struct_specifier",
            "enum_specifier",
            "type_definition",
        },
        "name_node_types": ["identifier", "type_identifier", "field_identifier"],
    },
    "go": {
        "parser_factory": lambda: _ts_language(ts_go.language),
        "container_types": set(),
        "chunk_types": {
            "function_declaration",
            "method_declaration",
            "type_declaration",
        },
        "name_node_types": ["identifier", "type_identifier", "field_identifier"],
    },
    "rust": {
        "parser_factory": lambda: _ts_language(ts_rs.language),
        "container_types": {
            "impl_item",
            "mod_item",
            "trait_item",
        },
        "chunk_types": {
            "function_item",
            "struct_item",
            "enum_item",
            "type_item",
        },
        "name_node_types": ["identifier", "type_identifier", "field_identifier"],
    },
    "java": {
        "parser_factory": lambda: _ts_language(ts_java.language),
        "container_types": {
            "class_declaration",
            "interface_declaration",
            "enum_declaration",
        },
        "chunk_types": {
            "method_declaration",
            "constructor_declaration",
        },
        "name_node_types": ["identifier", "type_identifier"],
    },
    "ruby": {
        "parser_factory": lambda: _ts_language(ts_rb.language),
        # Class/module bodies are walked into; the wrapper class node is not a chunk.
        "container_types": {"class", "module"},
        # `method` is a regular instance method; `singleton_method` is `def self.foo`.
        "chunk_types": {"method", "singleton_method"},
        # Ruby uses `constant` for class/module names, `identifier` for methods.
        "name_node_types": ["identifier", "constant"],
    },
    "php": {
        # PHP's tree-sitter package exposes a separate parser for the embedded
        # variant (language_php_only handles pure-PHP files without the <?php
        # tag). We use language_php which handles the standard case where the
        # file starts with <?php.
        "parser_factory": lambda: _ts_language(ts_php.language_php),
        "container_types": {
            "class_declaration",
            "interface_declaration",
            "trait_declaration",
            # namespace_definition wraps the whole file in many real-world
            # codebases (Laravel/Symfony); without it everything would render
            # under the synthetic <header> and lose qualification context.
            "namespace_definition",
        },
        "chunk_types": {
            "method_declaration",
            "function_definition",
        },
        # PHP grammar uses `name` for identifiers in declarations.
        "name_node_types": ["name", "qualified_name"],
    },
    "kotlin": {
        "parser_factory": lambda: _ts_language(ts_kt.language),
        # Kotlin's grammar uses class_declaration for both `class` and
        # `interface` (distinguishable only by the first keyword child).
        # object_declaration handles `object Singleton { ... }`.
        "container_types": {"class_declaration", "object_declaration"},
        # Primary constructors are inline in the class header (no dedicated
        # node), so only secondary_constructor needs an explicit chunk type.
        "chunk_types": {"function_declaration", "secondary_constructor"},
        "name_node_types": ["identifier", "simple_identifier", "type_identifier"],
    },
    "swift": {
        "parser_factory": lambda: _ts_language(ts_sw.language),
        # Swift's grammar collapses class/struct/extension/enum into a single
        # class_declaration node type (distinguishable by the first keyword
        # child). protocol_declaration is separate.
        "container_types": {"class_declaration", "protocol_declaration"},
        # protocol_function_declaration is the signature-only form inside a
        # protocol body (no function_body child).
        "chunk_types": {
            "function_declaration",
            "init_declaration",
            "deinit_declaration",
            "protocol_function_declaration",
            "property_declaration",
        },
        "name_node_types": ["simple_identifier", "type_identifier", "identifier"],
    },
    "bash": {
        "parser_factory": lambda: _ts_language(ts_bash.language),
        # Shell has no classes/namespaces — only functions. Both `foo() { }`
        # and `function foo { }` parse to function_definition; the name is a
        # `word` child.
        "container_types": set(),
        "chunk_types": {"function_definition"},
        "name_node_types": ["word"],
    },
    "sql": {
        "parser_factory": lambda: _ts_language(ts_sql.language),
        # SQL has no nesting we chunk into; each DDL object is its own chunk.
        # The object name lives in an `object_reference` child (which wraps an
        # identifier). Dialect-specific bodies (e.g. plpgsql) may parse with
        # ERROR nodes — those regions just don't produce clean AST chunks.
        "container_types": set(),
        "chunk_types": {
            "create_function",
            "create_procedure",
            "create_view",
            "create_table",
            "create_trigger",
            "create_index",
        },
        "name_node_types": ["object_reference", "identifier"],
    },
    "scala": {
        "parser_factory": lambda: _ts_language(ts_scala.language),
        # object/class/trait are containers (recurse through their
        # template_body); def/val/var/type at any level become chunks.
        "container_types": {
            "object_definition",
            "class_definition",
            "trait_definition",
        },
        "chunk_types": {
            "function_definition",
            "function_declaration",
            "val_definition",
            "var_definition",
            "type_definition",
        },
        "name_node_types": ["identifier", "type_identifier"],
    },
    "lua": {
        "parser_factory": lambda: _ts_language(ts_lua.language),
        # Lua has no classes (tables are dynamic). Named functions — `function
        # f()`, `local function f()`, `function M.f()`, `function T:m()` — are
        # function_declaration; the name is an identifier, dot_index_expression
        # (M.f) or method_index_expression (T:m).
        "container_types": set(),
        "chunk_types": {"function_declaration"},
        "name_node_types": [
            "identifier",
            "dot_index_expression",
            "method_index_expression",
        ],
    },
    "objc": {
        "parser_factory": lambda: _ts_language(ts_objc.language),
        # @interface / @implementation / @protocol bodies are walked into. The
        # class name is the first `identifier` child; the superclass, when
        # present, sits under a `superclass` field so it is never mistaken for
        # the name. Methods inside become the chunks. (@implementation wraps
        # each method in an implementation_definition — reached by the generic
        # descent, so no special handling is needed.)
        "container_types": {
            "class_interface",
            "class_implementation",
            "protocol_declaration",
        },
        # method_declaration is the header signature (.h / @protocol);
        # method_definition is the implementation with a body (.m).
        "chunk_types": {
            "method_declaration",
            "method_definition",
        },
        "name_node_types": ["identifier"],
    },
}


def gdscript_script_class(root, source: bytes, abs_path: str) -> Optional[str]:
    """The class a GDScript file declares. A script is a class: its
    functions are methods, and `extends` at the top is its base. A script
    with `class_name Player` is the class `Player`; one without is known by
    its path in Godot, so it takes the file stem."""
    for child in root.children:
        if child.type == "class_name_statement":
            name = child.child_by_field_name("name")
            if name is not None and _node_text(source, name).strip():
                return _node_text(source, name).strip()
    return Path(abs_path).stem or None


if ts_gd is not None:
    _LANG_RULES["gdscript"] = {
        "parser_factory": lambda: _ts_language(ts_gd.language),
        # Inner classes (`class Foo extends Bar:`). The script itself is a
        # class too, named by `script_class` below.
        "container_types": {"class_definition"},
        "chunk_types": {
            "function_definition",
            "constructor_definition",
            "enum_definition",
        },
        "name_node_types": ["name"],
        # `func _init()` has no name field: `_init` is a keyword token.
        "default_names": {"constructor_definition": "_init"},
        # `@rpc` or `@warning_ignore(...)` on the line above a `func` is a
        # sibling node in this grammar, not part of the function.
        "prelude_types": frozenset({"annotation"}),
        "script_class": gdscript_script_class,
    }


# Map file extensions to language keys above.
_EXT_TO_LANG: dict = {
    ".cs":   "c_sharp",
    ".py":   "python",
    ".ts":   "typescript",
    ".tsx":  "tsx",
    ".js":   "javascript",
    ".jsx":  "javascript",
    ".mjs":  "javascript",
    ".cpp":  "cpp",
    ".cxx":  "cpp",
    ".cc":   "cpp",
    ".hpp":  "cpp",
    ".hxx":  "cpp",
    ".c":    "c",
    ".h":    "c",
    ".go":   "go",
    ".rs":   "rust",
    ".java": "java",
    ".rb":    "ruby",
    ".php":   "php",
    ".kt":    "kotlin",
    ".kts":   "kotlin",
    ".swift": "swift",
    ".sh":    "bash",
    ".bash":  "bash",
    ".sql":   "sql",
    ".scala": "scala",
    ".sc":    "scala",
    ".lua":   "lua",
    ".m":     "objc",   # Objective-C implementation (.mm ObjC++ handled too)
    ".mm":    "objc",
    # NOTE: `.h` is shared by C / C++ / Objective-C. It stays mapped to C in
    # this table; `language_for_path` upgrades it to objc when the file content
    # carries Objective-C markers (see `_looks_like_objc`).
}
if "gdscript" in _LANG_RULES:
    _EXT_TO_LANG[".gd"] = "gdscript"


def grammar_extensions() -> list:
    """Extensions this install parses with a grammar; the rest go to the text
    splitter. The SHA cache records the list, so a file whose extension
    gains or loses a grammar is re-chunked even though its content did not
    change (see CodebaseRAG._load_file_hashes)."""
    return sorted(set(_EXT_TO_LANG) | SFC_EXTENSIONS)


# When the chunks of one language change and the others' do not, the language
# gets a revision here instead of a new CHUNKER_VERSION, which would re-chunk
# every file of every source. The SHA cache records it beside the extension
# (`.cpp@2`), so only that language's files are re-chunked in place.
#   c, cpp 2 — a function is named by its declarators (`A.f`, `operator==`,
#              a template by what it declares) instead of its return type or
#              "<anonymous>".
LANGUAGE_REVISIONS = {"c": 2, "cpp": 2}


def chunk_revision(ext: str) -> str:
    """"@<revision>" for an extension whose language has one, else ""."""
    rev = LANGUAGE_REVISIONS.get(_EXT_TO_LANG.get(ext.lower(), ""))
    return f"@{rev}" if rev else ""


# Lazy parser cache: one Parser per language and thread, built on first use,
# then reused. Per thread because a tree-sitter parser holds the state of the
# parse it is in: the indexer, the graph and the hooks of the server (which
# parse a file as an old commit left it) parse in threads of their own.
_PARSERS = threading.local()


def _get_parser(lang_key: str) -> tree_sitter.Parser:
    cache = getattr(_PARSERS, "cache", None)
    if cache is None:
        cache = _PARSERS.cache = {}
    if lang_key not in cache:
        rules = _LANG_RULES[lang_key]
        cache[lang_key] = tree_sitter.Parser(rules["parser_factory"]())
    return cache[lang_key]


def _looks_like_objc(content: str) -> bool:
    """Cheap structural test to disambiguate a `.h` header. Objective-C
    interfaces / protocols use `@interface`, `@protocol` or `@implementation`,
    which never appear in plain C or C++ headers."""
    return (
        "@interface" in content
        or "@protocol" in content
        or "@implementation" in content
    )


def language_for_path(abs_path: str, content: Optional[str] = None) -> Optional[str]:
    """Return the language key for this path, or None if no AST parser available.

    `.h` is shared by C, C++ and Objective-C. When `content` is supplied and
    carries Objective-C markers, the header is routed to the objc grammar;
    otherwise `.h` stays mapped to C as before. A Vue, Svelte or Astro
    component is read by the grammar of its script (see `sfc_mask`).
    """
    suffix = Path(abs_path).suffix.lower()
    if suffix == ".h" and content is not None and _looks_like_objc(content):
        return "objc"
    if suffix in SFC_EXTENSIONS:
        return _sfc_language(suffix, content)
    return _EXT_TO_LANG.get(suffix)


# Single-file components: their code is the <script> blocks (and the
# `---` front matter of an Astro page); the template and the styles are no
# code. `sfc_mask` turns every byte outside the script to a space, line
# breaks kept, so the TS/JS grammar parses the script where it stands and
# every line and byte offset is the file's own.
SFC_EXTENSIONS = frozenset({".vue", ".svelte", ".astro"})
# A script block ends at the first `</script>`, even one written in a string
# of the script: the components' compilers read it as HTML raw text too.
_SFC_OPEN = re.compile(rb"<!--|<script\b[^>]*>", re.I)
_SFC_CLOSE = re.compile(rb"</script\s*>", re.I)
_SFC_FRONT = re.compile(rb"\A(?:\xef\xbb\xbf)?(\s*---[ \t]*\r?\n)(.*?)(\r?\n---[ \t]*(?:\r?\n|\Z))", re.S)
_SFC_LANG = re.compile(r"<script\b[^>]*\blang\s*=\s*[\"'](ts|typescript|tsx)[\"']", re.I)


def _sfc_language(suffix: str, content: Optional[str]) -> str:
    if suffix == ".astro":
        return "typescript"  # Astro's front matter is TypeScript
    m = _SFC_LANG.search(content or "")
    if not m:
        return "javascript"
    return "tsx" if m.group(1).lower() == "tsx" else "typescript"


def sfc_mask(abs_path: str, data: bytes) -> bytes:
    """The bytes of a file as its grammar should read them: for a Vue,
    Svelte or Astro component, its script blocks where they stand and
    spaces elsewhere (same length, same line breaks); any other file as it
    is."""
    suffix = Path(abs_path).suffix.lower()
    if suffix not in SFC_EXTENSIONS:
        return data
    keep, pos = [], 0
    if suffix == ".astro":
        front = _SFC_FRONT.match(data)
        if front:
            keep.append(front.span(2))
            pos = front.end()  # a `<script>` in a string of the front matter opens nothing
    while True:
        m = _SFC_OPEN.search(data, pos)
        if m is None:
            break
        if m.group(0) == b"<!--":
            end = data.find(b"-->", m.end())  # a commented-out block is no code
            if end < 0:
                break
            pos = end + 3
            continue
        c = _SFC_CLOSE.search(data, m.end())
        if c is None:
            break
        keep.append((m.end(), c.start()))
        pos = c.end()
    masked = bytearray(data.translate(_SFC_BLANK))
    for a, b in keep:
        masked[a:b] = data[a:b]
    return bytes(masked)


_SFC_BLANK = bytes(b if b in (10, 13) else 32 for b in range(256))


# ---------------------------------------------------------------------------
# AST walking
# ---------------------------------------------------------------------------


def _node_text(source: bytes, node) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


# C and C++ give a function's name inside its declarators, not in a `name`
# field: `int *A::f(int x)` is a pointer declarator around a function
# declarator around `A::f`. The chunks, the graph (graph/extractor.py) and the
# findings (findings.py) all name a function through these.
_DECLARATOR_WRAPPERS = frozenset({"pointer_declarator", "reference_declarator", "parenthesized_declarator",
                                  "attributed_declarator"})


def declarator_parts(d) -> tuple:
    """(the node a C or C++ declarator names, the function declarator
    nearest to it), through pointers, references, parentheses and attributes:
    `int (*f(int x))(double)` names f, and its own parameters are (int x).
    A conversion operator (`operator bool() const`) is a name of its own."""
    fn = None
    while d is not None and d.type != "operator_cast":
        if d.type == "function_declarator":
            fn = d
        inner = d.child_by_field_name("declarator")
        if inner is None and d.type in _DECLARATOR_WRAPPERS:
            # `& f`, `( f )`, `f [[gnu::unused]]`: the declarator, not an attribute
            inner = next((c for c in reversed(d.named_children) if c.type != "attribute_declaration"), None)
        if inner is None:
            break
        d = inner
    return d, fn


def _cast_name(n) -> str:
    """`operator int*() const` -> "operator int*": the text before its
    parameter list, so `operator int()` and `operator int*()` differ."""
    a = n.child_by_field_name("declarator")
    while a is not None and a.type != "abstract_function_declarator":
        a = a.child_by_field_name("declarator") or (a.named_children[-1] if a.named_children else None)
    text = n.text[:(a.start_byte if a is not None else n.end_byte) - n.start_byte].decode("utf-8", "replace")
    return re.sub(r"\s*([*&])\s*", r"\1", re.sub(r"\s+", " ", text)).strip()


def _scoped_name(n) -> str:
    if n.type == "qualified_identifier":
        scope, name = n.child_by_field_name("scope"), n.child_by_field_name("name")
        if scope is not None and scope.type == "template_type":
            scope = scope.child_by_field_name("name") or scope
        head = scope.text.decode("utf-8", "replace") if scope is not None else ""  # `::f`: no scope
        tail = _scoped_name(name) if name is not None else ""
        return f"{head}.{tail}" if head and tail else tail or head
    if n.type == "template_function" and n.child_by_field_name("name") is not None:
        return _scoped_name(n.child_by_field_name("name"))
    if n.type == "operator_cast":
        return _cast_name(n)
    text = n.text.decode("utf-8", "replace")
    return re.sub(r"\s+", "", text) if n.type in ("operator_name", "destructor_name") else text


def declared_name(d) -> str:
    """The name a C or C++ declarator gives, with the class or namespace a
    definition outside its class writes: `int *A::f(int)` -> "A.f",
    `Box<T>::m` -> "Box.m", `A::~A` -> "A.~A", `operator ==` -> "operator==",
    `operator int*() const` -> "operator int*"."""
    node, _fn = declarator_parts(d)
    return _scoped_name(node) if node is not None else ""


# What a C++ template declaration holds besides the thing it declares.
_TEMPLATE_PARTS = frozenset({"template_parameter_list", "requires_clause", "comment"})


def _extract_name(node, name_node_types: list) -> Optional[str]:
    """Find the symbol name for a node.

    Strategy:
      1. Try `node.child_by_field_name("name")` — works for most tree-sitter
         grammars where the declaration explicitly tags its name field.
         CRITICAL for C# `method_declaration`, which has two `identifier`
         children (return type AND name); without this we'd pick the return
         type and label every method by its return type instead of its name.
      2. C and C++: a function by its declarators (`int *A::f(int)` is
         "A.f", not "<anonymous>"), a template by what it declares.
      3. Fall back to the first immediate child whose type is in
         `name_node_types` — for grammars without a `name` field or for
         odd cases where the field is absent (e.g. anonymous functions).
    """
    named = node.child_by_field_name("name")
    if named is not None:
        try:
            return named.text.decode("utf-8", errors="replace")
        except Exception:
            pass

    if node.type == "template_declaration":
        inner = next((c for c in reversed(node.named_children) if c.type not in _TEMPLATE_PARTS), None)
        if inner is None:
            return None
        if inner.child_by_field_name("declarator") is not None:  # a function, a variable
            return declared_name(inner.child_by_field_name("declarator")) or None
        return _extract_name(inner, name_node_types)
    if node.type == "function_definition" and node.child_by_field_name("declarator") is not None:
        got = declared_name(node.child_by_field_name("declarator"))
        if got:
            return got

    for child in node.children:
        if child.type in name_node_types:
            try:
                return child.text.decode("utf-8", errors="replace")
            except Exception:
                return None
    return None


def _is_comment(node) -> bool:
    """Comment node types differ per grammar: `comment`, `line_comment`,
    `block_comment`, `multiline_comment`, ..."""
    return node.type == "comment" or node.type.endswith("_comment")


# Nodes that wrap a declaration without being one, so the comment above them
# documents the declaration inside: `/** doc */ export function f() {}`.
_DECLARATION_WRAPPERS = frozenset({"export_statement", "ambient_declaration"})

# Containers that group code without describing it: no skeleton chunk.
_NAMESPACE_TYPES = frozenset({
    "namespace_declaration", "file_scoped_namespace_declaration",
    "namespace_definition", "module", "internal_module", "mod_item",
})


def _last_row(node) -> int:
    """The last row a node really occupies. A Rust `///` line comment ends at
    column 0 of the next row, which would otherwise read as no gap at all."""
    row, col = node.end_point
    return row - 1 if col == 0 and row > node.start_point[0] else row


def _leading_comment_start(node, prelude: frozenset = frozenset()) -> tuple:
    """(start_byte, start_row) of `node` widened to the comment block right
    above it: `///` XML docs, `/** */` Javadoc and JSDoc, Go and Rust `//`,
    GDScript `##`.

    Tree-sitter puts those comments next to the declaration, not inside it,
    so slicing the node alone drops the one natural-language description the
    code has. The block stops at a blank line, so a file banner or an
    unrelated note further up stays out, and at a comment that trails the
    previous statement on its own row (`int x; // count`).

    `prelude` lists node types that belong to the declaration below them
    though the grammar makes them siblings: a GDScript annotation on its own
    line (`@rpc` above `func`), with the doc comment above it.
    """
    anchor = node
    while (anchor.prev_named_sibling is None and anchor.parent is not None
           and anchor.parent.type in _DECLARATION_WRAPPERS):
        anchor = anchor.parent
    start_byte, start_row = node.start_byte, node.start_point[0]
    top_row = anchor.start_point[0]
    prev = anchor.prev_sibling
    while prev is not None and (_is_comment(prev) or prev.type in prelude):
        if _last_row(prev) < top_row - 1:
            break                               # a blank line in between
        before = prev.prev_sibling
        if (before is not None and not _is_comment(before)
                and before.type not in prelude
                and _last_row(before) >= prev.start_point[0]):
            break                               # trails the previous statement
        start_byte, start_row = prev.start_byte, prev.start_point[0]
        top_row = start_row
        prev = before
    return start_byte, start_row


def _is_attached_prelude(node, rules: dict) -> bool:
    """True for a prelude node (see `_leading_comment_start`) that the
    declaration below it takes into its chunk, so the header or the type
    skeleton must not repeat it."""
    prelude = rules.get("prelude_types", frozenset())
    if node.type not in prelude:
        return False
    declarations = rules["chunk_types"] | rules["container_types"]
    current, following = node, node.next_sibling
    while following is not None and following.start_point[0] <= _last_row(current) + 1:
        if following.type in declarations:
            return True
        if not (_is_comment(following) or following.type in prelude):
            return False
        current, following = following, following.next_sibling
    return False


def _type_skeleton(node, source: bytes, rules: dict, start_byte: int) -> str:
    """What a type says about itself, without its members' bodies: the doc
    comment above it, the declaration up to the body, the class docstring
    and the fields. Members that become chunks of their own are left out,
    so nothing is indexed twice.

    Empty when the declaration carries nothing beyond its header (a bare
    `namespace Foo {`): such a chunk would add noise, not meaning.
    """
    if node.type in _NAMESPACE_TYPES:
        return ""
    skip = rules["chunk_types"] | rules["container_types"]
    body = node.child_by_field_name("body")
    if body is None:
        named = [c for c in node.children if c.is_named]
        body = named[-1] if named else None
    if body is None or body.type in skip or body.start_byte <= node.start_byte:
        return ""
    members = []
    for child in body.children:
        if (not child.is_named or _is_comment(child) or child.type in skip
                or _is_attached_prelude(child, rules)):
            continue
        # A wrapper holding a member that is chunked on its own
        # (`export function`, a decorated method) is that member.
        if any(c.type in skip for c in child.children if c.is_named):
            continue
        text = _node_text(source, child).strip()
        if text:
            members.append(text)
    has_doc = start_byte < node.start_byte
    if not members and not has_doc:
        return ""
    header = source[start_byte:body.start_byte].decode("utf-8", errors="replace").rstrip()
    if _node_text(source, body).startswith("{"):
        header += " {"
    return "\n".join([header] + ["    " + m for m in members])


def _nested_functions(node, name_node_types: list) -> list:
    """The named functions declared directly in a function's body, as
    (name, declaration node): `function f() {}` and `const f = () => {}` /
    `const f = function () {}`. One level down only: a function inside
    those stays in its parent's piece."""
    body = node.child_by_field_name("body")
    if body is None:
        return []
    found = []
    for stmt in body.named_children:
        if stmt.type in ("function_declaration", "generator_function_declaration"):
            name = _extract_name(stmt, name_node_types)
            if name:
                found.append((name, stmt))
        elif stmt.type in ("lexical_declaration", "variable_declaration"):
            declarators = [c for c in stmt.named_children if c.type == "variable_declarator"]
            for decl in declarators:
                value = decl.child_by_field_name("value")
                name_node = decl.child_by_field_name("name")
                if value is None or name_node is None or value.type not in _JS_FUNCTION_VALUES:
                    continue
                if name_node.type != "identifier":
                    continue
                name = name_node.text.decode("utf-8", errors="replace")
                found.append((name, stmt if len(declarators) == 1 else decl))
    return found


def _outer_with_nested_folded(source: bytes, start: int, end: int, nested: list) -> tuple:
    """The outer function's text with each nested function reduced to its
    first line, so its body is indexed once, in its own piece; and, for each
    line of that text, the 1-based line of the file it starts on (folding
    removes lines, so the parts it is later split into cannot count them)."""
    newlines = [i for i in range(start, end) if source[i] == 10]

    def row_of(byte):                    # 0-based file row of a byte
        return start_row + bisect.bisect_left(newlines, byte)

    start_row = source.count(b"\n", 0, start)
    parts, cursor, line_map = [], start, [start_row + 1]

    def keep(a, b):
        parts.append(source[a:b])
        for nl_at in newlines[bisect.bisect_left(newlines, a):bisect.bisect_left(newlines, b)]:
            line_map.append(row_of(nl_at) + 2)

    for _name, decl in sorted(nested, key=lambda item: item[1].start_byte):
        first_line_end = source.find(b"\n", decl.start_byte, decl.end_byte)
        if first_line_end == -1:
            continue                     # a one-line function stays as it is
        keep(cursor, first_line_end)
        parts.append(b" ...")
        cursor = decl.end_byte
    keep(cursor, end)
    return b"".join(parts).decode("utf-8", errors="replace"), line_map


def _walk(node, source: bytes, rules: dict, container_path: list) -> list:
    """Recursively walk `node`, returning a list of chunk dicts.

    The traversal rules:
      - When we hit a chunk_types node: emit it as a chunk (do NOT recurse
        into it — nested chunks would over-fragment things like JS closures),
        together with the doc comment right above it.
      - When we hit a container_types node: recurse into it, prefixing the
        container's name to nested chunk names, and emit the container's
        skeleton (doc comment, declaration, fields) as a chunk of its own.
      - Anything else: keep walking down (covers wrapper nodes like
        decorated_definition, modifiers, etc.).
    """
    chunks = []
    container_types = rules["container_types"]
    chunk_types = rules["chunk_types"]
    name_node_types = rules["name_node_types"]
    default_names = rules.get("default_names", {})
    prelude = rules.get("prelude_types", frozenset())

    for child in node.children:
        if not child.is_named:
            # Keywords and punctuation. Ruby's `class` keyword has the same
            # type as the class node and used to come out as a chunk.
            continue
        if child.type in chunk_types:
            name = (_extract_name(child, name_node_types)
                    or default_names.get(child.type) or "<anonymous>")
            full_name = ".".join(container_path + [name]) if container_path else name
            start_byte, start_row = _leading_comment_start(child, prelude)
            text = source[start_byte:child.end_byte].decode("utf-8", errors="replace")
            nested, line_map = [], None
            if (child.type in rules.get("nested_function_parents", ())
                    and len(text) > LONG_FUNCTION_CHARS):
                nested = _nested_functions(child, name_node_types)
            if nested:
                text, line_map = _outer_with_nested_folded(source, start_byte, child.end_byte, nested)
            chunks.append({
                "text": text,
                "symbol_name": full_name,
                "symbol_kind": child.type,
                "start_line": start_row + 1,
                "end_line": child.end_point[0] + 1,
                **({"line_map": line_map} if line_map else {}),
            })
            for inner_name, decl in nested:
                chunks.append({
                    "text": _node_text(source, decl),
                    "symbol_name": f"{full_name}.{inner_name}",
                    "symbol_kind": "nested_function",
                    "start_line": decl.start_point[0] + 1,
                    "end_line": decl.end_point[0] + 1,
                })
        elif child.type in container_types:
            container_name = _extract_name(child, name_node_types) or "<container>"
            qualified = ".".join(container_path + [container_name])
            start_byte, start_row = _leading_comment_start(child, prelude)
            inner = _walk(child, source, rules, container_path + [container_name])
            if inner:
                skeleton = _type_skeleton(child, source, rules, start_byte)
                if skeleton:
                    chunks.append({
                        "text": skeleton,
                        "symbol_name": qualified,
                        "symbol_kind": child.type,
                        "start_line": start_row + 1,
                        "end_line": child.end_point[0] + 1,
                    })
                chunks.extend(inner)
            else:
                # Empty / abstract container with no chunkable members — emit
                # the container itself so its declaration isn't lost.
                chunks.append({
                    "text": source[start_byte:child.end_byte].decode("utf-8", errors="replace"),
                    "symbol_name": qualified,
                    "symbol_kind": child.type,
                    "start_line": start_row + 1,
                    "end_line": child.end_point[0] + 1,
                })
        else:
            # Generic descent for wrappers like `decorated_definition`, which
            # in Python wraps a function_definition we want to capture.
            chunks.extend(_walk(child, source, rules, container_path))
    return chunks


def _collect_header_text(root, source: bytes, rules: dict) -> str:
    """Concatenate top-level statements that aren't chunk-emitting or
    container-traversing nodes (imports, using statements, top-level vars).

    Treated as one synthetic "module header" chunk — gives us a single place
    to look up imports / `using` clauses, which are essential context for
    interpreting any method we retrieve from the file later.
    """
    skip = rules["container_types"] | rules["chunk_types"]
    parts = []
    for child in root.children:
        if child.type in skip:
            continue
        # Skip comments — they're attached to whatever they precede in our
        # rendering, no need to make them a standalone chunk.
        if _is_comment(child) or _is_attached_prelude(child, rules):
            continue
        # `export class K {...}` is the class, which has chunks of its own;
        # copying it here put every exported TypeScript class in the header.
        if child.type in _DECLARATION_WRAPPERS and any(
                c.type in skip for c in child.children if c.is_named):
            continue
        text = _node_text(source, child).strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Public entry point + fallback
# ---------------------------------------------------------------------------


def _split_oversized(chunk: dict, max_chars: int) -> list:
    """If a chunk is bigger than max_chars, split it with SentenceSplitter.

    Each sub-chunk inherits the parent's metadata but its symbol_name gets a
    `#partN` suffix so they're distinguishable in retrieval results.
    """
    if len(chunk["text"]) <= max_chars:
        return [chunk]
    from llama_index.core.node_parser import SentenceSplitter
    splitter = SentenceSplitter(
        chunk_size=max_chars // 4,
        chunk_overlap=FALLBACK_CHUNK_OVERLAP,
    )
    pieces = splitter.split_text(chunk["text"])
    base_name = chunk.get("symbol_name") or "<chunk>"
    return [
        {
            **chunk,
            "text": piece,
            "symbol_name": f"{base_name}#part{i + 1}",
            **span,
        }
        for i, (piece, span) in enumerate(zip(pieces, _part_spans(chunk, pieces)))
    ]


def _part_spans(chunk: dict, pieces: list) -> list:
    """Each part's own first and last line. Parts used to repeat the whole
    parent's span (the three parts of a 358-line function all said 94-451),
    so a hit on one sent the reader to all of it. A part is found in the
    parent text by its opening; one that is not (the splitter rewrote its
    whitespace) keeps the parent's span."""
    text, first = chunk["text"], chunk.get("start_line", 1)
    line_map = chunk.get("line_map")
    spans, cursor = [], 0
    for piece in pieces:
        probe = piece.strip()[:80]
        at = text.find(probe, cursor) if probe else -1
        if at == -1:
            spans.append({})
            continue
        row = text.count("\n", 0, at)
        last = row + piece.strip().count("\n")
        if line_map:
            spans.append({"start_line": line_map[min(row, len(line_map) - 1)],
                          "end_line": line_map[min(last, len(line_map) - 1)]})
        else:
            spans.append({"start_line": first + row, "end_line": first + last})
        cursor = at + 1
    return spans


def _fallback_chunks(abs_path: str, content: str) -> list:
    """Chunk using llama-index's SentenceSplitter — for file types without a
    tree-sitter grammar (markdown, txt, shader languages, JSON, etc.)."""
    from llama_index.core.node_parser import SentenceSplitter
    splitter = SentenceSplitter(
        chunk_size=FALLBACK_CHUNK_SIZE,
        chunk_overlap=FALLBACK_CHUNK_OVERLAP,
    )
    pieces = splitter.split_text(content)
    out = []
    line_cursor = 1
    for i, text in enumerate(pieces):
        line_count = text.count("\n")
        out.append({
            "text": text,
            "symbol_name": f"<chunk{i + 1}>",
            "symbol_kind": "text_window",
            "start_line": line_cursor,
            "end_line": line_cursor + line_count,
        })
        line_cursor += line_count
    return out


def parse_file(abs_path: str, content: str) -> "Optional[tuple]":
    """Parse `content` with the tree-sitter grammar matching `abs_path`.

    Returns a tuple `(tree, lang_key, rules)` on success, or `None` if:
      - the file extension has no registered grammar, OR
      - tree-sitter raises during parse (rare; the grammar is usually
        resilient to syntax errors but pathological inputs still crash).

    This exists as a public helper so callers that need both the chunks AND
    the AST (e.g. the graph layer) can avoid parsing the file twice.
    `chunk_file` uses it internally for exactly that reason.
    """
    lang_key = language_for_path(abs_path, content)
    if lang_key is None:
        return None
    parser = _get_parser(lang_key)
    rules = _LANG_RULES[lang_key]
    try:
        # A component's template and styles read as blanks: the offsets stay
        # the file's, so callers take their text from `content` as usual.
        tree = parser.parse(sfc_mask(abs_path, content.encode("utf-8")))
    except Exception:
        return None
    return tree, lang_key, rules


def script_class_path(root, source: bytes, rules: dict, abs_path: str) -> list:
    """The container every top-level symbol of the file sits in: `[name]`
    for a language whose files are classes (GDScript), `[]` elsewhere. The
    graph layer uses it too, so chunk names and graph labels agree."""
    hook = rules.get("script_class")
    name = hook(root, source, abs_path) if hook is not None else None
    return [name] if name else []


def chunk_file(abs_path: str, content: str) -> list:
    """Chunk one file. Returns a list of chunk dicts ready to embed.

    Each chunk has:
      text         — the chunk content
      symbol_name  — fully-qualified name (e.g. "MyClass.handleClick")
      symbol_kind  — AST node type ("method_declaration", ...) or "text_window"
      start_line   — 1-based inclusive
      end_line     — 1-based inclusive
      language     — language key ("c_sharp", "python", ...) or "text"
      chunker      — "tree_sitter" or "sentence_splitter"
      file_path    — propagated from caller (set in this function)
      file_name    — propagated from caller (set in this function)

    Pipeline:
      1. Try tree-sitter for the file's extension.
      2. If unsupported, fall back to SentenceSplitter (current v0.2 behavior).
      3. Split any oversized chunks with SentenceSplitter so no single chunk
         exceeds MAX_CHUNK_CHARS.
      4. Annotate every chunk with file_path / file_name / language / chunker.
    """
    abs_path_norm = os.path.normpath(os.path.abspath(abs_path))
    file_name = os.path.basename(abs_path_norm)

    parsed = parse_file(abs_path, content)
    if parsed is None:
        # Either the extension has no grammar OR parse blew up. In both cases
        # we fall back; the language tag preserves the original extension
        # mapping when we know it (so search filters by language still work).
        chunks = _fallback_chunks(abs_path, content)
        lang_for_meta = language_for_path(abs_path, content) or "text"
        for c in chunks:
            c["language"] = lang_for_meta
            c["chunker"] = "sentence_splitter"
            c["file_path"] = abs_path_norm
            c["file_name"] = file_name
        return chunks

    tree, lang_key, rules = parsed
    source = content.encode("utf-8")
    chunks = _walk(tree.root_node, source, rules,
                   container_path=script_class_path(tree.root_node, source, rules, abs_path))

    # Header chunk: imports / using / top-level statements.
    header_text = _collect_header_text(tree.root_node, source, rules)
    if header_text:
        chunks.insert(0, {
            "text": header_text,
            "symbol_name": "<header>",
            "symbol_kind": "module_header",
            "start_line": 1,
            "end_line": header_text.count("\n") + 1,
        })

    # If tree-sitter found nothing chunkable (very small or unusual file),
    # treat the whole file as one chunk via the fallback.
    if not chunks:
        chunks = _fallback_chunks(abs_path, content)
        for c in chunks:
            c["language"] = lang_key
            c["chunker"] = "sentence_splitter"
            c["file_path"] = abs_path_norm
            c["file_name"] = file_name
        return chunks

    # Split oversized AST chunks.
    sized = []
    for c in chunks:
        sized.extend(_split_oversized(c, MAX_CHUNK_CHARS))

    for c in sized:
        c.pop("line_map", None)          # bookkeeping for the split, not metadata
        c["language"] = lang_key
        c["chunker"] = "tree_sitter"
        c["file_path"] = abs_path_norm
        c["file_name"] = file_name

    return sized
