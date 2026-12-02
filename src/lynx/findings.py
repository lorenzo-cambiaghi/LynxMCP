"""Findings: what makes a function, a type or a file harder to change, or
slower than it has to be, read from the syntax tree without running it.

Structure: a long function, many parameters, deep nesting, a large file, a
class with many methods, an exception caught and dropped, a block repeated
in another place, files that depend on each other in a circle. Speed: a
regex built, a query sent, a file read or JSON parsed inside a loop; a
blocking call inside an async function; and in games, what Unity's Update
or Godot's _process does every frame: scene lookups, allocations, LINQ,
loads.

Each finding has an id made of its rule, its file, its symbol and what it
found, not its line, so it survives edits above it and graph rebuilds. A
person marks one acknowledged, false positive or resolved, and the mark
stays with the id. The facts of each file are kept by the file's hash, so
a second scan parses only what changed.

These are heuristics. health checks each rule on the repository's own fix
commits against the same number of its largest files, and says when a
rule does no better than size alone.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from .file_kinds import SECONDARY_SUFFIXES, is_test_path

# Bump when what a file's facts hold changes: cached facts of another
# version are computed again.
VERSION = 4

SEVERITY = {"high": 3, "medium": 2, "low": 1}
STATUSES = ("open", "acknowledged", "false_positive", "resolved")

LONG_FUNCTION = (100, 250)     # lines: medium, high
MANY_PARAMETERS = (6, 9)       # low, medium
DEEP_NESTING = (4, 6)          # levels: medium, high
LARGE_FILE = (1000, 2500)      # lines: medium, high
GOD_CLASS = (30, 60)           # methods: medium, high
# Repeated blocks: shingles of K significant lines, winnowed over windows of
# W shingles, find every repeat of K + W - 1 = 10 significant lines or more.
DUP_K, DUP_W = 6, 5
DUP_MIN_LINES = 10
DUP_MAX_PLACES = 20            # a block in more places is boilerplate or generated

LOOP_TYPES = frozenset({
    "for_statement", "for_in_statement", "foreach_statement", "enhanced_for_statement", "for_expression",
    "for_range_loop", "while_statement", "while_expression", "do_statement", "do_while_statement",
    "loop_expression", "repeat_while_statement", "repeat_statement",
    "while", "until", "for",  # Ruby: its keywords are its node kinds
})
NEST_TYPES = LOOP_TYPES | frozenset({
    "if_statement", "if_expression", "if_let_expression", "switch_statement", "switch_expression",
    "match_expression", "match_statement", "try_statement", "expression_switch_statement",
    "type_switch_statement", "select_statement", "when_expression", "guard_statement",
    "try_expression", "if", "unless", "case", "case_match", "begin",
})
_REPEATING_HEADER = frozenset({"while_statement", "while_expression", "do_statement", "do_while_statement",
                               "repeat_while_statement", "repeat_statement", "while", "until"})
_IF_TYPES = frozenset({"if_statement", "if_expression", "if_let_expression"})
_ELSE_TYPES = frozenset({"else_clause", "elif_clause", "else_if_clause"})
CATCH_TYPES = frozenset({"catch_clause", "except_clause", "catch_block", "rescue"})
# Catches whose body is not a node of its own when it is empty: Swift's
# `catch { }`, Ruby's `rescue` with nothing after it.
_BARE_CATCHES = frozenset({"catch_block", "rescue"})
# Where a function keeps its body when the grammar gives it no `body` field.
_BODY_TYPES = frozenset({"function_body", "compound_statement", "block", "body_statement", "statements"})
_BLOCK_TYPES = frozenset({"block", "statement_block", "compound_statement", "body"})
_EMPTY_STATEMENTS = frozenset({"pass_statement", "empty_statement"})

LANG_GROUP = {"python": "py", "c_sharp": "cs", "javascript": "js", "typescript": "js", "tsx": "js",
              "java": "jvm", "kotlin": "jvm", "scala": "jvm", "go": "go", "rust": "rs", "cpp": "cpp", "c": "cpp",
              "gdscript": "gd"}

# rule -> {language group: pattern}; the finding names what matched.
LOOP_RULES = {
    "regex_in_loop": {
        "py": r"\bre\.compile\s*\(", "cs": r"\bnew\s+Regex\s*\(", "js": r"\bnew\s+RegExp\s*\(",
        "jvm": r"\bPattern\.compile\s*\(", "go": r"\bregexp\.(?:Must)?Compile(?:POSIX)?\s*\(",
        "rs": r"\bRegex::new\s*\(", "cpp": r"\bstd::regex\b",
    },
    "query_in_loop": {
        "py": r"\b(?:cursor|cur|conn|connection|session|db)\.(?:execute|executemany|query)\s*\("
              r"|\.objects\.(?:get|filter)\s*\(",
        "cs": r"\.(?:ExecuteReader|ExecuteNonQuery|ExecuteScalar|SaveChanges)(?:Async)?\s*\(",
        "jvm": r"\.(?:executeQuery|executeUpdate)\s*\(",
        "go": r"\b(?:db|tx|conn)\.(?:Query|QueryRow|Exec)(?:Context)?\s*\(",
        "js": r"\b(?:db|pool|client|knex|connection|conn)\.(?:query|execute)\s*\(",
    },
    "json_in_loop": {
        "py": r"\bjson\.loads?\s*\(",
        "cs": r"\b(?:JsonConvert\.DeserializeObject|JsonSerializer\.Deserialize|JObject\.Parse|JsonUtility\.FromJson)\b",
        "js": r"\bJSON\.parse\s*\(", "go": r"\bjson\.Unmarshal\s*\(", "jvm": r"\.readValue\s*\(",
    },
    "io_in_loop": {
        "py": r"\bopen\s*\(|\.read_text\s*\(|\.write_text\s*\(|\.read_bytes\s*\(",
        "cs": r"\bFile\.(?:ReadAll\w*|WriteAll\w*|AppendAll\w*|Open\w*)\s*\(",
        "js": r"\bfs\.\w+Sync\s*\(", "jvm": r"\bFiles\.(?:read|write)\w*\s*\(",
        "go": r"\bos\.(?:Open|ReadFile|WriteFile|Create)\s*\(",
    },
}
ASYNC_RULES = {
    "py": r"\btime\.sleep\s*\(|\brequests\.(?:get|post|put|delete|patch|head|request)\s*\("
          r"|\bsubprocess\.(?:run|call|check_call|check_output)\s*\(|\burlopen\s*\(",
    "cs": r"\.Result\b|\.Wait\s*\(\s*\)|\.GetAwaiter\s*\(\s*\)\s*\.GetResult\s*\(|\bThread\.Sleep\s*\(",
    "js": r"\bfs\.\w+Sync\s*\(|\b(?:execSync|spawnSync|execFileSync)\s*\(",
    "rs": r"\bthread::sleep\s*\(",
}
# What each blocking call has as its awaited form.
ASYNC_INSTEAD = (("time.sleep", "await asyncio.sleep"), ("requests.", "an async client (httpx.AsyncClient)"),
                 ("subprocess.", "asyncio.create_subprocess_exec"), ("urlopen", "an async client"),
                 (".Result", "await"), (".Wait", "await"), ("GetResult", "await"),
                 ("Thread.Sleep", "await Task.Delay"), ("Sync", "the fs.promises form"),
                 ("thread::sleep", "tokio::time::sleep"))
FRAME_METHODS = {"cs": frozenset({"Update", "LateUpdate", "FixedUpdate", "OnGUI", "_Process", "_PhysicsProcess"}),
                 "gd": frozenset({"_process", "_physics_process"})}
FRAME_RULES = {
    "lookup_per_frame": {
        "cs": r"\bGetComponents?(?:InChildren|InParent)?\s*(?:<[^>()]*>)?\s*\(|\bGameObject\.Find\w*\s*\("
              r"|\bFind(?:Object|Objects|FirstObject|AnyObject)\w*\s*(?:<[^>()]*>)?\s*\(|\bFindWithTag\s*\("
              r"|\bFindGameObjectsWithTag\s*\(|\bGetNode\s*(?:<[^>()]*>)?\s*\(|\bFindChild\s*\(",
        "gd": r"\bget_node\s*\(|\$\w*|\bfind_child\s*\(|\bget_nodes_in_group\s*\(",
    },
    "alloc_per_frame": {
        "cs": r"\bnew\s+(?:List|Dictionary|HashSet|Queue|Stack|LinkedList|SortedList|SortedDictionary)\s*<"
              r"|\bnew\s+[A-Za-z_][\w.]*\s*\[\s*[^\]\s]",
    },
    "linq_per_frame": {
        "cs": r"\.(?:Where|Select|SelectMany|OrderBy|OrderByDescending|ThenBy|GroupBy|ToList|ToArray|ToDictionary"
              r"|Distinct|Any|All|Count|First|FirstOrDefault|Last|LastOrDefault|Sum|Min|Max|Average)\s*\(",
    },
    "load_per_frame": {
        "cs": r"\bResources\.Load\w*\s*(?:<[^>()]*>)?\s*\(|\b(?:GD|ResourceLoader)\.Load\s*(?:<[^>()]*>)?\s*\(",
        "gd": r"(?<![\w.])load\s*\(",
    },
}
RULE_SEVERITY = {
    "regex_in_loop": "medium", "query_in_loop": "high", "json_in_loop": "low", "io_in_loop": "low",
    "blocking_in_async": "high", "lookup_per_frame": "medium", "alloc_per_frame": "medium",
    "linq_per_frame": "medium", "load_per_frame": "high", "swallowed_exception": "medium",
}

# rule -> (name, first step, gain). {sym} is the symbol, {alt} the awaited form.
RULES = {
    "long_function": ("long function",
                      "Split {sym} at its blocks: each block that computes one thing becomes a function named for it.",
                      "each piece is read, tested and changed on its own"),
    "many_parameters": ("many parameters",
                        "Group the parameters of {sym} that travel together into one type.",
                        "callers stop passing values in the wrong order, and a new one is a change to the type"),
    "deep_nesting": ("deep nesting",
                     "Return early for the edge cases of {sym} and move the innermost block into a function.",
                     "fewer paths to hold in mind at once"),
    "large_file": ("large file",
                   "Move the types or functions of {sym} that change for different reasons into files of their own.",
                   "smaller diffs and fewer merge conflicts"),
    "god_class": ("class with many methods",
                  "Group the methods of {sym} by the fields they use; a group sharing no field with the rest "
                  "is a class of its own.",
                  "each part changes without the others"),
    "swallowed_exception": ("exception swallowed",
                            "Log the error or let it propagate; if it is expected, catch that exception "
                            "alone and say why in a comment.",
                            "a failure shows where it happens, not later"),
    "duplicated_block": ("repeated block",
                         "Extract the block into one function and call it from both places.",
                         "a fix lands once"),
    "file_cycle": ("files in a circle",
                   "Break the weakest link of the circle: move what it uses, or invert it with an interface.",
                   "the files can be read, built and tested in order"),
    "regex_in_loop": ("regex built in a loop", "Build the pattern once, outside the loop.",
                      "one compile instead of one per pass"),
    "query_in_loop": ("query in a loop", "Fetch the rows for every item in one query before the loop.",
                      "one round trip instead of one per item"),
    "json_in_loop": ("JSON parsed in a loop", "Parse once outside the loop when the input is the same each pass.",
                     "one parse instead of one per pass"),
    "io_in_loop": ("file access in a loop", "Read or write once outside the loop, or in one batch.",
                   "one file access instead of one per pass"),
    "blocking_in_async": ("blocking call in async code", "Use {alt} instead.",
                          "the thread serves other work while it waits"),
    "lookup_per_frame": ("lookup every frame",
                         "Look it up once (Awake or Start in Unity, _ready in Godot) and keep it in a field.",
                         "no search of the scene every frame"),
    "alloc_per_frame": ("allocation every frame", "Allocate it once and reuse it, cleared each frame.",
                        "no garbage collection spikes from per-frame garbage"),
    "linq_per_frame": ("LINQ every frame", "Replace it with a loop over a reused collection.",
                       "no enumerator and closure garbage every frame"),
    "load_per_frame": ("load every frame", "Load it once (a field set in Awake, or preload in Godot).",
                       "no resource lookup every frame"),
}

_COMPILED: dict = {}


def _rx(pattern: str):
    got = _COMPILED.get(pattern)
    if got is None:
        got = _COMPILED[pattern] = re.compile(pattern)
    return got


def finding_id(rule: str, path: str, symbol: str = "", key: str = "") -> str:
    return hashlib.sha1(f"{rule}|{path}|{symbol}|{key}".encode("utf-8")).hexdigest()[:10]


# ----------------------------------------------------------------------
# facts of one file, from its syntax tree
# ----------------------------------------------------------------------

# Bytes that stay as they are when a comment or a string is blanked.
_BLANK = bytes(b if b in (10, 13) else 32 for b in range(256))
_QUERIES: dict = {}


def _query(lang_key: str, language, groups: dict):
    """One query per language that captures, in one pass of the tree in C,
    the nodes the facts are made of: functions, classes, the nodes that
    nest, catches, comments and strings. Only kinds the grammar has go in."""
    from tree_sitter import Query, QueryError
    got = _QUERIES.get(lang_key)
    if got is not None:
        return got
    kinds = set()
    for i in range(language.node_kind_count):
        if language.node_kind_is_named(i) and language.node_kind_is_visible(i):
            k = language.node_kind_for_id(i)
            if k and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", k):
                kinds.add(k)
    wanted = {"fn": set(groups["fn"]) & kinds, "cls": set(groups["cls"]) & kinds, "nest": NEST_TYPES & kinds,
              "catch": CATCH_TYPES & kinds, "comment": {k for k in kinds if "comment" in k},
              "str": {k for k in kinds if "string" in k or k == "template_literal"}}

    def build(w):
        return Query(language, "\n".join("[" + " ".join(f"({k})" for k in sorted(v)) + f"] @{name}"
                                         for name, v in w.items() if v))
    try:
        got = build(wanted)
    except QueryError:
        # A kind the query language refuses (an alias, a supertype): leave it out.
        ok = {}
        for name, v in wanted.items():
            keep = set()
            for k in v:
                try:
                    Query(language, f"({k}) @x")
                    keep.add(k)
                except QueryError:
                    pass
            ok[name] = keep
        got = build(ok)
    _QUERIES[lang_key] = got
    return got


def _captures(query, root) -> dict:
    from tree_sitter import QueryCursor
    return QueryCursor(query).captures(root)


def _blank_ranges(src: bytes, comments: list, strings: list) -> bytes:
    """The source with comments and string literals turned to spaces (line
    breaks kept), so a pattern never matches inside them; the code inside an
    interpolated string stays."""
    ranges = [(n.start_byte, n.end_byte) for n in comments]
    for n in strings:
        start = n.start_byte
        for c in n.children:
            if "interpolation" in c.type or "substitution" in c.type:
                ranges.append((start, c.start_byte))
                start = c.end_byte
        ranges.append((start, n.end_byte))
    if not ranges:
        return src
    ranges.sort()
    parts, at = [], 0
    for a, b in ranges:
        if b <= at:
            continue
        a = max(a, at)
        parts.append(src[at:a])
        parts.append(src[a:b].translate(_BLANK))
        at = b
    parts.append(src[at:])
    return b"".join(parts)


def _line_of(src: bytes, offset: int) -> int:
    return src.count(b"\n", 0, offset) + 1


def _body(fn):
    """A function's body: its `body` field, else (Kotlin, Objective-C) the
    last child that is a block; None for a declaration without one."""
    body = fn.child_by_field_name("body")
    if body is None:
        blocks = [c for c in fn.named_children if c.type in _BODY_TYPES]
        body = blocks[-1] if blocks else None
    return body


def _fn_name(fn) -> str:
    from .chunking import declared_name
    name = fn.child_by_field_name("name")
    if name is None and fn.child_by_field_name("declarator") is not None:
        got = declared_name(fn.child_by_field_name("declarator"))  # C, C++: as the graph names it
        if got:
            return got
    if name is None:
        # Objective-C: the first part of the selector.
        name = next((c for c in fn.named_children if c.type == "identifier"), None)
    if name is None and fn.parent is not None:
        name = fn.parent.child_by_field_name("name")
    return name.text.decode("utf-8", "replace") if name is not None else ""


def _params(fn) -> int:
    p = fn.child_by_field_name("parameters")
    if p is None and fn.child_by_field_name("declarator") is not None:
        # C, C++: the parameters of the declarator nearest to the name, through
        # `int&& f(int x)` and `int (*f(int x))(double)`.
        from .chunking import declarator_parts
        _name, d = declarator_parts(fn.child_by_field_name("declarator"))
        p = d.child_by_field_name("parameters") if d is not None else None
    if p is None:
        p = next((c for c in fn.named_children if c.type == "function_value_parameters"), None)  # Kotlin
    if p is None:
        # Swift and Objective-C put each parameter on the function itself.
        return sum(1 for c in fn.named_children if c.type in ("parameter", "method_parameter"))
    names = [c for c in p.named_children if "comment" not in c.type]
    if p.type == "function_value_parameters":
        names = [c for c in names if c.type == "parameter"]  # not the default values
    if names and names[0].type == "identifier" and names[0].text in (b"self", b"cls"):
        names = names[1:]
    return len(names)


def _chained(n) -> bool:
    """An `else if`: one level with the `if` it continues."""
    if n.type not in _IF_TYPES:
        return False
    parent = n.parent
    return parent is not None and (parent.type in _ELSE_TYPES or (parent.type in _IF_TYPES and (
        parent.child_by_field_name("alternative") == n
        or (n.prev_sibling is not None and n.prev_sibling.type == "else"))))  # Swift


def _empty_catch(n, comment_starts: list) -> bool:
    """A catch with no statement and no comment in it (a comment says the
    silence is meant)."""
    import bisect
    block = n.child_by_field_name("body")
    if block is None:
        blocks = [c for c in n.named_children if c.type in _BLOCK_TYPES or c.type in ("statements", "case_block")]
        block = blocks[-1] if blocks else None
    i = bisect.bisect_left(comment_starts, n.start_byte)
    if i < len(comment_starts) and comment_starts[i] < n.end_byte:
        return False
    if block is None:
        return n.type in _BARE_CATCHES
    if block.type == "case_block":
        # Scala: `catch { case _: E => }`, every case with nothing after it.
        return all(c.child_by_field_name("body") is None for c in block.named_children if c.type == "case_clause")
    return all(c.type in _EMPTY_STATEMENTS
               or (c.type == "expression_statement" and c.named_child_count == 1
                   and c.named_children[0].type == "ellipsis") for c in block.named_children)


def _token(raw: str) -> str:
    """What a match names: `new List<int>(` -> `new List`, `new int[8` ->
    `new int[]`, `.Where(` -> `Where`."""
    t = re.split(r"[<(\[]", " ".join(raw.split()))[0].strip().lstrip(".")
    return t + "[]" if t.startswith("new ") and "[" in raw else t


def _hits(text: bytes, base: int, src: bytes, pattern: str) -> list:
    """(what matched, line) of each match of a pattern in a slice of the
    blanked source that starts at byte `base`."""
    out = []
    for m in _rx(pattern.encode("utf-8") if isinstance(pattern, str) else pattern).finditer(text):
        out.append((_token(m.group(0).decode("utf-8", "replace")), _line_of(src, base + m.start())))
    return out


def _significant(blank: bytes) -> list:
    """(line, normalized text) of the lines a repeated block is made of: no
    blank, brace-only, import or one-word line."""
    out = []
    for i, raw in enumerate(blank.decode("utf-8", "replace").splitlines(), 1):
        s = " ".join(raw.split())
        if len(s) < 4 or _TRIVIAL.match(s):
            continue
        out.append((i, s))
    return out


_TRIVIAL = re.compile(r"^(?:[{}()\[\];,:]+|(?:import|using|from|package|#include|#region|#endregion|#pragma)\b.*"
                      r"|(?:pass|else|else:|try:|finally:|end|return;?|break;?|continue;?|\}\s*else\s*\{)"
                      r"|@\w+.*)$")


def _line_hashes(sig: list) -> dict:
    """Each significant line as a 32-bit hash (8 hex digits, in one string)
    with its line number: what a repeat is measured on, line by line."""
    return {"h": "".join(hashlib.blake2b(t.encode("utf-8"), digest_size=4).hexdigest() for _, t in sig),
            "n": [ln for ln, _ in sig]}


def _fingerprints(sig: list) -> list:
    """Winnowed hashes of K-line shingles: [hash, index of its first
    significant line]. They find the candidates; the line hashes measure."""
    if len(sig) < DUP_K:
        return []
    hashes = []
    for i in range(len(sig) - DUP_K + 1):
        h = hashlib.blake2b("\n".join(t for _, t in sig[i:i + DUP_K]).encode("utf-8"), digest_size=8).hexdigest()
        hashes.append((h, i))
    picked, last = [], -1
    for w in range(max(1, len(hashes) - DUP_W + 1)):
        window = hashes[w:w + DUP_W]
        j = min(range(len(window)), key=lambda k: (window[k][0], -k)) + w
        if j != last:
            picked.append(list(hashes[j]))
            last = j
    return picked


def file_facts(src: bytes, lang_key: str) -> dict:
    """The facts of one file the rules read: its functions (lines,
    parameters, nesting, async, empty catches, what its loops and its
    per-frame body call), its classes (methods) and the hashes of its lines
    for repeated blocks.

    One query captures the nodes that matter, and a sweep over them in
    order of position tells each one the function, class and nesting it
    sits in: Python touches those nodes, not the whole tree."""
    from .chunking import _get_parser
    from .graph.extractor import GRAPH_RULES
    rules = GRAPH_RULES.get(lang_key)
    group = LANG_GROUP.get(lang_key)
    parser = _get_parser(lang_key)
    root = parser.parse(src).root_node
    fn_types = frozenset(rules.function_types) | frozenset(getattr(rules, "function_value_types", ()) or ()) \
        if rules is not None else frozenset()
    class_types = frozenset(t for t in rules.container_types
                            if any(k in t for k in ("class", "struct", "record", "impl", "object", "interface"))) \
        if rules is not None else frozenset()
    caps = _captures(_query(lang_key, parser.language, {"fn": fn_types, "cls": class_types}), root)
    comments = caps.get("comment") or []
    blank = _blank_ranges(src, comments, caps.get("str") or [])
    sig = _significant(blank)
    out = {"lines": src.count(b"\n") + (0 if src.endswith(b"\n") else 1), "functions": [], "classes": [],
           "dup": _fingerprints(sig), "sig": _line_hashes(sig)}
    if rules is None:
        return out
    comment_starts = sorted(n.start_byte for n in comments)
    order = {"cls": 0, "fn": 1, "nest": 2, "catch": 3}
    items = sorted(((n.start_byte, -n.end_byte, order[tag], tag, n) for tag in order for n in caps.get(tag) or ()),
                   key=lambda x: x[:3])
    funcs, classes, loops = [], [], []
    # Open intervals: (end, function record or None, depth, inside a loop, class record or None).
    stack: list = []
    for start, neg_end, _o, tag, n in items:
        end = -neg_end
        while stack and stack[-1][0] <= start:
            stack.pop()
        top = stack[-1] if stack else None
        if tag == "cls":
            name = n.child_by_field_name("name")
            rec = {"s": n.start_point[0] + 1, "e": n.end_point[0] + 1,
                   "name": name.text.decode("utf-8", "replace") if name is not None else "", "methods": 0}
            classes.append(rec)
            stack.append((end, None, 0, False, rec))
        elif tag == "fn":
            body = _body(n)
            if body is None:
                continue  # a declaration without a body: nothing runs in it
            if top is not None and top[1] is None and top[4] is not None:
                top[4]["methods"] += 1
            f = {"s": n.start_point[0] + 1, "e": n.end_point[0] + 1, "name": _fn_name(n),
                 "params": _params(n), "nest": 0,
                 "async": bool(re.search(rb"\basync\b", blank[n.start_byte:body.start_byte])),
                 "swallowed": [], "hits": [], "_body": (body.start_byte, body.end_byte)}
            funcs.append(f)
            stack.append((end, f, 0, False, None))
        elif top is None or top[1] is None:
            continue  # code outside any function (a script's top level)
        elif tag == "nest":
            if n.type == "try_expression" and n.child_by_field_name("body") is None \
                    and not any(c.type == "block" for c in n.named_children):
                continue  # Rust's `x?` and Swift's `try f()`: an expression, not a block (Kotlin, Scala)
            f = top[1]
            depth = top[2] if _chained(n) else top[2] + 1
            f["nest"] = max(f["nest"], depth)
            is_loop = n.type in LOOP_TYPES
            if is_loop and not top[3]:
                loops.append((f, n))
            stack.append((end, f, depth, top[3] or is_loop, None))
        elif _empty_catch(n, comment_starts):
            top[1]["swallowed"].append(n.start_point[0] + 1)
    if group:
        linq = group == "cs" and b"System.Linq" in src
        for f, loop in loops:
            # A for loop's iterable is read once (`for row in db.execute(...)`):
            # its body repeats. A while loop's condition repeats with it.
            inner = loop.child_by_field_name("body") if loop.type not in _REPEATING_HEADER else None
            inner = inner or loop
            part = blank[inner.start_byte:inner.end_byte]
            for rule, pats in LOOP_RULES.items():
                if group in pats:
                    f["hits"] += [[rule, t, ln] for t, ln in _hits(part, inner.start_byte, src, pats[group])]
        for f in funcs:
            a, b = f["_body"]
            whole = None
            if f["async"] and group in ASYNC_RULES:
                whole = blank[a:b]
                f["hits"] += [["blocking_in_async", t, ln] for t, ln in _hits(whole, a, src, ASYNC_RULES[group])]
            if f["name"] in FRAME_METHODS.get(group, ()):
                whole = whole if whole is not None else blank[a:b]
                for rule, pats in FRAME_RULES.items():
                    if group in pats and (rule != "linq_per_frame" or linq):
                        f["hits"] += [[rule, t, ln] for t, ln in _hits(whole, a, src, pats[group])]
    for f in funcs:
        del f["_body"]
        f["swallowed"].sort()
    out["functions"] = funcs
    out["classes"] = classes
    return out


# ----------------------------------------------------------------------
# the store: facts by file hash, and the marks people give
# ----------------------------------------------------------------------

class Store:
    """findings.sqlite in the source's storage: the facts of each file, by
    its hash, and the status of each finding, by its id."""

    def __init__(self, storage_dir):
        self.path = Path(storage_dir) / "findings.sqlite"

    def _db(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(self.path), timeout=30)
        db.execute("CREATE TABLE IF NOT EXISTS facts (path TEXT PRIMARY KEY, sha TEXT, version INTEGER, data TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS marks (id TEXT PRIMARY KEY, status TEXT, note TEXT, at REAL, "
                   "rule TEXT, path TEXT, symbol TEXT)")
        return db

    def facts(self) -> dict:
        if not self.path.exists():
            return {}
        db = self._db()
        try:
            return {p: (sha, v, data) for p, sha, v, data in db.execute("SELECT path, sha, version, data FROM facts")}
        finally:
            db.close()

    def put(self, rows: list) -> None:
        if not rows:
            return
        db = self._db()
        try:
            with db:
                db.executemany("INSERT OR REPLACE INTO facts VALUES (?, ?, ?, ?)",
                               [(p, sha, VERSION, json.dumps(d, separators=(",", ":"))) for p, sha, d in rows])
        finally:
            db.close()

    def marks(self) -> dict:
        if not self.path.exists():
            return {}
        db = self._db()
        try:
            return {r[0]: {"status": r[1], "note": r[2], "at": r[3], "rule": r[4], "path": r[5], "symbol": r[6]}
                    for r in db.execute("SELECT id, status, note, at, rule, path, symbol FROM marks")}
        finally:
            db.close()

    def mark(self, fid: str, status: str, note: str = "", finding: Optional[dict] = None) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        db = self._db()
        try:
            with db:
                if status == "open":
                    db.execute("DELETE FROM marks WHERE id = ?", (fid,))
                else:
                    f = finding or {}
                    db.execute("INSERT OR REPLACE INTO marks VALUES (?, ?, ?, ?, ?, ?, ?)",
                               (fid, status, note, time.time(), f.get("rule"), f.get("path"), f.get("symbol")))
        finally:
            db.close()


def parse_mark(text: str) -> tuple:
    """'ID STATUS [note]' -> (id, status, note)."""
    parts = (text or "").split(None, 2)
    if len(parts) < 2:
        raise ValueError("mark takes 'ID STATUS [note]', STATUS one of " + ", ".join(STATUSES))
    status = parts[1].lower().replace("-", "_")
    if status not in STATUSES:
        raise ValueError("mark takes 'ID STATUS [note]', STATUS one of " + ", ".join(STATUSES))
    return parts[0], status, parts[2] if len(parts) > 2 else ""


# ----------------------------------------------------------------------
# from the graph and the files to the findings
# ----------------------------------------------------------------------

# A circle is drawn by imports (calls both ways make most code one circle);
# every reference between two files weighs their link.
_CYCLE_RELATIONS = frozenset({"imports", "imports_from"})
_LINK_RELATIONS = frozenset({"imports", "imports_from", "calls", "uses_type", "inherits"})


def graph_view(G, root: str, target: str = "") -> dict:
    """What the rules need from the graph, copied, so the caller can hold
    the graph still only this long: the code files of `target` (tests,
    docs and data left out) with their functions and classes, and the
    references between those files."""
    root = os.path.normpath(os.path.abspath(str(root)))
    t = (target or "").replace("\\", "/").strip("/")
    t = "" if t == "." else t
    files: dict = {}
    rel_of: dict = {}

    def rel(f):
        if f in rel_of:
            return rel_of[f]
        try:
            r = os.path.relpath(f, root).replace("\\", "/")
        except ValueError:
            r = None
        if r is not None and (r.startswith("..") or is_test_path(r) or r.lower().endswith(SECONDARY_SUFFIXES)
                              or (t and r != t and not r.startswith(t + "/"))):
            r = None
        rel_of[f] = r
        return r

    for n, d in G.nodes(data=True):
        f = d.get("file")
        kind = d.get("kind")
        if not f or kind not in ("file", "function", "class"):
            continue
        r = rel(f)
        if r is None:
            continue
        e = files.setdefault(r, {"abs": f, "lang": None, "functions": [], "classes": []})
        if kind == "file":
            e["lang"] = d.get("lang_key")
        elif kind == "function":
            e["functions"].append((d.get("start_line") or 0, d.get("end_line") or 0, d.get("label") or "", n))
        else:
            e["classes"].append((d.get("start_line") or 0, d.get("end_line") or 0, d.get("label") or "", n))
    imports: set = set()
    weight: Counter = Counter()
    for u, v, d in G.edges(data=True):
        relation = d.get("relation")
        if relation not in _LINK_RELATIONS or d.get("confidence") == "ambiguous":
            continue
        fu, fv = G.nodes[u].get("file"), G.nodes[v].get("file")
        if not fu or not fv or fu == fv:
            continue
        ru, rv = rel(fu), rel(fv)
        if ru and rv and ru != rv and ru in files and rv in files:
            weight[(ru, rv)] += 1
            if relation in _CYCLE_RELATIONS:
                imports.add((ru, rv))
    return {"root": root, "files": files, "imports": imports, "weight": weight}


def scan(view: dict, store: Store) -> tuple:
    """The facts of every file of the view: from the store when the file's
    hash has not changed, parsed again otherwise. (facts by path, counts)."""
    from .chunking import sfc_mask
    t0 = time.perf_counter()
    held = store.facts()
    out, fresh = {}, []
    parsed = 0
    for rel, e in view["files"].items():
        if not e.get("lang"):
            continue
        try:
            with open(e["abs"], "rb") as fh:
                src = fh.read()
        except OSError:
            continue
        sha = hashlib.sha256(src).hexdigest()
        got = held.get(rel)
        if got and got[0] == sha and got[1] == VERSION:
            out[rel] = json.loads(got[2])
            continue
        try:
            out[rel] = file_facts(sfc_mask(e["abs"], src), e["lang"])  # a component: its script
        except Exception:  # a grammar this build lacks, a file it cannot parse: no facts, no findings
            continue
        parsed += 1
        fresh.append((rel, sha, out[rel]))
    store.put(fresh)
    return out, {"files": len(out), "parsed": parsed, "cached": len(out) - parsed,
                 "ms": round((time.perf_counter() - t0) * 1000)}


def _match(spans: list, s: int, e: int):
    """The graph node a parsed span is: same lines, else same first line,
    else same last line with the graph's span starting above (decorators)."""
    for gs, ge, label, n in spans:
        if gs == s and ge == e:
            return label, n
    for gs, ge, label, n in spans:
        if gs == s:
            return label, n
    for gs, ge, label, n in spans:
        if ge == e and gs <= s:
            return label, n
    return None, None


def _sev(value: int, limits: tuple, names=("medium", "high")) -> Optional[str]:
    if value >= limits[1]:
        return names[1]
    if value >= limits[0]:
        return names[0]
    return None


def detect(view: dict, facts: dict) -> list:
    """The findings of the files of a view, from their facts."""
    out = []

    def add(rule, severity, path, line, symbol, message, key="", node=None, **extra):
        out.append({"id": finding_id(rule, path, symbol, key), "rule": rule, "severity": severity, "path": path,
                    "line": line, "symbol": symbol, "message": message, "node": node, **extra})

    for rel, fx in sorted(facts.items()):
        e = view["files"].get(rel) or {}
        spans = e.get("functions") or []
        sev = _sev(fx.get("lines") or 0, LARGE_FILE)
        if sev:
            add("large_file", sev, rel, 1, rel, f"{rel} is {fx['lines']:,} lines")
        for c in fx.get("classes") or ():
            sev = _sev(c["methods"], GOD_CLASS)
            if sev:
                label, node = _match(e.get("classes") or [], c["s"], c["e"])
                sym = label or c["name"]
                add("god_class", sev, rel, c["s"], sym, f"{sym} has {c['methods']} methods in {c['e'] - c['s'] + 1:,} "
                    f"lines", node=node)
        for f in fx.get("functions") or ():
            label, node = _match(spans, f["s"], f["e"])
            if node is None:
                continue  # not a function of the graph (a lambda): no symbol to give it
            n_lines = f["e"] - f["s"] + 1
            sev = _sev(n_lines, LONG_FUNCTION)
            if sev:
                add("long_function", sev, rel, f["s"], label, f"{label} is {n_lines} lines", node=node)
            sev = _sev(f["params"], MANY_PARAMETERS, ("low", "medium"))
            if sev:
                add("many_parameters", sev, rel, f["s"], label, f"{label} takes {f['params']} parameters", node=node)
            sev = _sev(f["nest"], DEEP_NESTING)
            if sev:
                add("deep_nesting", sev, rel, f["s"], label, f"{label} nests {f['nest']} levels deep", node=node)
            for i, ln in enumerate(f.get("swallowed") or ()):
                add("swallowed_exception", RULE_SEVERITY["swallowed_exception"], rel, ln, label,
                    f"{label}: the catch at line {ln} is empty, so the error is lost", key=str(i), node=node)
            # One finding per rule and function, naming what it calls: five
            # LINQ calls in one Update are one thing to fix.
            by_rule: dict = {}
            for rule, token, ln in f.get("hits") or ():
                got = by_rule.setdefault(rule, {"line": ln, "tokens": []})
                got["line"] = min(got["line"], ln)
                if token not in got["tokens"]:
                    got["tokens"].append(token)
            for rule, got in by_rule.items():
                add(rule, RULE_SEVERITY[rule], rel, got["line"], label,
                    _hit_message(rule, label, got["tokens"], got["line"]), node=node, token=got["tokens"][0])
    out += _duplicates(view, facts)
    out += _cycles(view)
    return out


def _hit_message(rule: str, label: str, tokens: list, line: int) -> str:
    what = ", ".join(tokens[:3]) + (f" and {len(tokens) - 3} more" if len(tokens) > 3 else "")
    if rule.endswith("_in_loop"):
        return f"{label}: {what} inside a loop (line {line}) runs on every pass"
    if rule == "blocking_in_async":
        return f"{label} is async, and {what} (line {line}) blocks its thread"
    return f"{label} runs every frame and calls {what} (line {line})"


def alternative(token: str) -> str:
    for needle, alt in ASYNC_INSTEAD:
        if needle in token:
            return alt
    return "the awaited form"


def _symbol_at(view: dict, rel: str, line: int) -> tuple:
    best = (None, None, 10 ** 9)
    for s, e, label, n in (view["files"].get(rel) or {}).get("functions") or ():
        if s <= line <= e and e - s < best[2]:
            best = (label, n, e - s)
    return best[0], best[1]


def _period(seq: list) -> int:
    """The shortest p with seq[i] == seq[i + p] throughout (the prefix
    function of Knuth, Morris and Pratt): a table of similar entries
    repeats with a period shorter than the distance of its two copies."""
    fail = [0] * len(seq)
    k = 0
    for i in range(1, len(seq)):
        while k and seq[i] != seq[k]:
            k = fail[k - 1]
        if seq[i] == seq[k]:
            k += 1
        fail[i] = k
    return len(seq) - (fail[-1] if seq else 0)


def _duplicates(view: dict, facts: dict) -> list:
    """Blocks of significant lines that appear in two places. A shared
    fingerprint says where to look; the line hashes, compared backwards and
    forwards from it, say how long the repeat is."""
    places = defaultdict(list)
    for rel, fx in facts.items():
        for h, i in fx.get("dup") or ():
            places[h].append((rel, i))
    lines: dict = {}

    def sig(rel):
        got = lines.get(rel)
        if got is None:
            s = facts[rel].get("sig") or {}
            hs = s.get("h") or ""
            got = lines[rel] = ([hs[k:k + 8] for k in range(0, len(hs), 8)], s.get("n") or [])
        return got

    covered = defaultdict(list)  # (file a, file b, offset) -> [(first, last)] of a, already measured
    out = []
    for h, ps in places.items():
        if len(ps) < 2 or len(ps) > DUP_MAX_PLACES:
            continue
        ps = sorted(ps)
        ra, ia = ps[0]  # each other place is paired with the first: n - 1 findings, not n^2
        for rb, ib in ps[1:]:
            key = (ra, rb, ia - ib)
            if any(lo <= ia <= hi for lo, hi in covered[key]):
                continue
            ha, na = sig(ra)
            hb, nb = sig(rb)
            back = 0
            while ia - back > 0 and ib - back > 0 and ha[ia - back - 1] == hb[ib - back - 1]:
                back += 1
            ahead = 0
            while ia + ahead + 1 < len(ha) and ib + ahead + 1 < len(hb) and ha[ia + ahead + 1] == hb[ib + ahead + 1]:
                ahead += 1
            a0, a1, b0, b1 = ia - back, ia + ahead, ib - back, ib + ahead
            covered[key].append((a0, a1))
            if a1 - a0 + 1 < DUP_MIN_LINES or (ra == rb and (a1 >= b0 or _period(ha[a0:b1 + 1]) < b0 - a0)):
                continue  # short, or a pattern repeating into itself (a table of similar entries)
            sa, ea, sb, eb = na[a0], na[a1], nb[b0], nb[b1]
            label, node = _symbol_at(view, ra, sa)
            other, _ = _symbol_at(view, rb, sb)
            where = f"{rb}:{sb}-{eb}" + (f" ({other})" if other else "")
            out.append({"id": finding_id("duplicated_block", ra, rb, "".join(ha[a0:a0 + DUP_K])),
                        "rule": "duplicated_block",
                        "severity": "medium" if a1 - a0 + 1 >= 2 * DUP_MIN_LINES else "low", "path": ra, "line": sa,
                        "symbol": label or ra, "node": node, "lines": a1 - a0 + 1,
                        "message": f"{a1 - a0 + 1} lines at {ra}:{sa}-{ea} repeat at {where}", "other": f"{rb}:{sb}"})
    return out


def _cycles(view: dict) -> list:
    import networkx as nx
    links = view["imports"]
    if not links:
        return []
    F = nx.DiGraph()
    F.add_edges_from(links)
    weight = view["weight"]
    out = []
    for comp in nx.strongly_connected_components(F):
        if len(comp) < 2:
            continue
        members = sorted(comp)
        inside = [(weight[(a, b)], a, b) for a in members for b in members if (a, b) in links]
        weakest = min(inside)
        shown = ", ".join(members[:6]) + (f" and {len(members) - 6} more" if len(members) > 6 else "")
        out.append({"id": finding_id("file_cycle", members[0], "|".join(members)), "rule": "file_cycle",
                    "severity": "medium" if len(members) <= 4 else "low", "path": members[0], "line": 1,
                    "symbol": members[0], "node": None, "files": members,
                    "message": f"{len(members)} files depend on each other in a circle: {shown}; the weakest link "
                               f"is {weakest[1]} -> {weakest[2]} ({weakest[0]} reference"
                               f"{'s' if weakest[0] != 1 else ''})"})
    return out
