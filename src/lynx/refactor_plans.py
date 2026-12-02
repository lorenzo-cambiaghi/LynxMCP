"""Refactoring plans: for the findings worth a change of structure, what to
move where, which callers to update and which tests to run, worked out
from the graph and the syntax tree, with no model.

Extract class: a class with many methods, its methods grouped by the
fields they share (a method that uses most of them, as a constructor does,
would join every group and is set apart), or by the words of their names
when the fields tie them all. Split file: the top-level symbols of a large
file, grouped by the references between them. Break cycle: the references
that make the weakest link of a circle of imports. Move method: a method
that calls another class more than its own. Remove dead code: what nothing
reaches, file by file. Extract method: the longest block of a long
function, with the names it reads from before it (its parameters) and the
names it sets that are read after it (what it returns).

A plan born of a finding has the finding's id, so a mark on the finding
holds for its plan. The reading is syntactic: a call the graph could not
bind is not counted, and a name changed in place (a list appended to) is
not seen as set; each plan says what to check by hand.
"""
from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from .findings import finding_id
from .test_reach import tests_reaching

PLAN_RULES = ("god_class", "large_file", "file_cycle", "long_function")
MOVE_MIN_CALLS = 3
EXTRACT_MIN_LINES = 8
SPLIT_MIN_LINES = 50          # a group worth a file of its own
SPLIT_MIN_SHARE = 0.1         # and the moved groups together, a share of the file
_ENTRY_NAMES = {"main", "Main", "__main__"}
_REF_RELATIONS = ("calls", "uses_type", "inherits", "imports", "imports_from")
_MEMBER_KINDS = ("attribute", "member_access", "member_expression", "field_access")
_SELF = (b"self", b"this")
_CTOR_NAMES = {"__init__", "constructor", "init", "_init", "__new__"}
_WRITE_PARENTS = ("assignment", "augmented_assignment", "declarator", "for_statement", "for_in_statement",
                  "foreach_statement", "enhanced_for_statement", "parameter", "with_item", "pattern",
                  "let_declaration", "short_var_declaration", "var_spec", "named_expression")
# A name set and read in place: `count++`, `--k` (JS, C#, Kotlin, Go).
_STEP_PARENTS = ("update_expression", "postfix_unary_expression", "prefix_unary_expression", "unary_expression",
                 "inc_statement", "dec_statement")
# What names a local: JS's `{ alpha }` in a pattern (set) or an object (read).
_NAME_TYPES = frozenset({"identifier", "simple_identifier", "shorthand_property_identifier_pattern",
                         "shorthand_property_identifier"})


def _label_tail(label: str) -> str:
    return (label or "").rsplit(".", 1)[-1]


def _parse(path: str, lang: str):
    from .chunking import _get_parser, sfc_mask
    src = sfc_mask(path, Path(path).read_bytes())  # a component: its script
    return src, _get_parser(lang).parse(src).root_node


def _node_at(root, types, line: int):
    """The node of one of `types` that starts on `line` (1-based), looking
    only inside the nodes that span it."""
    stack = [root]
    while stack:
        n = stack.pop()
        if n.type in types and n.start_point[0] + 1 == line:
            return n
        stack.extend(c for c in n.children if c.start_point[0] + 1 <= line <= c.end_point[0] + 1)
    return None


def _rules(lang: str):
    from .graph.extractor import GRAPH_RULES
    r = GRAPH_RULES.get(lang)
    if r is None:
        return frozenset(), frozenset()
    fn = frozenset(r.function_types) | frozenset(getattr(r, "function_value_types", ()) or ())
    return fn, frozenset(r.container_types)


def _text(n) -> str:
    return n.text.decode("utf-8", "replace") if n is not None and n.text is not None else ""


def _member_ref(n) -> Optional[str]:
    """`self.x`, `this.x`: x."""
    if not any(k in n.type for k in _MEMBER_KINDS) or not n.named_child_count:
        return None
    obj = n.child_by_field_name("object") or n.child_by_field_name("expression") or n.named_children[0]
    if obj is None or obj.text not in _SELF:
        return None
    name = (n.child_by_field_name("attribute") or n.child_by_field_name("name")
            or n.child_by_field_name("property") or n.child_by_field_name("field") or n.named_children[-1])
    return _text(name) or None


def _walk(node, stop=frozenset()):
    stack = list(node.children)
    while stack:
        n = stack.pop()
        yield n
        if n.type not in stop:
            stack.extend(n.children)


# ----------------------------------------------------------------------
# extract class
# ----------------------------------------------------------------------

def _class_members(cls, fn_types, containers, bare_names: bool) -> tuple:
    """(methods {name: node}, fields, uses {method: names of fields and
    methods it touches})."""
    body = cls.child_by_field_name("body") or cls
    methods, fields = {}, set()
    stack = list(body.children)
    while stack:
        n = stack.pop()
        if n.type in fn_types:
            if n.child_by_field_name("body") is not None:
                name = _text(n.child_by_field_name("name")) or _text((n.parent or n).child_by_field_name("name"))
                if name:
                    methods.setdefault(name, n)
            continue
        if n.type in containers:
            continue  # a nested type has members of its own
        if "field" in n.type or "property" in n.type:
            name = n.child_by_field_name("name")
            if name is not None:
                fields.add(_text(name))
            for d in _walk(n):
                if "declarator" in d.type:
                    dn = d.child_by_field_name("name") or next((c for c in d.named_children
                                                               if c.type == "identifier"), None)
                    if dn is not None:
                        fields.add(_text(dn))
            continue
        stack.extend(n.children)
    uses = {}
    for name, node in methods.items():
        got = set()
        for n in _walk(node, fn_types):
            ref = _member_ref(n)
            if ref:
                got.add(ref)
            elif bare_names and n.type == "identifier":
                got.add(_text(n))
        uses[name] = got
    fields |= {r for got in uses.values() for r in got if r not in methods and not bare_names}
    names = fields | set(methods)
    return methods, fields, {m: got & names for m, got in uses.items()}


def _groups_by_fields(methods: dict, fields: set, uses: dict, class_name: str) -> tuple:
    """(groups [(methods, fields)], methods set apart): methods joined when
    they share a field or call each other. A constructor, and a method that
    uses most fields, would join them all: set apart."""
    wide = {m for m in methods if m in _CTOR_NAMES or m == class_name
            or (len(fields) >= 4 and len(uses[m] & fields) > len(fields) / 2)}
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for m in methods:
        if m in wide:
            continue
        find(("m", m))
        for r in uses[m]:
            if r in fields:
                parent[find(("m", m))] = find(("f", r))
            elif r in methods and r not in wide:
                parent[find(("m", m))] = find(("m", r))
    comps = defaultdict(lambda: ([], []))
    for key in list(parent):
        kind, name = key
        comps[find(key)][0 if kind == "m" else 1].append(name)
    groups = sorted(((sorted(ms), sorted(fs)) for ms, fs in comps.values() if len(ms) >= 2),
                    key=lambda g: (-len(g[0]), g[0]))
    return groups, sorted(wide)


def extract_class(G, root: str, f: dict, view: dict, ctx: dict) -> Optional[dict]:
    from .audit.solid import name_areas
    e = view["files"].get(f["path"]) or {}
    lang = e.get("lang")
    fn_types, containers = _rules(lang)
    try:
        _src, tree = _parse(e["abs"], lang)
    except (OSError, KeyError, ValueError):
        return None
    cls = _node_at(tree, containers, f["line"])
    if cls is None:
        return None
    from .findings import LANG_GROUP
    methods, fields, uses = _class_members(cls, fn_types, containers, LANG_GROUP.get(lang) not in ("py", "js", "gd"))
    groups, apart = _groups_by_fields(methods, fields, uses, _label_tail(f["symbol"]))
    how = "fields"
    if len(groups) < 2:
        areas = name_areas(list(methods))
        if len(areas) < 2:
            return None
        groups, how = [(ms, []) for _w, ms in areas], "names"
    keep, move = groups[0], groups[1:]
    nodes = ctx["by_label"]
    moved = [n for ms, _ in move for m in ms for n in nodes.get(f"{f['symbol']}.{m}", ())]
    callers = _callers(G, moved, inside=f"{f['symbol']}.", root=root)
    parts = [{"methods": ms, "fields": fs} for ms, fs in move]
    steps = ["Make a class for each group below, named for what its methods share, and move its "
             + ("fields and " if how == "fields" else "") + "methods there.",
             f"Give {f['symbol']} a field holding each new class; where a caller outside uses a moved method, "
             "keep a one-line method that passes the call on, or change the caller.",
             "Run the tests below before and after, then health again."]
    return {"id": f["id"], "kind": "extract_class", "title": f"Extract classes from {f['symbol']}",
            "path": f["path"], "line": f["line"], "symbol": f["symbol"], "how": how,
            "keep": {"methods": keep[0][:12], "count": len(keep[0])}, "groups": parts, "apart": apart,
            "callers": callers, "tests": tests_reaching(G, moved, root), "steps": steps,
            "check": "Methods were grouped by the fields they name; a field reached through another object "
                     "is not seen." if how == "fields" else
                     "The fields tie every method together, so the groups follow the words of the method names: "
                     "read them as seams to look at."}


# ----------------------------------------------------------------------
# split file
# ----------------------------------------------------------------------

def split_file(G, root: str, f: dict, view: dict, ctx: dict) -> Optional[dict]:
    from .audit.solid import name_areas
    rel = f["path"]
    nodes = ctx["by_file"].get(rel) or []
    spans = sorted(((G.nodes[n].get("start_line") or 0, G.nodes[n].get("end_line") or 0, n) for n in nodes
                    if G.nodes[n].get("kind") in ("class", "function")), key=lambda s: (s[0], -s[1]))
    top, owner = [], {}
    for s, e, n in spans:
        holder = next((t for t in reversed(top) if t[0] <= s and e <= t[1]), None)
        if holder is None:
            top.append((s, e, n))
            owner[n] = n
        else:
            owner[n] = holder[2]
    if len(top) < 2:
        return None
    parent = {t[2]: t[2] for t in top}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for n in owner:
        for _, v, d in G.out_edges(n, data=True):
            if v in owner and owner[v] != owner[n] and d.get("relation") in ("calls", "uses_type", "inherits"):
                parent[find(owner[n])] = find(owner[v])
    comps = defaultdict(list)
    for s, e, n in top:
        comps[find(n)].append((s, e, n))
    file_lines = max((e for _s, e, _n in top), default=0)

    def size(g):
        return sum(e - s + 1 for s, e, _ in g)

    def worth(groups):
        """The groups worth a file of their own: not the biggest (it stays),
        not the entry point, and enough code to be worth the move."""
        move = [g for g in groups[1:] if size(g) >= SPLIT_MIN_LINES
                and not any(_label_tail(G.nodes[n].get("label")) in _ENTRY_NAMES for _s, _e, n in g)]
        return move if sum(size(g) for g in move) >= SPLIT_MIN_SHARE * file_lines else []

    groups = sorted(comps.values(), key=lambda g: -size(g))
    how, words = "references", {}
    move = worth(groups)
    if not move:
        labels = {_label_tail(G.nodes[n].get("label")): (s, e, n) for s, e, n in top}
        own = os.path.splitext(os.path.basename(rel))[0].lower()
        areas = sorted((a for a in name_areas(list(labels), min_methods=2) if a[0] != own),
                       key=lambda a: -size([labels[m] for m in a[1]]))
        groups = [[labels[m] for m in ms] for _w, ms in areas]
        words = {i: w for i, (w, _ms) in enumerate(areas)}
        how = "names"
        move = worth(groups)
        if not move:
            return None
    move = move[:5]
    ext = os.path.splitext(rel)[1]
    parts = []
    for g in move:
        names = [_label_tail(G.nodes[n].get("label")) for _s, _e, n in sorted(g)]
        biggest = max(g, key=lambda x: x[1] - x[0])
        moved = [n for n, o in owner.items() if o in {x[2] for x in g}]
        users = sorted({_rel(G.nodes[m].get("file"), root) for n in moved for m, _, d in G.in_edges(n, data=True)
                        if d.get("relation") in _REF_RELATIONS
                        and G.nodes[m].get("file") and _rel(G.nodes[m].get("file"), root) != rel} - {None})
        stem = words.get(next(i for i, x in enumerate(groups) if x is g)) if how == "names" else None
        name = stem + ext if stem else _file_name(G.nodes[biggest[2]].get("label"), ext)
        parts.append({"file": os.path.join(os.path.dirname(rel), name).replace("\\", "/"),
                      "symbols": names[:12], "count": len(names),
                      "lines": size(g), "used_by": users[:8], "used_by_total": len(users)})
    moved_all = [n for n, o in owner.items() if o in {x[2] for g in move for x in g}]
    return {"id": f["id"], "kind": "split_file", "title": f"Split {rel}", "path": rel, "line": 1, "symbol": rel,
            "how": how, "parts": parts, "tests": tests_reaching(G, moved_all, root),
            "steps": ["Move each group below into the file named for it; what it uses from the rest of "
                      f"{os.path.basename(rel)} it imports from there.",
                      "Update the files that use the moved symbols (listed per group) to import them from the "
                      "new file, or re-export them from the old one while callers move.",
                      "Run the tests below, then health again."],
            "check": "Groups follow the references the graph binds between the file's top-level symbols."
                     if how == "references" else
                     "The file's top-level symbols all reference each other; the groups follow the words of their "
                     "names."}


def _file_name(label: str, ext: str) -> str:
    name = (_label_tail(label) or "part").lstrip("_") or "part"
    if ext in (".py", ".gd", ".rb", ".rs", ".go"):
        name = re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
    return name + ext


def _rel(path, root):
    if not path:
        return None
    try:
        r = os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        return None
    return None if r.startswith("..") else r


# ----------------------------------------------------------------------
# break cycle
# ----------------------------------------------------------------------

def break_cycle(G, root: str, f: dict, view: dict, ctx: dict) -> Optional[dict]:
    members = f.get("files") or []
    links = [(view["weight"].get((a, b), 0), a, b) for a in members for b in members if (a, b) in view["imports"]]
    if not links:
        return None
    _w, a, b = min(links)
    in_b = set(ctx["by_file"].get(b) or ())
    refs, targets, sources = [], Counter(), []
    for u in ctx["by_file"].get(a) or ():
        for _, v, d in G.out_edges(u, data=True):
            if v in in_b and d.get("relation") in _REF_RELATIONS:
                ud, vd = G.nodes[u], G.nodes[v]
                refs.append({"from": ud.get("label"), "line": d.get("from_line") or ud.get("start_line"),
                             "to": vd.get("label"), "relation": d.get("relation")})
                if vd.get("kind") != "file":
                    targets[vd.get("label")] += 1
                sources.append(u)
    refs.sort(key=lambda r: (r["line"] or 0, r["to"] or ""))
    used = [t for t, _ in targets.most_common(5)]
    return {"id": f["id"], "kind": "break_cycle", "title": f"Break the circle at {a} -> {b}", "path": a, "line": 1,
            "symbol": a, "files": members, "link": [a, b], "refs": refs[:10], "refs_total": len(refs),
            "tests": tests_reaching(G, sources, root),
            "steps": [f"{a} reaches {b} through the references below" + (f", to {', '.join(used)}" if used else "")
                      + ".",
                      f"Move what they use into {a}, or into a new file both import; or let {a} depend on an "
                      f"interface it owns and pass in the object from {b}.",
                      "Run the tests below, then health again: the circle should be gone."],
            "check": "The link is the one with the fewest references the graph binds; an import used only in a "
                     "type annotation counts too."}


# ----------------------------------------------------------------------
# move method
# ----------------------------------------------------------------------

def move_methods(G, root: str, view: dict, ctx: dict) -> list:
    """Methods that call another class's methods more than their own."""
    from .engines import ENGINE_CALLBACKS
    out = []
    for rel, e in view["files"].items():
        for _s, _e, label, n in e.get("functions") or ():
            if "." not in label:
                continue
            own, name = label.rsplit(".", 1)
            if name in ENGINE_CALLBACKS or name in _CTOR_NAMES or name == _label_tail(own):
                continue
            mine, theirs = 0, Counter()
            for _, v, d in G.out_edges(n, data=True):
                if d.get("relation") != "calls":
                    continue
                vd = G.nodes[v]
                vl = vd.get("label") or ""
                if vd.get("kind") != "function" or "." not in vl or not _rel(vd.get("file"), root):
                    continue
                cls = vl.rsplit(".", 1)[0]
                if cls == own:
                    mine += 1
                elif ctx["classes"].get(cls):
                    theirs[cls] += 1
            if not theirs:
                continue
            cls, k = theirs.most_common(1)[0]
            if k < MOVE_MIN_CALLS or k <= 2 * mine:
                continue
            out.append({"id": finding_id("move_method", rel, label), "kind": "move_method", "rule": "move_method",
                        "severity": "medium", "title": f"Move {label} to {cls}", "path": rel, "line": _s,
                        "symbol": label, "node": n, "to": cls, "to_file": ctx["classes"][cls], "calls_there": k,
                        "calls_own": mine})
    return out


def finish_move(G, root: str, p: dict) -> dict:
    p["callers"] = _callers(G, [p["node"]], inside=None, root=root)
    p["tests"] = tests_reaching(G, [p["node"]], root)
    p["steps"] = [f"{p['symbol']} calls {p['calls_there']} methods of {p['to']} and {p['calls_own']} of its own: "
                  f"move it to {p['to']} ({p['to_file']}), taking what it needs from its old class as parameters.",
                  "Update the callers below to call it on their object of the new class, or keep a one-line "
                  "method in the old class that passes the call on.",
                  "Run the tests below before and after."]
    p["check"] = "Counted from the calls the graph binds; a call through an interface is not counted."
    return p


# ----------------------------------------------------------------------
# remove dead code
# ----------------------------------------------------------------------

def remove_dead(dead: dict) -> list:
    by_file = defaultdict(list)
    for s in (dead or {}).get("symbols") or ():
        if s.get("tier") == "high":
            by_file[s["file"]].append(s)
    out = []
    for rel, syms in sorted(by_file.items()):
        syms.sort(key=lambda s: s["line"])
        out.append({"id": finding_id("remove_dead_code", rel), "kind": "remove_dead_code", "rule": "remove_dead_code",
                    "severity": "low", "title": f"Remove dead code in {rel}", "path": rel, "line": syms[0]["line"],
                    "symbol": rel, "node": None, "symbols": [{"label": s["label"], "line": s["line"]} for s in syms],
                    "callers": [], "tests": [],
                    "steps": ["Delete: " + ", ".join(f"{s['label']} (line {s['line']})" for s in syms[:10])
                              + (f" and {len(syms) - 10} more" if len(syms) > 10 else "") + ".",
                              "Build and run the tests: a name reached only through reflection or a string "
                              "would show there."],
                    "check": "Private symbols no call, type use or base reaches, whose name is written nowhere "
                             "else in the source, its docs and its config."})
    return out


# ----------------------------------------------------------------------
# extract method
# ----------------------------------------------------------------------

def _steps(p) -> bool:
    return p.type in _STEP_PARENTS and any(c.type in ("++", "--") for c in p.children)


def _is_write(n) -> bool:
    p = n.parent
    if p is None:
        return False
    if p.type.endswith("parameters") or p.type.endswith("parameter_list"):
        return True  # a plain parameter: `def f(a, b)`
    if _steps(p):
        return True
    if p.type == "as_pattern":
        return False  # Python `with ctx as fh`: ctx is read, fh sits in the alias
    if p.type in ("variable_declaration", "declaration_expression"):
        return p.child_by_field_name("type") != n  # Kotlin `val h`, C# `out var v`
    if p.type == "argument" and any(c.type in ("out", "ref") for c in p.children):
        return True  # C# `F(out x)`, `F(ref x)`
    if p.type == "expression_list" and p.parent is not None and p.parent.child_by_field_name("left") == p \
            and any(k in p.parent.type for k in _WRITE_PARENTS):
        return True  # Go `a, b := ...`, `a, b = ...`
    if any(k in p.type for k in _WRITE_PARENTS):
        left = p.child_by_field_name("left") or p.child_by_field_name("name") or p.child_by_field_name("pattern")
        if left is None:
            return p.type.endswith("parameter") or "pattern" in p.type
        return left == n or (left.start_byte <= n.start_byte and n.end_byte <= left.end_byte
                             and not any(k in left.type for k in _MEMBER_KINDS))
    return False


def _also_read(n) -> bool:
    """`total += x` reads total before it sets it."""
    p = n.parent
    if p is None:
        return False
    if _steps(p):
        return True
    if p.type == "argument":
        return any(c.type == "ref" for c in p.children)  # C# `ref x` passes it in; `out x` does not
    op = p.child_by_field_name("operator")
    return op is not None and op.text not in (b"=", b":=")


def _is_member_name(n) -> bool:
    p = n.parent
    if p is None or not any(k in p.type for k in _MEMBER_KINDS):
        return False
    return p.named_child_count > 1 and p.named_children[0] != n


def block_io(fn, a: int, z: int, fn_types) -> tuple:
    """(inputs, outputs) of the bytes a..z of a function: the names the
    block reads that were set before it, and the names it sets that are
    read after it."""
    before, reads_in, writes_in, reads_after = set(), set(), set(), set()
    for n in _walk(fn, fn_types):  # a function inside it has names of its own
        if n.type not in _NAME_TYPES or _is_member_name(n):
            continue
        name = _text(n)
        if _is_write(n):
            if n.start_byte < a:
                before.add(name)
            elif n.start_byte < z:
                writes_in.add(name)
            if not _also_read(n):
                continue
        if n.start_byte < a:
            continue
        if a <= n.start_byte < z:
            reads_in.add(name)
        elif n.start_byte >= z:
            reads_after.add(name)
    receiver = {"self", "cls", "this"}  # comes along when the new function is a method of the same class
    return sorted((reads_in & before) - receiver), sorted((writes_in & reads_after) - receiver)


def extract_method(G, root: str, f: dict, view: dict, ctx: dict) -> Optional[dict]:
    e = view["files"].get(f["path"]) or {}
    lang = e.get("lang")
    fn_types, _c = _rules(lang)
    try:
        src, tree = _parse(e["abs"], lang)
    except (OSError, KeyError, ValueError):
        return None
    from .findings import _body
    fn = _node_at(tree, fn_types, f["line"])
    body = _body(fn) if fn is not None else None
    if body is None:
        return None
    # A function or class defined inside it is no block to extract: it is
    # one already, and it parts the blocks around it.
    defs = fn_types | _c | {"decorated_definition"}
    stmts = [c for c in body.named_children if "comment" not in c.type]
    blocks, cur = [], []
    for s in stmts:
        if s.type in defs:
            if cur:
                blocks.append(cur)
            cur = []
            continue
        if cur:
            gap = s.start_point[0] - cur[-1].end_point[0]
            comment = any("comment" in c.type for c in body.named_children
                          if cur[-1].end_byte <= c.start_byte < s.start_byte)
            if gap > 1 or comment:
                blocks.append(cur)
                cur = []
        cur.append(s)
    if cur:
        blocks.append(cur)
    total = fn.end_point[0] - fn.start_point[0] + 1
    best = None
    for b in blocks + [[s] for s in stmts if s.type not in defs]:
        n_lines = b[-1].end_point[0] - b[0].start_point[0] + 1
        if EXTRACT_MIN_LINES <= n_lines <= 0.8 * total and (best is None or n_lines > best[0]):
            best = (n_lines, b)
    if best is None:
        return None
    n_lines, block = best
    a, z = block[0].start_byte, block[-1].end_byte
    inputs, outputs = block_io(fn, a, z, fn_types)
    lead = None
    for c in body.named_children:
        if "comment" in c.type and c.end_byte <= a:
            lead = c
    hint = ""
    if lead is not None and block[0].start_point[0] - lead.end_point[0] <= 1:
        words = re.findall(r"[A-Za-z]+", _text(lead))[:6]
        hint = "_".join(w.lower() for w in words)
    start, end = block[0].start_point[0] + 1, block[-1].end_point[0] + 1
    return {"id": f["id"], "kind": "extract_method", "title": f"Extract lines {start}-{end} of {f['symbol']}",
            "path": f["path"], "line": start, "symbol": f["symbol"], "lines": n_lines, "of": total,
            "inputs": inputs, "outputs": outputs, "name_hint": hint, "callers": [],
            "tests": tests_reaching(G, [f["node"]], root) if f.get("node") is not None else [],
            "steps": [f"Move lines {start}-{end} ({n_lines} of its {total}) into a new function"
                      + (f" (the comment above says: {hint.replace('_', ' ')})" if hint else ", named for what they "
                         "compute")
                      + f", taking ({', '.join(inputs) or 'nothing'}) and returning ({', '.join(outputs) or 'nothing'}).",
                      f"Call it in their place; {f['symbol']} keeps its signature, so no caller changes.",
                      "Run the tests below before and after."],
            "check": "Inputs and outputs come from the names the block reads and sets; a name changed in place "
                     "(a list appended to, a field set) is not seen as set: check those by hand."}


# ----------------------------------------------------------------------
# all of them
# ----------------------------------------------------------------------

def _callers(G, nodes, *, inside: Optional[str], root: str, limit: int = 8) -> dict:
    """The calls into `nodes` from outside (a label starting with `inside`
    is inside)."""
    seen = {}
    targets = set(nodes)
    for n in nodes:
        for m, _, d in G.in_edges(n, data=True):
            if d.get("relation") != "calls" or m in targets:
                continue
            md = G.nodes[m]
            label = md.get("label") or ""
            if inside and label.startswith(inside):
                continue
            rel = _rel(md.get("file"), root)
            if rel:
                seen.setdefault((label, rel), d.get("from_line") or md.get("start_line"))
    items = sorted(seen.items(), key=lambda kv: (kv[0][1], kv[1] or 0))
    return {"total": len(items), "list": [{"label": k[0], "file": k[1], "line": ln} for k, ln in items[:limit]]}


_BUILDERS = {"god_class": extract_class, "large_file": split_file, "file_cycle": break_cycle,
             "long_function": extract_method}


def context(G, root: str, view: dict) -> dict:
    """Indexes the builders share: graph nodes by file and by label, and
    the project's classes with their file."""
    by_file, by_label, classes = defaultdict(list), defaultdict(list), {}
    root = os.path.normpath(os.path.abspath(str(root)))
    for n, d in G.nodes(data=True):
        rel = _rel(d.get("file"), root)
        if rel is None:
            continue
        by_file[rel].append(n)
        if d.get("label"):
            by_label[d["label"]].append(n)
        if d.get("kind") == "class" and d.get("label"):
            classes.setdefault(d["label"], rel)
    return {"by_file": by_file, "by_label": by_label, "classes": classes}


def build(G, root: str, view: dict, ranked: list, *, limit: int = 10, ctx: Optional[dict] = None) -> list:
    """The plans of the ranked candidates (findings of PLAN_RULES, moves,
    dead code), most needed first, until `limit` plans are made."""
    ctx = ctx or context(G, root, view)
    out = []
    for f in ranked:
        if len(out) >= limit:
            break
        if f.get("kind") == "move_method":
            p = finish_move(G, root, dict(f))
        elif f.get("kind") == "remove_dead_code":
            p = dict(f)
        elif f["rule"] in _BUILDERS:
            p = _BUILDERS[f["rule"]](G, root, f, view, ctx)
        else:
            p = None
        if p is not None:
            p.pop("node", None)
            p.update({k: f.get(k) for k in ("severity", "rule", "status", "commits", "fixes", "priority")})
            out.append(p)
    return out
