"""The structure of a codebase read from its graph: cycles between folders
and files, execution flows from its entry points, the rules a team writes
about which part may use which, and the dependency matrix of its folders.

Cycles: the strongly connected parts of the graph of files, and of folders,
drawn by every reference the graph binds with confidence (imports, calls,
type uses, bases), each with its weakest link: the direction with the
fewest references, where a cut costs least.

Flows: an entry point is a function nothing in the source calls and that
something outside does: `main`, a route handler (a decorator or attribute
like `@app.get`, `[HttpGet]`, `@GetMapping`), a callback a game engine
calls by name (`Update`, `_ready`), a CLI command handler. A flow is the
tree of calls from one, and every branch says why it stops: the code is
outside the source, the call was bound by name to several functions, the
function calls nothing the graph binds, it was already shown, or the depth
ran out.

Rules: `.lynx-rules.json` at the root of the source lists, for the files a
glob matches, what they must not use (`not`) or the only things they may
use (`only`): globs on the paths of the source, or name patterns
(`UnityEditor.*`) for code outside it. Every reference that breaks one is a
violation, with its line.

Matrix: references from folder to folder, at the depth where the source
splits into a readable number of parts.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

RELATIONS = ("imports", "imports_from", "calls", "uses_type", "inherits")
RULES_FILE = ".lynx-rules.json"
FLOW_DEPTH = 5
FLOW_LINES = 120
_ROUTE = re.compile(r"@\w*(?:app|router|bp|blueprint|api)\.(?:get|post|put|patch|delete|route|websocket)\b"
                    r"|@(?:Get|Post|Put|Patch|Delete|Request)Mapping\b|\[(?:Http(?:Get|Post|Put|Patch|Delete)|Route)\b"
                    r"|@(?:get|post|put|patch|delete)\(|@click\.command|@\w+\.command\(|@app\.task\b", re.I)
_MAIN_NAMES = {"main", "Main", "run", "Run", "cli", "app"}
_COMMAND = re.compile(r"^_?(?:cmd|command)_\w+$")


def _rel(path, root):
    if not path:
        return None
    try:
        r = os.path.relpath(path, root).replace("\\", "/")
    except ValueError:
        return None
    return None if r.startswith("..") else r


class Files:
    """Each node's file (relative), once, and the references between files."""

    def __init__(self, G, root: str, scope: str = ""):
        from ..file_kinds import is_test_path
        self.root = os.path.normpath(os.path.abspath(str(root)))
        self.scope = (scope or "").replace("\\", "/").strip("/")
        self.of: dict = {}
        for n, d in G.nodes(data=True):
            r = _rel(d.get("file"), self.root)
            if r is not None:
                self.of[n] = r
        self.tests = {r for r in set(self.of.values()) if is_test_path(r)}
        self.links: Counter = Counter()
        self.samples: dict = defaultdict(list)
        for u, v, d in G.edges(data=True):
            if d.get("relation") not in RELATIONS or d.get("confidence") == "ambiguous":
                continue
            a, b = self.of.get(u), self.of.get(v)
            if not a or not b or a == b or a in self.tests or b in self.tests:
                continue
            if self.scope and not (self.inside(a) and self.inside(b)):
                continue
            self.links[(a, b)] += 1
            if len(self.samples[(a, b)]) < 3:
                self.samples[(a, b)].append({"from": G.nodes[u].get("label"), "to": G.nodes[v].get("label"),
                                             "line": d.get("from_line") or G.nodes[u].get("start_line"),
                                             "relation": d.get("relation")})

    def inside(self, rel: str) -> bool:
        return not self.scope or rel == self.scope or rel.startswith(self.scope + "/")


# ----------------------------------------------------------------------
# cycles
# ----------------------------------------------------------------------

def _scc(links: Counter) -> list:
    import networkx as nx
    D = nx.DiGraph()
    D.add_edges_from(links)
    return [sorted(c) for c in nx.strongly_connected_components(D) if len(c) > 1]


def _cut(members: list, links: Counter) -> dict:
    """The direction inside a cycle with the fewest references."""
    inside = [(links[(a, b)], a, b) for a in members for b in members if a != b and (a, b) in links]
    n, a, b = min(inside)
    return {"from": a, "to": b, "references": n}


def cycles(G, root: str, scope: str = "", limit: int = 10) -> dict:
    f = Files(G, root, scope)
    folder_links: Counter = Counter()
    for (a, b), n in f.links.items():
        da, db = os.path.dirname(a) or ".", os.path.dirname(b) or "."
        if da != db:
            folder_links[(da, db)] += n
    out = {"scope": f.scope or ".", "folders": [], "files": []}
    for kind, links in (("folders", folder_links), ("files", f.links)):
        comps = sorted(_scc(links), key=lambda c: (-len(c), c))
        out[f"{kind}_total"] = len(comps)
        for c in comps[:limit]:
            cut = _cut(c, links)
            item = {"members": c, "size": len(c), "cut": cut}
            if kind == "files":
                item["samples"] = f.samples.get((cut["from"], cut["to"]), [])
            out[kind].append(item)
    return out


# ----------------------------------------------------------------------
# flows
# ----------------------------------------------------------------------

def _lines_above(lines: list, start: int, n: int = 4) -> str:
    return "\n".join(lines[max(0, start - 1 - n):start])


def _file_lines(path: str, cache: dict) -> list:
    if path not in cache:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                cache[path] = fh.read().splitlines()
        except OSError:
            cache[path] = []
    return cache[path]


def entry_points(G, root: str, scope: str = "", limit: int = 30) -> list:
    """Functions nothing in the source calls and something outside does."""
    from ..engines import ENGINE_CALLBACKS
    f = Files(G, root, scope)
    called = set()
    for u, v, d in G.edges(data=True):
        if d.get("relation") == "calls" and f.of.get(u) not in f.tests:
            called.add(v)
    out = []
    file_cache: dict = {}
    for n, d in G.nodes(data=True):
        rel = f.of.get(n)
        if d.get("kind") != "function" or not rel or rel in f.tests or not f.inside(rel) or n in called:
            continue
        label = d.get("label") or ""
        name = label.rsplit(".", 1)[-1]
        kind = None
        if name in ENGINE_CALLBACKS:
            kind = "engine callback"
        elif name in _MAIN_NAMES and "." not in label:
            kind = "main"
        elif _COMMAND.match(name):
            kind = "command"
        else:
            above = _lines_above(_file_lines(d.get("file"), file_cache), d.get("start_line") or 1)
            if _ROUTE.search(above):
                kind = "route"
        if kind:
            out.append({"node": n, "label": label, "file": rel, "line": d.get("start_line"), "kind": kind,
                        "reach": _reach(G, n, f, FLOW_DEPTH)})
    order = {"main": 0, "route": 1, "command": 2, "engine callback": 3}
    out.sort(key=lambda e: (order[e["kind"]], -e["reach"], e["file"], e["line"] or 0))
    return out[:limit]


def _reach(G, start, f: "Files", depth: int) -> int:
    seen, frontier = {start}, [start]
    for _ in range(depth):
        nxt = []
        for n in frontier:
            for _, v, d in G.out_edges(n, data=True):
                if d.get("relation") == "calls" and v not in seen and f.of.get(v):
                    seen.add(v)
                    nxt.append(v)
        frontier = nxt
    return len(seen) - 1


def flow(G, root: str, start, depth: int = FLOW_DEPTH, max_lines: int = FLOW_LINES) -> dict:
    """The tree of calls from `start`, each branch with why it stops."""
    f = Files(G, root)
    lines, shown = [], set()
    stops = Counter()

    def name(n):
        d = G.nodes[n]
        rel = f.of.get(n)
        return f"{d.get('label') or n}" + (f" ({rel}:{d.get('start_line')})" if rel else "")

    def walk(n, level):
        if len(lines) >= max_lines:
            return
        shown.add(n)
        calls, outside, guessed = [], [], []
        for _, v, d in G.out_edges(n, data=True):
            if d.get("relation") != "calls":
                continue
            if d.get("confidence") == "ambiguous":
                guessed.append(v)
            elif not f.of.get(v):
                outside.append(G.nodes[v].get("label") or str(v))
            else:
                calls.append(v)
        calls = sorted(set(calls), key=lambda v: (G.nodes[v].get("start_line") or 0, str(v)))
        pad = "  " * (level + 1)
        if outside:
            stops["outside the source"] += 1
            lines.append(f"{pad}stops: calls outside the source: " + ", ".join(sorted(set(outside))[:5]))
        if guessed:
            stops["bound by name to several"] += 1
            lines.append(f"{pad}stops: a call bound by name, {len(guessed)} candidates: "
                         + ", ".join(sorted({G.nodes[v].get('label') or str(v) for v in guessed})[:4]))
        if not calls and not outside and not guessed:
            stops["calls nothing the graph binds"] += 1
            lines.append(f"{pad}stops: calls nothing the graph binds")
            return
        for v in calls:
            if len(lines) >= max_lines:
                stops["the answer is long enough"] += 1
                return
            if v in shown:
                stops["already shown"] += 1
                lines.append(f"{pad}{name(v)}  (shown above)")
            elif level + 1 >= depth:
                stops["depth"] += 1
                lines.append(f"{pad}{name(v)}  (stops: depth {depth})")
            else:
                lines.append(f"{pad}{name(v)}")
                walk(v, level + 1)

    walk(start, 0)
    return {"start": name(start), "depth": depth, "lines": lines, "functions": len(shown) - 1,
            "stops": dict(stops), "cut": len(lines) >= max_lines}


# ----------------------------------------------------------------------
# rules
# ----------------------------------------------------------------------

def load_rules(root: str) -> list:
    """The rules of `.lynx-rules.json`; a file that does not parse is an
    error, not an empty rule set."""
    p = Path(root) / RULES_FILE
    if not p.exists():
        return []
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for i, r in enumerate(data.get("rules") or ()):
        if not r.get("from") or not (r.get("not") or r.get("only")):
            raise ValueError(f"{RULES_FILE}: rule {i + 1} needs `from` and `not` or `only`")
        as_list = lambda x: [x] if isinstance(x, str) else list(x or ())  # noqa: E731
        out.append({"name": r.get("name") or f"rule {i + 1}", "from": as_list(r["from"]),
                    "not": as_list(r.get("not")), "only": as_list(r.get("only"))})
    return out


def _match(target: str, patterns: list) -> bool:
    """fnmatch, where a leading `**/` also matches at the top (`**/internal/**`
    takes `internal/a.py`), as in ignored_globs."""
    return any(fnmatch.fnmatchcase(target, p) or (p.startswith("**/") and fnmatch.fnmatchcase(target, p[3:]))
               for p in patterns)


def check_rules(G, root: str, rules: list, limit: int = 200) -> dict:
    """Every reference that breaks a rule: from a file the rule's `from`
    matches, to a path or a name its `not` matches, or that its `only` does
    not. A name pattern (no `/`) is checked against code outside the
    source; a path pattern against the source's files."""
    f = Files(G, root)
    out = []
    per_rule: Counter = Counter()
    for u, v, d in G.edges(data=True):
        if d.get("relation") not in RELATIONS or d.get("confidence") == "ambiguous":
            continue
        a = f.of.get(u)
        if not a or a in f.tests:
            continue
        b = f.of.get(v)
        if b == a:
            continue
        label = G.nodes[v].get("label") or ""
        for r in rules:
            if not _match(a, r["from"]):
                continue
            # A pattern with a slash is a path of the source; without, a name outside it.
            paths, names = [p for p in r["not"] if "/" in p], [p for p in r["not"] if "/" not in p]
            bad = (b is not None and _match(b, paths)) or (b is None and _match(label, names))
            if not bad and r["only"]:
                only_paths = [p for p in r["only"] if "/" in p]
                only_names = [p for p in r["only"] if "/" not in p]
                if b is not None:
                    bad = not _match(b, only_paths)
                elif only_names:
                    bad = not _match(label, only_names)
            if bad:
                per_rule[r["name"]] += 1
                if len(out) < limit:
                    out.append({"rule": r["name"], "file": a, "line": d.get("from_line") or G.nodes[u].get("start_line"),
                                "from": G.nodes[u].get("label"), "to": label, "to_file": b,
                                "relation": d.get("relation")})
    out.sort(key=lambda x: (x["rule"], x["file"], x["line"] or 0))
    return {"rules": len(rules), "violations": out, "per_rule": dict(per_rule), "total": sum(per_rule.values())}


def violating_pairs(G, root: str) -> dict:
    """(file, file or name) -> rule names, for the map."""
    rules = load_rules(root)
    if not rules:
        return {}
    out: dict = defaultdict(set)
    for v in check_rules(G, root, rules, limit=10 ** 6)["violations"]:
        out[(v["file"], v["to_file"] or v["to"])].add(v["rule"])
    return out


# ----------------------------------------------------------------------
# matrix
# ----------------------------------------------------------------------

def matrix(G, root: str, scope: str = "", max_parts: int = 12) -> dict:
    """References between the folders of `scope`, at the first depth that
    splits it into more than one part (and at most `max_parts`, the biggest
    kept, the rest folded into "other")."""
    f = Files(G, root, scope)
    base = f.scope.count("/") + 1 if f.scope else 0
    files = sorted({r for r in f.of.values() if r not in f.tests and f.inside(r)})

    def part(rel, level):
        """The folder at `level` under the scope; the files lying directly in
        a folder above it are one part, `folder/*`."""
        bits = rel.split("/")
        if len(bits) > base + level:
            return "/".join(bits[:base + level])
        return "/".join(bits[:-1] + ["*"]) if len(bits) > 1 else "*"

    level = 1
    while True:
        parts = Counter(part(r, level) for r in files)
        if len(parts) > 1 or level > 6:
            break
        level += 1
    keep = [p for p, _ in parts.most_common(max_parts)]
    names = sorted(keep) + (["other"] if len(parts) > len(keep) else [])
    idx = {p: i for i, p in enumerate(names)}
    grid = [[0] * len(names) for _ in names]
    for (a, b), n in f.links.items():
        pa, pb = part(a, level), part(b, level)
        ia, ib = idx.get(pa, idx.get("other")), idx.get(pb, idx.get("other"))
        if ia is None or ib is None or ia == ib:
            continue
        grid[ia][ib] += n
    counts = {p: parts.get(p, 0) for p in keep}
    if "other" in names:
        counts["other"] = sum(n for p, n in parts.items() if p not in keep)
    return {"scope": f.scope or ".", "parts": names, "files": counts, "matrix": grid}


def matrix_csv(m: dict) -> str:
    rows = ["from \\ to," + ",".join(m["parts"])]
    for p, row in zip(m["parts"], m["matrix"]):
        rows.append(p + "," + ",".join(str(x) for x in row))
    return "\n".join(rows) + "\n"


# ----------------------------------------------------------------------
# the answers, as text
# ----------------------------------------------------------------------

def render_cycles(c: dict, source: str) -> str:
    lines = [f"Cycles in {source!r} ({c['scope']}), by every reference the graph binds: "
             f"{c['folders_total']} between folders, {c['files_total']} between files."]
    for kind in ("folders", "files"):
        for i, x in enumerate(c[kind], 1):
            shown = ", ".join(x["members"][:6]) + (f" and {x['size'] - 6} more" if x["size"] > 6 else "")
            cut = x["cut"]
            lines.append(f"  {kind[:-1]} cycle {i} ({x['size']}): {shown}")
            lines.append(f"    cut where it costs least: {cut['from']} -> {cut['to']} ({cut['references']} "
                         f"reference{'s' if cut['references'] != 1 else ''})"
                         + ("; " + "; ".join(f"line {s['line']}: {s['from']} -> {s['to']}" for s in x.get("samples") or ())
                            if x.get("samples") else ""))
    if not (c["folders"] or c["files"]):
        lines.append("  None: every dependency runs one way.")
    return "\n".join(lines)


def render_entry_points(eps: list, source: str) -> str:
    if not eps:
        return f"No entry point found in {source!r}: no main, route handler, command or engine callback nothing calls."
    lines = [f"Entry points of {source!r} (nothing in the source calls them), with the functions each reaches "
             f"within {FLOW_DEPTH} calls; graph_query flows with symbol=<one> draws its tree:"]
    for e in eps:
        lines.append(f"  {e['kind']}: {e['label']} ({e['file']}:{e['line']}), reaches {e['reach']}")
    return "\n".join(lines)


def render_flow(fl: dict) -> str:
    stops = ", ".join(f"{k} {n}" for k, n in sorted(fl["stops"].items(), key=lambda kv: -kv[1]))
    lines = [f"Flow from {fl['start']}, {fl['functions']} functions, {fl['depth']} calls deep"
             + (f" (branches stop: {stops})" if stops else "") + ":"]
    lines += fl["lines"]
    if fl.get("cut"):
        lines.append("  ... the tree goes on; ask again with a smaller depth or from a function inside it.")
    return "\n".join(lines)


def render_rules(r: dict, source: str) -> str:
    if not r["rules"]:
        return (f"No rules for {source!r}: write {RULES_FILE} at its root, for example "
                '{"rules": [{"name": "core stays free of the editor", "from": "src/core/**", '
                '"not": ["src/editor/**", "UnityEditor.*"]}]}. A pattern with a slash is a path of the source, '
                "one without a name of code outside it; `only` lists all a part may use.")
    if not r["total"]:
        return f"{r['rules']} rules in {RULES_FILE}, no reference breaks them."
    lines = [f"{r['total']} references break the {r['rules']} rules of {RULES_FILE}: "
             + ", ".join(f"{n} {k!r}" for k, n in sorted(r["per_rule"].items(), key=lambda kv: -kv[1]))]
    for v in r["violations"][:60]:
        lines.append(f"  [{v['rule']}] {v['file']}:{v['line']}  {v['from']} -> {v['to']}"
                     + (f" ({v['to_file']})" if v.get("to_file") else " (outside the source)"))
    if r["total"] > 60:
        lines.append(f"  ... {r['total'] - 60} more.")
    return "\n".join(lines)


def render_matrix(m: dict, source: str) -> str:
    names = m["parts"]
    w = max(3, max((len(str(x)) for row in m["matrix"] for x in row), default=1))
    lines = [f"Dependency matrix of {source!r} ({m['scope']}): references from the row's folder to the column's "
             "(numbered as in the rows)."]
    lines.append(" " * 4 + "".join(f"{i + 1:>{w + 1}}" for i in range(len(names))))
    for i, (p, row) in enumerate(zip(names, m["matrix"])):
        cells = "".join(f"{(x if x else '.'):>{w + 1}}" for x in row)
        lines.append(f"{i + 1:>3} {cells}  {p} ({m['files'].get(p, 0)} files)")
    return "\n".join(lines)


def run(G, root: str, op: str, source: str, *, symbol: Optional[str] = None, depth: int = FLOW_DEPTH,
        limit: int = 10) -> tuple:
    """(text, payload) of a structure operation of graph_query."""
    if op == "cycles":
        c = cycles(G, root, symbol or "", limit=limit)
        return render_cycles(c, source), c
    if op == "flows":
        if not symbol:
            eps = entry_points(G, root, limit=max(limit, 30))
            return render_entry_points(eps, source), {"entry_points": [{k: v for k, v in e.items() if k != "node"}
                                                                       for e in eps]}
        nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "function"
                 and ((d.get("label") or "") == symbol or (d.get("label") or "").endswith("." + symbol))]
        if not nodes:
            raise ValueError(f"no function {symbol!r} in {source!r}")
        fl = flow(G, root, sorted(nodes, key=str)[0], depth=min(depth if depth and depth >= 1 else FLOW_DEPTH, 10))
        return render_flow(fl), fl
    if op == "rules":
        r = check_rules(G, root, load_rules(root))
        return render_rules(r, source), r
    if op == "matrix":
        m = matrix(G, root, symbol or "")
        return render_matrix(m, source), m
    raise ValueError(op)
