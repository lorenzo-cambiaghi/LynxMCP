"""Named graph operations — shared by the MCP `graph_query` tool and the
`lynx graph query` CLI.

This used to live inline in `server.py`'s tool closure, which meant the
CLI had no way to reach it without importing FastMCP and registering a
tool. Pulled out here it is a plain function over a `SourceManager`, so
both front-ends produce byte-identical output: a formatting fix lands in
the agent's answer and in the terminal at the same time.

Two entry points over the same dispatch:

  - `query_graph()` returns a `GraphQueryResult` — the rendered text, the
    structured payload behind it, and an `ok` flag. The CLI uses it for
    `--json` and for its exit code.
  - `run_graph_query()` returns just the text. The MCP tool hands its
    return value straight to the model, which has no use for anything
    else.

`source` must already be resolved to a graph-enabled source name — the
two callers disagree on what to do when it's ambiguous (the tool returns
an error string, the CLI exits non-zero), so that decision stays with
them.
"""
from __future__ import annotations

from typing import Any, NamedTuple, Optional

from .._format import EDGE_FAR_END, _format_edge_lines, _format_node_brief


# Operations that are meaningless without a symbol to act on.
SYMBOL_OPS = frozenset({
    "callers", "callees", "subclasses", "superclasses",
    "imports", "neighbors", "shortest_path", "audit",
})

# Every operation `query_graph` accepts, in the order they're listed to
# the user. 'architectural_overview' is an accepted alias of 'overview'
# (the pre-consolidation tool name) and is deliberately absent here.
OPERATIONS = (
    "callers", "callees", "subclasses", "superclasses", "imports",
    "neighbors", "shortest_path", "overview", "surprising_connections",
    "status", "audit", "cycles", "flows", "rules", "matrix",
)
# Read off the whole graph (graph/structure.py); `symbol` is optional: a
# folder for cycles and matrix, a function for flows.
STRUCTURE_OPS = frozenset({"cycles", "flows", "rules", "matrix"})


class GraphQueryResult(NamedTuple):
    """What a graph operation produced.

    `ok` is False only for a *usage* problem (unknown operation, missing
    argument) — an operation that ran and found nothing is a legitimate
    answer, so it stays True. The CLI maps `ok` to its exit code, which is
    why this is a field and not a prefix on `text`: deciding "did this
    fail" by looking for "Error:" at the start of a string written for a
    language model is a contract nobody can safely refactor.

    `matched` is True/False when the query mentioned a symbol and we could
    check whether the graph knows it, None when it doesn't apply or the
    graph wasn't reachable to ask.
    """
    ok: bool
    operation: str
    text: str
    data: Any
    matched: Optional[bool] = None


# Only `imports` accepts a file path as its seed: `get_imports` tries
# `find_symbols` and then falls back to matching `kind="file"` nodes. Every
# other operation resolves through `find_symbols` alone, which skips file
# and external nodes entirely.
_FILE_SEEDED_OPS = frozenset({"imports"})


def _seed_exists(manager, source: str, symbol: str,
                 allow_files: bool = False) -> Optional[bool]:
    """Does the graph know anything the operation could have started from?

    Only consulted when an operation came back empty, to tell "this symbol
    has no callers" apart from "this symbol isn't in the graph" — by far
    the most common reason for a confusing empty answer.

    `allow_files` mirrors the operation's OWN seed resolution. Counting
    file nodes for every operation seemed like the safe choice (never
    wrongly claim absence) but it silenced the hint exactly where names
    collide with filenames: `--op callers --symbol main` reported a match
    because `main.py` exists, on a graph with no function called `main` —
    and `main`, `config`, `utils`, `index` are precisely the names people
    mistype. Matching the real rule keeps the answer honest in both
    directions.

    Returns None when the graph can't be reached, in which case the caller
    says nothing rather than guessing.
    """
    try:
        from .query import find_symbols
        graph = manager.get(source).graph.graph
        if find_symbols(graph, symbol):
            return True
        needle = (symbol or "").lower()
        if not needle or not allow_files:
            return False
        for _nid, data in graph.nodes(data=True):
            if data.get("kind") != "file":
                continue
            if (needle in (data.get("file") or "").lower()
                    or needle in (data.get("label") or "").lower()):
                return True
        return False
    except Exception:
        # A stubbed manager in tests, a backend without the attribute, a
        # graph mid-rebuild: none of those justify failing a query that
        # already produced its answer.
        return None


def _envelope(payload: dict, op: str, source: str) -> dict:
    """Add the `operation`/`source` keys every other payload carries.

    `status` and `overview` return a whole dict of their own, so the keys
    are merged in rather than nested: a script can read `.operation`
    uniformly across operations AND still reach `.nodes` without an extra
    level of indirection. None of the manager's own keys collide.
    """
    return {"operation": op, "source": source, **payload}


def _no_seed_hint(symbol: str) -> str:
    return (
        f"\n  (nothing in this graph is called {symbol!r} — check the spelling, "
        f"or run the 'status' operation to confirm the graph covers this source)"
    )


def _edges_result(manager, source, op, symbol, edges, header) -> GraphQueryResult:
    """Render an edge list, and explain an empty one."""
    text = _format_edge_lines(edges, header, far=EDGE_FAR_END.get(op))
    if edges:
        # Results exist, so the seed obviously resolved — say so rather than
        # leaving a null a JSON consumer has to special-case.
        matched = True
    else:
        matched = _seed_exists(manager, source, symbol,
                               allow_files=op in _FILE_SEEDED_OPS)
        if matched is False:
            text += _no_seed_hint(symbol)
    return GraphQueryResult(
        True, op, text,
        {"operation": op, "source": source, "symbol": symbol,
         "matched": matched, "count": len(edges), "edges": edges},
        matched,
    )


def query_graph(
    manager,
    source: str,
    operation: str,
    *,
    symbol: str | None = None,
    target: str | None = None,
    relation_filter: str | None = None,
    depth: int = 0,  # 0: the operation's own default (neighbors 1, flows 5)
    limit: int = 50,
    max_hops: int = 8,
    top_n: int = 10,
    min_community_size: int = 3,
) -> GraphQueryResult:
    """Run `operation` against `source`'s graph layer.

    Argument problems come back as `ok=False` results rather than
    exceptions, because the MCP tool hands `.text` straight to the model.
    """
    op = (operation or "").strip().lower()

    def _error(msg: str) -> GraphQueryResult:
        # Errors carry operation/source like every success payload does, so
        # a JSON consumer reads the same keys whichever way the call went.
        return GraphQueryResult(
            False, op, f"Error: {msg}",
            {"operation": op, "source": source, "error": msg},
        )

    if op in SYMBOL_OPS and not symbol:
        return _error(f"operation {op!r} requires `symbol`.")

    if op in ("callers", "callees", "subclasses", "superclasses", "imports"):
        # Method NAMES, resolved after indexing: a table of bound methods
        # would touch all five attributes to serve one operation, so a
        # manager exposing a subset (a test fake, a future backend) would
        # die on an AttributeError for a method the call never needed.
        method, label = {
            "callers": ("get_callers", "Callers of {s!r} in {src!r}:"),
            "callees": ("get_callees", "Callees of {s!r} in {src!r}:"),
            "subclasses": ("get_subclasses", "Subclasses of {s!r} in {src!r}:"),
            "superclasses": ("get_superclasses", "Superclasses of {s!r} in {src!r}:"),
            "imports": ("get_imports", "Imports from {s!r} in {src!r}:"),
        }[op]
        if op in ("subclasses", "superclasses") and depth and depth > 1:
            # The whole hierarchy in one call, level by level.
            edges = getattr(manager, method)(source, symbol, limit=limit, depth=depth)
            header = label.format(s=symbol, src=source).rstrip(":") + f" depth={depth}:"
        else:
            edges = getattr(manager, method)(source, symbol, limit=limit)
            header = label.format(s=symbol, src=source)
        return _edges_result(manager, source, op, symbol, edges, header)

    if op == "audit":
        # `symbol` names a package folder; `limit`, when not its default, caps the
        # findings per principle (5 otherwise).
        try:
            text = manager.audit(source, symbol, per_principle=limit if limit and limit != 50 else 5)
        except FileNotFoundError as e:
            return _error(str(e))            # a package folder that is not there: a usage problem
        return GraphQueryResult(True, op, text, {"operation": op, "source": source, "package": symbol})

    if op == "neighbors":
        depth = depth or 1
        edges = manager.get_neighbors(
            source, symbol,
            relation_filter=relation_filter, depth=depth, limit=limit,
        )
        label = f"Neighbors of {symbol!r}"
        if relation_filter:
            label += f" (relation={relation_filter!r})"
        label += f" depth={depth} in {source!r}:"
        return _edges_result(manager, source, op, symbol, edges, label)

    if op == "shortest_path":
        if not target:
            return _error("operation 'shortest_path' requires `target`.")
        path = manager.shortest_path(source, symbol, target, max_hops=max_hops)
        payload = {"operation": op, "source": source, "symbol": symbol,
                   "target": target, "path": path}
        if path is None:
            text = (f"No directed path from {symbol!r} to {target!r} "
                    f"(within {max_hops} hops).")
            matched = _seed_exists(manager, source, symbol)
            if matched is False:
                text += _no_seed_hint(symbol)
            elif _seed_exists(manager, source, target) is False:
                text += _no_seed_hint(target)
                matched = False
            payload["matched"] = matched
            return GraphQueryResult(True, op, text, payload, matched)
        lines = [f"Path from {symbol!r} → {target!r} ({path['hops']} hops):"]
        for n in path["nodes"]:
            lines.append(f"  • {_format_node_brief(n)}")
        payload["matched"] = True
        return GraphQueryResult(True, op, "\n".join(lines), payload, True)

    if op in ("overview", "architectural_overview"):
        ov = manager.architectural_overview(
            source, top_n_gods=top_n, min_community_size=min_community_size,
        )
        lines = [f"=== Architectural overview of {source!r} ==="]
        st = ov.get("status", {})
        lines.append(f"Graph: {st.get('nodes', '?')} nodes, {st.get('edges', '?')} edges, "
                     f"{st.get('files_indexed', '?')} files, last_update={st.get('last_update')}")
        lines.append("\n--- God nodes (most-connected) ---")
        for g in ov["god_nodes"]:
            lines.append(f"  • {g['label']:40}  degree={g['degree']}  "
                         f"(in={g['in_degree']}, out={g['out_degree']})  "
                         f"{g.get('rel_path') or g.get('file', '')}")
        lines.append(f"\n--- Communities ({len(ov['communities'])}) ---")
        for c in ov["communities"][:10]:
            sample = ", ".join(c["members_sample"][:5])
            more = "" if c["size"] <= 5 else f", +{c['size'] - 5} more"
            lines.append(f"  [{c['id']}] {c['name']!r}  size={c['size']}  "
                         f"langs={c['by_language']}  members: {sample}{more}")
        return GraphQueryResult(True, op, "\n".join(lines),
                                _envelope(ov, op, source))

    if op == "surprising_connections":
        surprises = manager.surprising_connections(source, top_n=top_n)
        payload = {"operation": op, "source": source,
                   "count": len(surprises), "connections": surprises}
        if not surprises:
            return GraphQueryResult(
                True, op, f"No surprising connections detected in {source!r}.",
                payload,
            )
        lines = [f"Top {len(surprises)} bridge edges in {source!r} (by betweenness):"]
        for s in surprises:
            lines.append(
                f"  • {s['source_label']!r} --{s['relation']}--> {s['target_label']!r}  "
                f"betweenness={s['betweenness']}"
            )
        return GraphQueryResult(True, op, "\n".join(lines), payload)

    if op == "status":
        st = manager.graph_status(source)
        lines = [f"=== Graph status for {source!r} ==="]
        lines.append(f"Schema version:    {st['schema_version']}")
        lines.append(f"Nodes:             {st['nodes']}")
        lines.append(f"Edges:             {st['edges']}")
        lines.append(f"Files indexed:     {st['files_indexed']}")
        lines.append(f"Raw calls pending: {st['raw_calls_pending']}")
        lines.append(f"Raw inherits pending: {st.get('raw_inherits_pending', 0)}")
        lines.append(f"Last update:       {st['last_update']}")
        lines.append(f"Last full rebuild: {st['last_full_rebuild']}")
        lines.append(f"By language: {st['by_language']}")
        lines.append(f"By kind:     {st['by_kind']}")
        lines.append(f"By relation: {st['by_relation']}")
        return GraphQueryResult(True, op, "\n".join(lines),
                                _envelope(st, op, source))

    if op in STRUCTURE_OPS:
        # Cycles, flows, rules, matrix (graph/structure.py): read off the
        # graph held still, with the source's root for its paths.
        from .structure import run as run_structure
        backend = manager.get(source) if hasattr(manager, "get") else manager.backends[source]
        layer = getattr(backend, "graph", None)
        if layer is None:
            return _error(f"source {source!r} has no graph")
        try:
            with layer.reading(60.0) as G:
                text, payload = run_structure(G, backend.source_config["path"], op, source, symbol=symbol,
                                              depth=depth, limit=limit if limit != 50 else 10)
        except ValueError as e:
            return _error(str(e))
        return GraphQueryResult(True, op, text, _envelope(payload, op, source))

    return _error(
        f"unknown operation {operation!r}. Valid operations: "
        f"{', '.join(OPERATIONS)}."
    )


def run_graph_query(manager, source: str, operation: str, **kwargs) -> str:
    """Text-only façade over `query_graph`, for the MCP tool."""
    return query_graph(manager, source, operation, **kwargs).text
