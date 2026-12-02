"""The architecture map page and its JSON (see lynx/graph/architecture.py).

The page draws in the browser what these endpoints return: a view (the
children of one folder, laid out), the references behind one edge, the
details of one node, and a search over the folders and files.

The rolled-up graph is kept per source and rebuilt only when the graph has
changed: on a 1.4-million-line library rolling it up takes seconds, and a
view of it then takes a fraction of one.
"""
from __future__ import annotations

import os
import threading
from typing import Optional

from fastapi import HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from .app import _get_manager

_LOCK = threading.Lock()
# How long a request waits for a rebuild of the graph before it says so.
READ_WAIT = 10.0
_BUSY = "the graph is being rebuilt; try again in a moment"


def _graph_sources(mgr) -> list:
    return sorted(name for name, b in mgr.backends.items() if getattr(b, "graph", None) is not None)


def _rollup(app, source: Optional[str]):
    """The graph layer of `source` and its roll-up, built again only when
    the graph has changed since the last one. The roll-up reads the graph
    while the watcher holds still."""
    from ...graph.architecture import Rollup
    mgr = _get_manager(app)
    if mgr is None:
        raise HTTPException(status_code=503, detail=app.state.manager_error or "manager not initialized")
    names = _graph_sources(mgr)
    if not source:
        if not names:
            raise HTTPException(status_code=404, detail="no source has the code graph")
        source = names[0]
    if source not in names:
        raise HTTPException(status_code=404, detail=f"source {source!r} has no code graph")
    backend = mgr.get(source)
    layer = backend.graph
    cache = app.state.__dict__.setdefault("architecture", {})

    # An imported coverage report counts the tests measured, not inferred.
    coverage = backend.coverage() if hasattr(backend, "coverage") else None

    rules_file = os.path.join(backend.source_config["path"], ".lynx-rules.json")

    def key_of(G):
        # The layer's version, not the graph's size: counting the edges walks
        # every node, and fails while the watcher changes the graph. The rules
        # file and the coverage report can change with the graph unchanged.
        try:
            rules_at = os.path.getmtime(rules_file)
        except OSError:
            rules_at = None
        return (id(G), layer.version, (getattr(coverage, "data", None) or {}).get("imported_at"), rules_at)

    with _LOCK:
        # A roll-up already made serves the views without the graph, also
        # while a rebuild holds it.
        hit = cache.get(source)
        if hit is not None and hit[0] == key_of(layer.graph):
            return source, layer, hit[1]
        try:
            with layer.reading(READ_WAIT) as G:
                key = key_of(G)
                reached = backend.tested(G)[0] if coverage else None
                roll = Rollup(G, backend.source_config["path"], reached=reached)
                roll.violations = _violations(G, backend.source_config["path"])
        except TimeoutError:
            raise HTTPException(status_code=503, detail=_BUSY)
        cache[source] = (key, roll)
    return source, layer, roll


def _violations(G, root) -> dict:
    """(file, file) -> names of the rules of .lynx-rules.json the references
    between them break (graph/structure.py); a rules file that does not
    parse shows nothing on the map, and says why on the rules operation."""
    from ...graph.structure import violating_pairs
    try:
        return violating_pairs(G, root)
    except (OSError, ValueError):
        return {}


def _under(path: str, part: str) -> bool:
    """Whether `path` is `part` or lies inside it, segment by segment (`app`
    holds `app/x.py`, not `apple.py`); an empty part holds everything."""
    segs = [s for s in part.split("/") if s]
    return path.split("/")[:len(segs)] == segs


def mark_rules(edges: list, pairs: dict, roll) -> None:
    """Name on each edge of a view the rules its references break: a pair of
    files under its two parts, whatever the part is (a folder, a group of
    loose files, a group by name). A name outside the source is matched by
    its path."""
    if not pairs:
        return
    files: dict = {}

    def under(part):
        got = files.get(part)
        if got is None:
            got = files[part] = set(roll.files_under(part)) if part in roll.tree else set()
        return got

    for e in edges:
        a, b = under(e["a"]), under(e["b"])
        names = set()
        for (fa, fb), rules in pairs.items():
            if (fa in a or _under(fa, e["a"])) and (fb in b or _under(fb, e["b"])):
                names |= rules
        if names:
            e["rule"] = sorted(names)


def _read(layer, fn):
    """`fn(G)` while the graph holds still: the references behind a line and
    the content of a file read nodes the watcher may be replacing."""
    try:
        with layer.reading(READ_WAIT) as G:
            return fn(G)
    except TimeoutError:
        raise HTTPException(status_code=503, detail=_BUSY)


def register(app) -> None:

    @app.get("/architecture", response_class=HTMLResponse)
    def architecture_page(request: Request, source: str = "", path: str = "", focus: str = ""):
        mgr = _get_manager(app)
        names = _graph_sources(mgr) if mgr is not None else []
        return app.state.templates.TemplateResponse(
            request, "architecture.html",
            {
                "graph_sources": names,
                "selected_source": source if source in names else (names[0] if names else ""),
                "start_path": path,
                "start_focus": focus,
                "manager_error": app.state.manager_error,
                "config_path": str(app.state.config_path) if app.state.config_path else None,
            },
        )

    @app.get("/api/architecture/view")
    def architecture_view(source: Optional[str] = Query(None), path: str = Query("")):
        source, _, roll = _rollup(app, source)
        try:
            out = roll.view(path)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no folder {path!r} in {source}")
        out["source"] = source
        mark_rules(out["edges"], getattr(roll, "violations", None) or {}, roll)
        return out

    @app.get("/api/architecture/edge")
    def architecture_edge(a: str, b: str, source: Optional[str] = Query(None),
                          limit: int = Query(200, ge=1, le=1000)):
        source, layer, roll = _rollup(app, source)
        try:
            return _read(layer, lambda G: roll.evidence(G, a, b, limit=limit))
        except KeyError as e:
            raise HTTPException(status_code=404, detail=f"no node {e.args[0]!r} in {source}")

    @app.get("/api/architecture/node")
    def architecture_node(id: str, source: Optional[str] = Query(None)):
        source, layer, roll = _rollup(app, source)
        if id not in roll.tree:
            raise HTTPException(status_code=404, detail=f"no node {id!r} in {source}")
        return _read(layer, lambda G: roll.details(G, id))

    @app.get("/api/architecture/overlay")
    def architecture_overlay(source: Optional[str] = Query(None), path: str = Query(""),
                             days: int = Query(180, ge=1, le=3650)):
        """The git history of each part of a view, for the map's colours.
        `available` is false, with the reason, when the source has no git."""
        source, _, roll = _rollup(app, source)
        backend = _get_manager(app).get(source)
        if not hasattr(backend, "history_index"):
            return {"available": False, "reason": "not a codebase source"}
        try:
            index = backend.history_index(days=days)
        except Exception as e:  # git off, not a repository, git missing
            return {"available": False, "reason": str(e)}
        try:
            out = roll.overlay(path, index)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no folder {path!r} in {source}")
        out["available"] = True
        return out

    @app.get("/api/architecture/search")
    def architecture_search(q: str = "", source: Optional[str] = Query(None)):
        source, _, roll = _rollup(app, source)
        return {"hits": roll.search(q)}
