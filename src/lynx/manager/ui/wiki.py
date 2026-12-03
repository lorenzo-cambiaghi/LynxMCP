"""The Wiki page of LynxManager: a page for each folder and file of a
codebase source with the graph, built from the code (lynx/wiki.py)."""
from __future__ import annotations

import sys
import threading
from typing import Optional

from fastapi import HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from .app import _get_manager

_LOCK = threading.Lock()


def _graph_sources(mgr) -> list:
    return sorted(name for name, b in mgr.backends.items() if getattr(b, "graph", None) is not None)


def _wiki(app, source: str):
    """The source's Wiki, built again when its graph changed."""
    from ...wiki import Wiki
    mgr = _get_manager(app)
    backend = mgr.get(source)
    layer = backend.graph
    cache = app.state.__dict__.setdefault("wiki", {})
    with _LOCK:
        got = cache.get(source)
        if got is not None and got[0] == (id(layer.graph), layer.version):
            return got[1]
        history = None
        git = (backend.source_config.get("git_integration") or {}).get("enabled")
        if git and hasattr(backend, "_git_history"):
            history = backend._git_history()
        decisions = []
        if hasattr(backend, "decisions"):
            try:
                decisions = backend.decisions()
            except Exception as e:  # no decisions is no reason for no wiki
                print(f"[wiki] {source}: no decisions ({e})", file=sys.stderr)
        index = None
        if history is not None:
            # Read before the graph is held: the watcher waits on it meanwhile.
            try:
                history.update()
                index = history.commit_index(days=180)
            except Exception as e:  # no history: no ranks
                print(f"[wiki] {source}: no history ({e})", file=sys.stderr)
                history = None
        with layer.reading(60.0) as G:
            w = Wiki(G, backend.source_config["path"], history, decisions, index=index)
            key = (id(G), layer.version)
        w.key = key
        cache[source] = (key, w)
        return w


def register(app) -> None:

    @app.get("/wiki", response_class=HTMLResponse)
    def wiki_page(request: Request, source: Optional[str] = Query(None), path: str = Query("")):
        mgr = _get_manager(app)
        names = _graph_sources(mgr) if mgr is not None else []
        page, error = None, None
        source = source if source in names else (names[0] if names else "")
        if source:
            try:
                layer = mgr.get(source).graph
                for _ in range(3):
                    w = _wiki(app, source)
                    # A page reads the graph (symbols, tests): held still
                    # meanwhile, and only by a wiki made from that graph (an
                    # update between the two would have dropped nodes).
                    with layer.reading(60.0):
                        if w.key == (id(layer.graph), layer.version):
                            page = w.page(path)
                            break
                else:
                    error = "The graph keeps changing; try again in a moment."
            except KeyError:
                raise HTTPException(status_code=404, detail=f"no folder or file {path!r} in {source}")
            except TimeoutError:
                error = "The graph is being rebuilt; try again in a moment."
        from ...wiki import references
        return app.state.templates.TemplateResponse(
            request, "wiki.html",
            {"graph_sources": names, "selected_source": source, "page": page, "error": error,
             "references": references,
             "crumbs": _crumbs(page["path"]) if page else [],
             "manager_error": app.state.manager_error,
             "config_path": str(app.state.config_path) if app.state.config_path else None},
        )


def _crumbs(path: str) -> list:
    parts = [p for p in path.split("/") if p]
    return [{"path": "/".join(parts[:i + 1]), "name": parts[i]} for i in range(len(parts))]
