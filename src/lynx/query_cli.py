"""Retrieval and navigation subcommands — the CLI face of the MCP tools
that answer questions about indexed code.

Until these existed the CLI could search and manage, but the ten tools an
agent uses to actually navigate a codebase — find a definition, list
usages, describe a symbol, compute a blast radius — had no terminal
equivalent. Anyone without an MCP client, and any script, was locked out
of most of what Lynx does.

Two rules hold the two surfaces together:

  - **Names map 1:1.** `find_definition` is `lynx find-definition`. Nobody
    should have to translate between the tool table and `--help`.
  - **Rendering is shared, never copied.** Every command calls the same
    `manager.*` method and the same `_format_*` renderer the MCP tool
    calls, so the terminal shows byte-for-byte what the model receives. A
    formatting fix lands in both at once; there is no second copy to
    forget.

`--json` on every command emits the raw structure behind that text —
exactly one object on stdout, always carrying `ok`, `operation` and
`source`, so a script never has to tell "no output" apart from "output
saying no". Implementations live here rather than in `cli.py` to keep the
argparse wiring readable; `cli.py` lazy-imports this module so `lynx
serve` never pays for it.
"""
from __future__ import annotations

import sys
from typing import Optional

from ._format import (
    _format_definition_results,
    _format_deep_response,
    _format_describe_symbol,
    _format_impact,
    _format_module_summary,
    _format_repo_overview,
    _format_change_risk,
    _format_dead_code,
    _format_doc_drift,
    _format_health,
    _format_history,
    _format_search_diff,
    _format_similar_results,
    _format_why,
    _format_recipe,
    _format_test_results,
    _format_usage_results,
)


# ----------------------------------------------------------------------
# Source resolution
# ----------------------------------------------------------------------


def _is_codebase(backend) -> bool:
    return getattr(backend, "type_name", None) == "codebase"


def _has_git(backend) -> bool:
    return (
        _is_codebase(backend)
        and bool(getattr(backend, "source_config", {})
                 .get("git_integration", {}).get("enabled"))
    )


def resolve_backend(manager, requested: Optional[str], predicate, kind: str):
    """Pick the source a command should run against. Returns `(name, error)`.

    Mirrors `server._resolve_source`: an explicit name is validated against
    the predicate, otherwise the single qualifying source is used and both
    zero and many are errors. Errors are returned, never printed-and-exited
    — the caller decides whether that becomes a line on stderr or a JSON
    object, which is the whole reason `--json` can promise an object in
    every case.
    """
    candidates = [n for n, b in manager.backends.items() if predicate(b)]
    if not candidates:
        return None, f"no {kind} is configured."
    if requested:
        if requested not in manager.backends:
            return None, (f"unknown source {requested!r}. "
                          f"Available: {list(manager.backends)}")
        if requested not in candidates:
            return None, f"source {requested!r} is not a {kind}."
        return requested, None
    if len(candidates) == 1:
        return candidates[0], None
    return None, (f"multiple sources qualify ({candidates}); "
                  f"specify --source NAME")


# ----------------------------------------------------------------------
# Shared plumbing
# ----------------------------------------------------------------------


class _Ctx:
    """Everything a command needs after the boilerplate has run."""

    def __init__(self, manager, source, as_json):
        self.manager = manager
        self.source = source
        self.as_json = as_json


def _prepare(args, build_manager, muted, predicate, kind, operation):
    """Build the manager and resolve the source, or report why not.

    Returns `(ctx, exit_code)`; exactly one of them is None.
    """
    from .cli import _emit_json

    as_json = bool(getattr(args, "as_json", False))
    with muted(as_json):
        _config, manager = build_manager(getattr(args, "config", None))
    source, err = resolve_backend(
        manager, getattr(args, "source", None), predicate, kind,
    )
    if err:
        if as_json:
            _emit_json({"ok": False, "operation": operation,
                        "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return None, 2
    return _Ctx(manager, source, as_json), None


def _deliver(ctx, operation, text, data) -> int:
    from .cli import _emit_json

    if ctx.as_json:
        _emit_json({"ok": True, "operation": operation,
                    "source": ctx.source, **data})
    else:
        print(text)
    return 0


def _failed(ctx, operation, exc) -> int:
    """An unexpected error from the manager. The MCP tools turn these into
    an `Error: ...` string for the model; the CLI owes a script the same
    guarantee it makes everywhere else — one object, non-zero exit."""
    from .cli import _emit_json

    msg = f"{type(exc).__name__}: {exc}"
    if ctx.as_json:
        _emit_json({"ok": False, "operation": operation,
                    "source": ctx.source, "error": msg})
    else:
        print(f"error: {msg}", file=sys.stderr)
    return 1


# ----------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------


def _cmd_deep_search(args, build_manager, muted) -> int:
    """Multi-query escalation search. Mirrors the `deep_search` tool,
    including the single-source-only restriction on --mode."""
    from .cli import _emit_json

    operation = "deep_search"
    as_json = bool(getattr(args, "as_json", False))
    with muted(as_json):
        config, manager = build_manager(getattr(args, "config", None))

    names = [n for n in (args.source or []) if n]
    unknown = [n for n in names if n not in manager.backends]
    if unknown:
        err = (f"unknown source(s) {unknown}. "
               f"Available: {list(manager.backends)}")
        if as_json:
            _emit_json({"ok": False, "operation": operation,
                        "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2

    top_k = args.top_k if args.top_k is not None else config.search.default_top_k
    filters = dict(file_glob=args.glob, extensions=args.ext,
                   path_contains=args.path_contains)
    single = names[0] if len(names) == 1 else None
    try:
        with muted(as_json):
            if single is None:
                response = manager.deep_search_all(
                    queries=args.queries, top_k=top_k,
                    min_score=args.min_score, min_results=args.min_results,
                    only=names or None, **filters,
                )
                label = "all sources" if not names else f"sources {names}"
            else:
                response = manager.deep_search(
                    single, queries=args.queries, top_k=top_k, mode=args.mode,
                    min_score=args.min_score, min_results=args.min_results,
                    return_all_variants=args.return_all_variants, **filters,
                )
                label = f"source {single!r}"
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        if as_json:
            _emit_json({"ok": False, "operation": operation,
                        "source": single, "error": msg})
        else:
            print(f"error: {msg}", file=sys.stderr)
        return 1

    meta_parts = []
    if args.mode and single is not None:
        meta_parts.append(f"mode={args.mode!r}")
    if args.glob:
        meta_parts.append(f"file_glob={args.glob!r}")
    if args.ext:
        meta_parts.append(f"extensions={list(args.ext)!r}")
    if args.path_contains:
        meta_parts.append(f"path_contains={args.path_contains!r}")
    meta_suffix = f" ({', '.join(meta_parts)})" if meta_parts else ""

    if as_json:
        _emit_json({"ok": True, "operation": operation,
                    "source": single, "sources": names or None,
                    "queries": args.queries, **response})
        return 0
    print(_format_deep_response(response, args.queries, label, meta_suffix))
    return 0


def _cmd_find_definition(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _is_codebase,
                       "codebase source", "find_definition")
    if ctx is None:
        return rc
    try:
        results = ctx.manager.find_definition(ctx.source, args.symbol,
                                              limit=args.limit)
    except Exception as e:
        return _failed(ctx, "find_definition", e)
    return _deliver(ctx, "find_definition",
                    _format_definition_results(args.symbol, results),
                    {"symbol": args.symbol, "count": len(results),
                     "results": results})


def _cmd_find_usages(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _is_codebase,
                       "codebase source", "find_usages")
    if ctx is None:
        return rc
    try:
        results = ctx.manager.find_usages(ctx.source, args.symbol,
                                          limit=args.limit)
    except Exception as e:
        return _failed(ctx, "find_usages", e)
    return _deliver(ctx, "find_usages",
                    _format_usage_results(args.symbol, results),
                    {"symbol": args.symbol, "count": len(results),
                     "results": results})


def _cmd_find_tests_for(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _is_codebase,
                       "codebase source", "find_tests_for")
    if ctx is None:
        return rc
    try:
        results = ctx.manager.find_tests_for(
            ctx.source, args.symbol, limit=args.limit,
            test_path_pattern=args.test_path_pattern,
        )
    except Exception as e:
        return _failed(ctx, "find_tests_for", e)
    return _deliver(ctx, "find_tests_for",
                    _format_test_results(args.symbol, results),
                    {"symbol": args.symbol, "count": len(results),
                     "results": results})


def _cmd_find_similar(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _is_codebase,
                       "codebase source", "find_similar")
    if ctx is None:
        return rc

    snippet = args.snippet
    if args.file:
        # A snippet on a shell command line is painful to quote and loses
        # its indentation; pointing at a file is the terminal-native way.
        from pathlib import Path
        try:
            snippet = Path(args.file).expanduser().read_text(
                encoding="utf-8-sig", errors="replace")
        except OSError as e:
            return _failed(ctx, "find_similar", e)
    if not snippet or not snippet.strip():
        return _failed(ctx, "find_similar",
                       ValueError("empty snippet: pass code as the argument "
                                  "or point --file at a readable file"))
    try:
        results = ctx.manager.find_similar(ctx.source, snippet,
                                           top_k=args.top_k)
    except Exception as e:
        return _failed(ctx, "find_similar", e)
    return _deliver(ctx, "find_similar", _format_similar_results(results),
                    {"count": len(results), "results": results})


def _cmd_describe_symbol(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _is_codebase,
                       "codebase source", "describe_symbol")
    if ctx is None:
        return rc
    try:
        data = ctx.manager.describe_symbol(
            ctx.source, args.symbol,
            file=getattr(args, "file", None),
            callers_limit=args.callers_limit,
            callees_limit=args.callees_limit,
            tests_limit=args.tests_limit,
        )
    except Exception as e:
        return _failed(ctx, "describe_symbol", e)
    return _deliver(ctx, "describe_symbol",
                    _format_describe_symbol(args.symbol, data),
                    {"symbol": args.symbol, **data})


def _cmd_impact(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _is_codebase,
                       "codebase source", "impact")
    if ctx is None:
        return rc
    try:
        data = ctx.manager.impact_of(ctx.source, args.symbol,
                                     max_depth=args.max_depth,
                                     tests_limit=args.tests_limit)
    except Exception as e:
        return _failed(ctx, "impact", e)
    return _deliver(ctx, "impact", _format_impact(args.symbol, data),
                    {"symbol": args.symbol, **data})


def _cmd_repo_overview(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _is_codebase,
                       "codebase source", "repo_overview")
    if ctx is None:
        return rc
    try:
        data = ctx.manager.repo_overview(ctx.source)
    except Exception as e:
        return _failed(ctx, "repo_overview", e)
    return _deliver(ctx, "repo_overview", _format_repo_overview(data), data)


def _cmd_module_summary(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _is_codebase,
                       "codebase source", "module_summary")
    if ctx is None:
        return rc
    try:
        data = ctx.manager.module_summary(ctx.source, args.file,
                                          limit=args.limit)
    except Exception as e:
        return _failed(ctx, "module_summary", e)
    return _deliver(ctx, "module_summary",
                    _format_module_summary(args.file, data),
                    {"file": args.file, **data})


def _cmd_search_diff(args, build_manager, muted) -> int:
    ctx, rc = _prepare(args, build_manager, muted, _has_git,
                       "git-enabled codebase source", "search_diff")
    if ctx is None:
        return rc
    try:
        data = ctx.manager.search_diff(ctx.source, args.query,
                                       base=args.base, top_k=args.top_k)
    except Exception as e:
        return _failed(ctx, "search_diff", e)
    return _deliver(ctx, "search_diff", _format_search_diff(ctx.source, data),
                    {"query": args.query, **data})


class _GitOnly:
    """What `lynx history` and `lynx change-risk` read: each source's path,
    the folder of its index, git and the graph on disk, with no index
    opened. Git answers in a second what loading the index of a
    1.4-million-line library took 90 seconds to get to."""

    def __init__(self, config):
        from pathlib import Path
        from types import SimpleNamespace
        self.backends = {
            name: SimpleNamespace(type_name=cfg.get("type"), source_config=cfg,
                                  storage_dir=Path(config.storage_path) / name)
            for name, cfg in config.sources.items()
        }

    def history(self, source, target="", days=180):
        from .history import GitHistory, store_for
        b = self.backends[source]
        return GitHistory(b.source_config["path"], store_for(b.storage_dir)).summary(target, days=days)

    def recipe(self, source, like):
        import os
        from .recipes import file_recipe, recipe
        root = self.backends[source].source_config["path"]
        if "/" in like.replace("\\", "/") or os.path.isfile(os.path.join(root, like)):
            return file_recipe(root, like)
        return recipe(self._graph(source), root, like)

    def why(self, source, target=""):
        from .decisions import why
        from .history import GitHistory, store_for
        b = self.backends[source]
        cfg = b.source_config
        git = (cfg.get("git_integration") or {}).get("enabled")
        history = GitHistory(cfg["path"], store_for(b.storage_dir)) if git else None
        return why(cfg["path"], target, history=history, G=self._graph(source) if target else None)

    def _graph(self, source):
        b = self.backends[source]
        cfg = b.source_config
        if not ((cfg.get("graph") or {}).get("enabled") and (b.storage_dir / "graph" / "nodes.json").exists()):
            return None
        from .graph import GraphLayer
        # A follower reads the graph on disk and never builds or writes it.
        return GraphLayer(storage_dir=b.storage_dir / "graph", codebase_path=cfg["path"],
                          supported_extensions=cfg["supported_extensions"],
                          ignored_path_fragments=cfg.get("ignored_path_fragments") or [],
                          ignored_globs=cfg.get("ignored_globs") or (), follower=True).graph

    def _coverage(self, source):
        """The coverage report imported for a source (lynx/coverage.py), or None."""
        from .coverage import Coverage, store_for
        b = self.backends[source]
        return Coverage(store_for(b.storage_dir), b.source_config["path"]) or None

    def change_risk(self, source, base=None):
        from .change_risk import assess
        from .history import GitHistory, store_for
        b = self.backends[source]
        return assess(b.source_config["path"], self._graph(source),
                      GitHistory(b.source_config["path"], store_for(b.storage_dir)), base,
                      coverage=self._coverage(source))

    def doc_drift(self, source, target="", include_possible=False, limit=200):
        from .doc_drift import doc_drift_of
        from .vendor_docs import dump_dirs, index_for
        b = self.backends[source]
        return doc_drift_of(b.source_config, target=target, limit=limit, include_possible=include_possible,
                            vendor=index_for(dump_dirs(b.storage_dir.parent)))

    def dead_code(self, source, target="", include_low=False, limit=100):
        from .dead_code import dead_code_of
        G = self._graph(source)
        if G is None:
            raise ValueError(f"source {source!r} has no graph on disk: dead code needs it")
        return dead_code_of(G, self.backends[source].source_config, target=target,
                            include_low=include_low, limit=limit)

    def health(self, source, target="", days=180, limit=20, view="hotspots", mark=None):
        import contextlib
        from .coverage import tested
        from .findings import Store
        from .health import report
        from .history import GitHistory, store_for
        b = self.backends[source]
        G = self._graph(source)
        if G is None:
            raise ValueError(f"source {source!r} has no graph on disk: health needs the branches it counts")
        root = b.source_config["path"]
        cov = self._coverage(source)
        return report(lambda: contextlib.nullcontext(G), root, GitHistory(root, store_for(b.storage_dir)),
                      Store(b.storage_dir), target=target, days=days, limit=limit, view=view, mark=mark,
                      tested=lambda g: tested(g, root, cov),
                      dead_code=lambda t: self.dead_code(source, t, limit=500),
                      runtime=_runtime_load(b.storage_dir))


def _runtime_load(storage_dir):
    from .runtime import load, store_for
    return load(store_for(storage_dir))


def _cmd_history(args, build_manager, muted) -> int:
    from .cli import _emit_json, _load_config_or_exit

    as_json = bool(getattr(args, "as_json", False))
    manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _has_git,
                                  "git-enabled codebase source")
    if err:
        if as_json:
            _emit_json({"ok": False, "operation": "history", "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2
    ctx = _Ctx(manager, source, as_json)
    try:
        data = manager.history(source, args.target, days=args.days)
    except Exception as e:
        return _failed(ctx, "history", e)
    return _deliver(ctx, "history", _format_history(source, data), data)


def _cmd_change_risk(args, build_manager, muted) -> int:
    from .cli import _emit_json, _load_config_or_exit

    as_json = bool(getattr(args, "as_json", False))
    with muted(as_json):
        manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _has_git,
                                  "git-enabled codebase source")
    if err:
        if as_json:
            _emit_json({"ok": False, "operation": "change_risk", "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2
    ctx = _Ctx(manager, source, as_json)
    try:
        with muted(as_json):
            data = manager.change_risk(source, base=args.base)
    except Exception as e:
        return _failed(ctx, "change_risk", e)
    return _deliver(ctx, "change_risk", _format_change_risk(source, data), data)


def _cmd_dead_code(args, build_manager, muted) -> int:
    from .cli import _emit_json, _load_config_or_exit

    as_json = bool(getattr(args, "as_json", False))
    with muted(as_json):
        manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _is_codebase, "codebase source")
    if err:
        if as_json:
            _emit_json({"ok": False, "operation": "dead_code", "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2
    ctx = _Ctx(manager, source, as_json)
    try:
        with muted(as_json):
            data = manager.dead_code(source, args.target, include_low=args.all, limit=args.limit)
    except Exception as e:
        return _failed(ctx, "dead_code", e)
    return _deliver(ctx, "dead_code", _format_dead_code(source, data), data)


def _cmd_doc_drift(args, build_manager, muted) -> int:
    from .cli import _emit_json, _load_config_or_exit

    as_json = bool(getattr(args, "as_json", False))
    with muted(as_json):
        manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _is_codebase, "codebase source")
    if err:
        if as_json:
            _emit_json({"ok": False, "operation": "doc_drift", "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2
    ctx = _Ctx(manager, source, as_json)
    try:
        data = manager.doc_drift(source, args.target, include_possible=args.all, limit=args.limit)
    except Exception as e:
        return _failed(ctx, "doc_drift", e)
    return _deliver(ctx, "doc_drift", _format_doc_drift(source, data), data)


def _cmd_why(args, build_manager, muted) -> int:
    from .cli import _emit_json, _load_config_or_exit

    as_json = bool(getattr(args, "as_json", False))
    with muted(as_json):
        manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _is_codebase, "codebase source")
    if err:
        if as_json:
            _emit_json({"ok": False, "operation": "why", "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2
    ctx = _Ctx(manager, source, as_json)
    if getattr(args, "add", None) is not None:
        from .decisions import add
        try:
            rel = add(manager.backends[source].source_config["path"], title=args.add,
                      decision=args.decision or "", context=args.context or "",
                      alternatives=args.alternative or [], consequences=args.consequence or [],
                      scope=args.scope or [], status=args.status, folder=args.folder)
        except (ValueError, OSError) as e:
            return _failed(ctx, "why", e)
        return _deliver(ctx, "why", f"wrote {rel}. It is background until it is committed: commit it "
                                          f"with the change it explains.", {"added": rel})
    try:
        data = manager.why(source, args.target)
    except Exception as e:
        return _failed(ctx, "why", e)
    rc = _deliver(ctx, "why", _format_why(source, data), data)
    counts = data.get("counts") or {}
    if getattr(args, "check", False) and rc == 0 and (counts.get("stale") or counts.get("needs review")):
        return 1
    return rc


def _cmd_recipe(args, build_manager, muted) -> int:
    from .cli import _emit_json, _load_config_or_exit

    as_json = bool(getattr(args, "as_json", False))
    with muted(as_json):
        manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _has_git,
                                  "git-enabled codebase source")
    if err:
        if as_json:
            _emit_json({"ok": False, "operation": "recipe", "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2
    ctx = _Ctx(manager, source, as_json)
    try:
        data = manager.recipe(source, args.like)
    except Exception as e:
        return _failed(ctx, "recipe", e)
    return _deliver(ctx, "recipe", _format_recipe(source, data), data)


def _cmd_health(args, build_manager, muted) -> int:
    from .cli import _emit_json, _load_config_or_exit

    as_json = bool(getattr(args, "as_json", False))
    with muted(as_json):
        manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _has_git,
                                  "git-enabled codebase source")
    if err:
        if as_json:
            _emit_json({"ok": False, "operation": "health", "source": None, "error": err})
        else:
            print(f"error: {err}", file=sys.stderr)
        return 2
    ctx = _Ctx(manager, source, as_json)
    try:
        with muted(as_json):
            data = manager.health(source, args.target, days=args.days, limit=args.limit,
                                  view=getattr(args, "view", "hotspots"), mark=getattr(args, "mark", None))
    except Exception as e:
        return _failed(ctx, "health", e)
    return _deliver(ctx, "health", _format_health(source, data), data)


_DISPATCH = {
    "deep-search": _cmd_deep_search,
    "find-definition": _cmd_find_definition,
    "find-usages": _cmd_find_usages,
    "find-tests-for": _cmd_find_tests_for,
    "find-similar": _cmd_find_similar,
    "describe-symbol": _cmd_describe_symbol,
    "impact": _cmd_impact,
    "repo-overview": _cmd_repo_overview,
    "module-summary": _cmd_module_summary,
    "search-diff": _cmd_search_diff,
    "history": _cmd_history,
    "change-risk": _cmd_change_risk,
    "health": _cmd_health,
    "dead-code": _cmd_dead_code,
    "doc-drift": _cmd_doc_drift,
    "why": _cmd_why,
    "recipe": _cmd_recipe,
}

# The commands this module serves, for `cli.py` to route on without
# importing it (which would cost every `lynx serve` the import).
COMMANDS = tuple(_DISPATCH)


def dispatch(command: str, args, build_manager, muted) -> int:
    """Route one of `COMMANDS` to its implementation.

    `build_manager` and `muted` are injected rather than imported so this
    module doesn't import `cli` at module level — the dependency runs one
    way, and the commands stay unit-testable with a stub manager.
    """
    return _DISPATCH[command](args, build_manager, muted)
