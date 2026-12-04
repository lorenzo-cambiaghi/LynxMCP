"""Command-line entry point for lynx (multi-source).

Subcommands:
  serve           - run the MCP server (default if no command is given)
  build           - check every file of a source and re-index what changed
  reset           - wipe a source's index and rebuild it from scratch
  search          - run an ad-hoc search query against a source
  status          - show git state, last update time, config drift per source
  list-sources    - enumerate configured sources
  source          - add / remove a source in config.json (no web UI needed)
  graph           - build, query, inspect, or export the knowledge graph
  connect         - register Lynx in an AI client's MCP config (and the
                    Claude Code hooks); `--disconnect` undoes it
  update          - check for and install a newer Lynx
  manager         - setup wizard, doctor, extras installer, web UI
  migrate-config  - convert a v1 config.json to the v2 schema

Navigation commands, the MCP tools of the same name (see query_cli.py):
  find-definition, find-usages, find-tests-for, find-similar,
  describe-symbol, impact, repo-overview, module-summary, search-diff,
  deep-search

The package version is available via `--version` at the top level.

All subcommands (except migrate-config) accept `--config PATH` to override
the default config.json resolution chain (CLI flag > RAG_CONFIG_PATH env >
./config.json).

Subcommands that operate on a single source accept `--source NAME`. When
the config has exactly one source, the flag is optional and defaults to
that source; when there are multiple, it's required.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

# The argument surface lives in `cli_parser.py` — 660 lines of flag
# declarations that made this module hard to read for the handlers it is
# actually about. Re-exported under their old names: tests and any caller
# that reached for `cli._build_parser` keep resolving.
from .cli_parser import (  # noqa: F401 - re-exported for callers/tests
    _GRAPH_OPERATIONS,
    _SOURCE_TYPES,
    _add_query_parsers,
    _build_parser,
)


# ----------------------------------------------------------------------
# Subcommand: migrate-config (v1 → v2)
# ----------------------------------------------------------------------


def _cmd_migrate_config(args) -> int:
    """Read a v1 config.json and produce a v2 equivalent.

    v1 had a flat schema with `codebase_path` + per-codebase fields at the
    top level. v2 nests those under `sources.<name>`. Anything that wasn't
    in v1 falls back to the v2 defaults.
    """
    in_path = Path(args.input)
    if not in_path.is_file():
        print(f"[migrate] input file not found: {in_path}", file=sys.stderr)
        return 1

    try:
        # utf-8-sig: a v1 config hand-edited on Windows may carry a BOM, and
        # failing the migration on it would be a dead end — v1 is exactly the
        # config the user can no longer load any other way.
        raw = json.loads(in_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as e:
        print(f"[migrate] invalid JSON in {in_path}: {e}", file=sys.stderr)
        return 1

    if "sources" in raw and raw.get("config_version") == 2:
        print(
            f"[migrate] {in_path} already looks like a v2 config "
            "(has 'sources' and 'config_version': 2). Nothing to do.",
            file=sys.stderr,
        )
        return 0

    if "codebase_path" not in raw:
        print(
            f"[migrate] {in_path} does not look like a v1 config "
            "(no top-level 'codebase_path'). Aborting to avoid corrupting it.",
            file=sys.stderr,
        )
        return 1

    # Validate source name early — same regex as the loader.
    import re
    SOURCE_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,39}$")
    if not SOURCE_NAME_RE.match(args.source_name):
        print(
            f"[migrate] --source-name {args.source_name!r} is invalid. "
            "Allowed: letter followed by letters / digits / underscore (max 40).",
            file=sys.stderr,
        )
        return 1

    # Build the v2 structure.
    v2 = {
        "config_version": 2,
        "storage_path": raw.get("storage_path", "./rag_storage"),
        "loading_timeout_seconds": raw.get("loading_timeout_seconds", 600),
        "embedding": raw.get("embedding", {"model_name": "BAAI/bge-small-en-v1.5"}),
        "search": raw.get("search", {}),
        "sources": {
            args.source_name: {
                "type": "codebase",
                "path": raw["codebase_path"],
                "supported_extensions": raw.get("supported_extensions", [".py", ".md", ".txt"]),
                "ignored_path_fragments": raw.get("ignored_path_fragments", []),
                "watcher": raw.get("watcher", {"enabled": True, "debounce_seconds": 2.0}),
                "git_integration": raw.get("git_integration", {"enabled": True}),
            },
        },
    }

    # Default output: alongside the input as <stem>.v2.json
    out_path = Path(args.output) if args.output else in_path.with_name(in_path.stem + ".v2.json")
    out_path.write_text(json.dumps(v2, indent=2) + "\n", encoding="utf-8")

    print(f"[migrate] wrote v2 config to: {out_path}", file=sys.stderr)
    print(
        f"[migrate] review it, then either replace {in_path.name} or point "
        f"your launcher at the new file via --config or RAG_CONFIG_PATH.",
        file=sys.stderr,
    )
    print(
        "[migrate] NOTE: your existing 'rag_storage/' (built under v1) "
        f"is now at the wrong layout for v2. After replacing the config, "
        "delete rag_storage/ and run 'lynx build' to "
        "rebuild under the per-source storage layout.",
        file=sys.stderr,
    )
    return 0


# ----------------------------------------------------------------------
# Helpers shared by serve / build / search / status / list-sources
# ----------------------------------------------------------------------


def _load_config_or_exit(config_path):
    from .config import load_config
    return load_config(config_path=config_path)


def _resolve_source(args, config, allow_all: bool = False) -> str:
    """Pick a source name from --source or the config's first/only source.

    If `allow_all` is True, the literal string 'ALL' is returned untouched
    (used by `search --source ALL` for cross-source RRF).
    """
    requested = getattr(args, "source", None)
    available = list(config.sources.keys())

    if allow_all and requested == "ALL":
        return "ALL"

    if requested is not None:
        if requested not in config.sources:
            print(
                f"[cli] unknown source {requested!r}. Available: "
                f"{available}",
                file=sys.stderr,
            )
            sys.exit(1)
        return requested

    if len(available) == 1:
        return available[0]

    print(
        f"[cli] this command needs --source NAME (config has {len(available)} "
        f"sources: {available})",
        file=sys.stderr,
    )
    sys.exit(1)


def _build_manager(config_path, *, graph_only: bool = False):
    """Construct SourceManager synchronously. Used by build / search / status /
    list-sources. The MCP `serve` subcommand uses its own threaded loader."""
    config = _load_config_or_exit(config_path)
    # Decide HF offline mode BEFORE the heavy imports freeze the env flags.
    from .config import configure_hf_offline
    configure_hf_offline(config)
    from .source_manager import SourceManager
    return config, SourceManager(config, graph_only=graph_only)


# ----------------------------------------------------------------------
# Subcommand dispatch
# ----------------------------------------------------------------------


def _cmd_serve(args) -> int:
    path = getattr(args, "path", None)
    config_path = getattr(args, "config", None)
    if path is not None and config_path is not None:
        print(
            "[cli] error: --config cannot be combined with a positional PATH "
            "(use either `lynx serve PATH` for zero-config mode or "
            "`lynx serve --config FILE`).",
            file=sys.stderr,
        )
        return 2

    cfg = None
    if path is not None:
        from .config import build_zero_config
        graph_enabled = not getattr(args, "no_graph", False)
        try:
            cfg = build_zero_config(path, graph_enabled=graph_enabled)
        except ValueError as e:
            print(f"[cli] error: {e}", file=sys.stderr)
            return 2
        src_name = next(iter(cfg.sources))
        src_path = cfg.sources[src_name]["path"]
        print(
            f"[server] zero-config mode: source {src_name!r} -> {src_path} "
            f"(storage: {cfg.storage_path}, graph: {'on' if graph_enabled else 'off'})",
            file=sys.stderr,
        )

    from .server import run_server
    run_server(
        config_path=config_path,
        profile=getattr(args, "profile", None),
        sources=getattr(args, "sources", None),
        config=cfg,
        http_port=getattr(args, "http", None),
    )
    return 0


def _cmd_build(args) -> int:
    """Build or refresh a specific source.

    Always calls update(force=True). The pre-M2 behavior probed for an
    existing metadata.json and skipped update() on first install to avoid
    double-indexing, but that's now redundant: the SHA-256 cache (M2)
    makes the second update a fast no-op when nothing on disk has changed.

    Keeping it unconditional ALSO fixes a subtle bug for webdoc sources:
    their __init__ builds an empty index (no auto-fetch), so the "skip on
    first build" path would never trigger the actual crawl. Calling
    update(force=True) is the only entry point that fetches new doc pages.
    """
    config_path = getattr(args, "config", None)
    config = _load_config_or_exit(config_path)
    source_name = _resolve_source(args, config)
    _, manager = _build_manager(config_path)
    if source_name in getattr(manager, "broken", {}):
        info = manager.broken[source_name]
        if info.get("health") == "in_use":
            print(
                f"[cli] source {source_name!r} is busy: {info['error']}. "
                f"Stop the other Lynx process (usually `lynx serve`) and retry.",
                file=sys.stderr,
            )
        elif info.get("health") == "unverified":
            print(
                f"[cli] source {source_name!r} could not be verified "
                f"({info['error']}). Close any other running Lynx process and "
                f"retry; use `lynx reset --source {source_name}` only if it "
                f"persists.",
                file=sys.stderr,
            )
        else:
            print(
                f"[cli] source {source_name!r} has a corrupt index and can't be "
                f"incrementally built. Run `lynx reset --source {source_name}` to "
                f"wipe and rebuild it from scratch.",
                file=sys.stderr,
            )
        return 1
    from .errors import StoreNotOwnedError
    try:
        manager.update(source_name, force=True)
    except StoreNotOwnedError as e:
        # Reads are shared; writes are not. Another session is keeping this
        # index current, so building here would be both racy and pointless.
        print(f"[cli] {e}", file=sys.stderr)
        return 1
    print(f"Source {source_name!r} ready.")
    return 0


def _cmd_reset(args) -> int:
    """Wipe a source's index and rebuild it. The remedy for a corrupt /
    version-incompatible index — the data is disposable derived embeddings."""
    config = _load_config_or_exit(getattr(args, "config", None))
    if getattr(args, "all", False):
        targets = list(config.sources.keys())
    else:
        targets = [_resolve_source(args, config)]
    if not targets:
        print("[cli] no sources configured to reset", file=sys.stderr)
        return 1

    rebuild = not getattr(args, "no_rebuild", False)
    if not getattr(args, "yes", False) and sys.stdin.isatty():
        what = ", ".join(targets)
        verb = "wipe and rebuild" if rebuild else "wipe"
        if not _confirm(f"This will {verb} the index for [{what}]."):
            return 1

    from .errors import StoreNotOwnedError

    _, manager = _build_manager(getattr(args, "config", None))
    for name in targets:
        print(f"Resetting {name!r}: wiping index...", flush=True)
        try:
            status = manager.reset_source(name, rebuild=rebuild)
        except StoreNotOwnedError as e:
            # Not a failure to diagnose: another session is using the index,
            # and the message already says what to do about it.
            print(f"  {e}", file=sys.stderr)
            return 1
        except Exception as e:
            print(f"  failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        if rebuild:
            print(f"  rebuilt -> {status.get('chunk_count', 'n/a')} chunks. "
                  f"Source {name!r} ready.")
        else:
            print(f"  wiped. Run `lynx build --source {name}` to rebuild.")
    return 0


def _cmd_search(args) -> int:
    as_json = getattr(args, "as_json", False)
    with _muted_stdout(as_json):
        config, manager = _build_manager(getattr(args, "config", None))
    top_k = args.top_k if args.top_k is not None else config.search.default_top_k
    filters = dict(file_glob=args.glob, extensions=args.ext,
                   path_contains=args.path_contains)
    from .source_manager import with_identifiers
    args.query = with_identifiers(args.query, getattr(args, "identifiers", None))

    # A repeated --source fuses just those sources, the request-time way to
    # scope a query to a subset. One name, 'ALL', and omitting it keep
    # behaving exactly as before.
    requested = list(args.source or [])
    if len(requested) > 1:
        unknown = [n for n in requested if n not in config.sources]
        if unknown:
            msg = (f"unknown source(s) {unknown}. "
                   f"Available: {list(config.sources)}")
            if as_json:
                _emit_json({"ok": False, "operation": "search",
                            "source": None, "error": msg})
            else:
                print(f"[cli] {msg}", file=sys.stderr)
            return 2
        with _muted_stdout(as_json):
            results = manager.search_all(args.query, top_k=top_k,
                                         only=requested, **filters)
        return _render_search(args, results, f"sources {requested}",
                              requested, as_json,
                              manager.lexical_notice(requested))

    args.source = requested[0] if requested else None
    source_name = _resolve_source(args, config, allow_all=True)

    if source_name == "ALL":
        with _muted_stdout(as_json):
            results = manager.search_all(args.query, top_k=top_k, **filters)
        return _render_search(args, results, "all sources", None, as_json,
                              manager.lexical_notice())
    # --mode applies only to single-source search (cross-source uses RRF
    # over per-source default modes).
    with _muted_stdout(as_json):
        extra = {"mode": args.mode} if args.mode is not None else {}
        results = manager.search(source_name, args.query, top_k=top_k, **filters, **extra)
    return _render_search(args, results, f"source {source_name!r}",
                          source_name, as_json,
                          manager.lexical_notice([source_name]))


def _render_search(args, results, label, source, as_json, notice="") -> int:
    """Render search hits.

    Text goes through the same `_format_*` renderers the `search` MCP tool
    uses: the CLI used to carry its own thinner rendering (file, score, six
    raw lines), which meant the terminal showed strictly less than the
    model got — no symbol names, no line ranges to cite. One renderer, one
    thing to fix.
    """
    if as_json:
        payload = {"ok": True, "operation": "search", "source": source,
                   "query": args.query, "count": len(results),
                   "results": results}
        if notice:
            payload["notice"] = notice
        _emit_json(payload)
        return 0
    from ._format import (
        _build_filter_suffix, _format_outline_results, _format_search_results,
    )
    suffix = _build_filter_suffix(args.glob, args.ext, args.path_contains)
    fmt = (_format_outline_results if getattr(args, "outline", False)
           else _format_search_results)
    if notice:
        print(notice, end="\n\n")
    print(fmt(args.query, results, label, suffix))
    return 0


def _cmd_status(args) -> int:
    as_json = getattr(args, "as_json", False)
    with _muted_stdout(as_json):
        config, manager = _build_manager(getattr(args, "config", None))
    requested = getattr(args, "source", None)
    if requested is not None and requested not in config.sources:
        if as_json:
            _emit_json({"ok": False, "operation": "status", "source": requested,
                        "error": f"unknown source {requested!r}"})
        else:
            print(f"[cli] unknown source {requested!r}", file=sys.stderr)
        return 1
    if as_json:
        # The rows `list-sources` and the web UI show (broken sources
        # included, with their health), plus what only status says.
        rows = [r for r in manager.list_sources() if not requested or r.get("name") == requested]
        with _muted_stdout(True):
            for row in rows:
                backend = manager.backends.get(row.get("name"))
                if backend is None:
                    continue
                row["needs_update"] = bool(backend.needs_update()) if hasattr(backend, "needs_update") else False
                row["drift"] = backend.drift_status_text()
        _emit_json({"ok": True, "operation": "status", "sources": rows})
        return 0

    names = [requested] if requested else list(config.sources.keys())
    for name in names:
        if name in getattr(manager, "broken", {}):
            info = manager.broken[name]
            health = info.get("health", "corrupt")
            label = {
                "unverified": "UNVERIFIED (probe timed out)",
                "in_use": "IN USE (held by another Lynx process)",
            }.get(health, "CORRUPT INDEX")
            print(f"=== Source: {name} (type: {info['type']}) ===")
            print(f"Status:       {label}")
            if info.get("path"):
                print(f"Path:         {info['path']}")
            print(f"Error:        {info['error']}")
            if health == "in_use":
                print(f"Fix:          nothing to fix — the index is healthy and "
                      f"serving that process; stop `lynx serve` if you need it here")
            elif health == "unverified":
                print(f"Fix:          close other Lynx processes and retry; "
                      f"`lynx reset --source {name}` only if it persists")
            else:
                print(f"Fix:          lynx reset --source {name}")
            print()
            continue
        backend = manager.get(name)
        s = backend.status()
        needs = backend.needs_update() if hasattr(backend, "needs_update") else False
        print(f"=== Source: {name} (type: {s['type']}) ===")
        print(f"Status:       {'Needs update' if needs else 'Up to date'}")
        if not getattr(backend, "is_owner", True):
            print("Indexing:     another Lynx process owns this index and keeps "
                  "it current; searches here follow its updates")
        if s.get("path"):
            print(f"Path:         {s['path']}")
        print(f"Chunks:       {s.get('chunk_count', 'n/a')}")
        if s.get("last_commit"):
            print(f"Last commit:  {s['last_commit']}")
        print(f"Last update:  {s.get('last_update', 'Never')}")
        print()
        print(backend.drift_status_text())
        print()
    return 0


def _cmd_list_sources(args) -> int:
    as_json = getattr(args, "as_json", False)
    with _muted_stdout(as_json):
        config, manager = _build_manager(getattr(args, "config", None))
    if as_json:
        _emit_json({"ok": True, "operation": "list-sources", "sources": manager.list_sources()})
        return 0
    print(f"Sources ({len(manager.backends)}):")
    for status in manager.list_sources():
        line = f"  - {status['name']} (type: {status['type']}, chunks: {status.get('chunk_count', 'n/a')})"
        if status.get("path"):
            line += f"\n      path: {status['path']}"
        if status.get("drift_severity"):
            line += f"\n      drift: {status['drift_severity'].upper()}"
        print(line)
    return 0


# ----------------------------------------------------------------------
# Subcommand: source add / source remove
# ----------------------------------------------------------------------


def _normalize_extensions(raw) -> List[str]:
    """Accept `.cs`, `cs`, or `.CS` and store the lower-case dotted form the
    loader compares against. Order is preserved, duplicates dropped."""
    out: List[str] = []
    for ext in raw or []:
        ext = ext.strip().lower()
        if not ext:
            continue
        if not ext.startswith("."):
            ext = "." + ext
        if ext not in out:
            out.append(ext)
    return out


def _resolve_source_dir(raw: str):
    """Resolve and check a --path argument. Returns `(path, error_message)`.

    Checking here rather than leaving it to the loader is worth the
    duplication: the loader's failure arrives via the tempfile validation
    pass, so the user would see a generic "schema validation failed" where
    the real problem is a typo in a directory name.
    """
    path = Path(raw).expanduser()
    try:
        path = path.resolve()
    except OSError as e:
        return None, f"couldn't resolve --path {raw!r}: {e}"
    if not path.is_dir():
        return None, f"--path is not an existing directory: {path}"
    return path, None


def _confirm(what: str) -> bool:
    """Ask before a destructive step. A terminal that gives no answer (Git
    Bash reports a tty and then reads end of file; so does an agent's shell)
    counts as no, with the flag that skips the question."""
    try:
        answer = input(f"{what} Continue? [y/N] ")
    except EOFError:
        print()
        print("Aborted: no answer could be read. Pass --yes to go ahead without the question.")
        return False
    if answer.strip().lower() not in ("y", "yes"):
        print("Aborted.")
        return False
    return True


def _source_block_from_args(args, quiet: bool = False):
    """Turn `lynx source add` flags into a config.json source block.

    Returns `(block, error_message)`. Only keys the user actually set are
    emitted — everything else is left to the loader's defaults. That keeps
    config.json readable and means a future change of default still
    reaches sources added today.

    Errors are returned rather than printed so the caller can render them
    as text or as JSON; `quiet` suppresses the purely informational
    extension-detection line, which --json callers get in the block.
    """
    if args.block_json is not None:
        try:
            block = json.loads(args.block_json)
        except json.JSONDecodeError as e:
            return None, f"--block is not valid JSON: {e}"
        if not isinstance(block, dict):
            return None, (f"--block must be a JSON object describing one "
                          f"source, got {type(block).__name__}")
        return block, None

    stype = args.source_type
    if stype is None:
        return None, ("`lynx source add` needs --type "
                      f"({'|'.join(_SOURCE_TYPES)}) or --block JSON")

    path = None
    if stype in ("codebase", "pdf"):
        if not args.path:
            return None, f"--path DIR is required for --type {stype}"
        path, err = _resolve_source_dir(args.path)
        if err:
            return None, err

    if stype == "codebase":
        extensions = _normalize_extensions(args.ext)
        if not extensions:
            # The folder scan the web UI and `lynx serve PATH` run: the formats
            # Lynx reads, the engine's generated folders left out. The folders
            # to skip come from apply_codebase_defaults, as for the UI.
            from .config import scan_codebase
            extensions = scan_codebase(path)["extensions"]
            if not extensions:
                return None, (f"found no indexable files under {path}; pass "
                              f"--ext explicitly (e.g. --ext .py --ext .md).")
            if not quiet:
                print(f"[cli] detected extensions: {' '.join(extensions)}")
        block = {
            "type": "codebase",
            "path": str(path),
            "supported_extensions": extensions,
        }
        if args.ignore:
            block["ignored_path_fragments"] = list(args.ignore)
        watcher = {}
        if args.no_watcher:
            watcher["enabled"] = False
        if args.watcher_debounce is not None:
            watcher["debounce_seconds"] = args.watcher_debounce
        if watcher:
            block["watcher"] = watcher
        if args.no_git:
            block["git_integration"] = {"enabled": False}
        if getattr(args, "no_graph", False):
            block["graph"] = {"enabled": False}
        elif args.graph:
            block["graph"] = {"enabled": True}
        return block, None

    if stype == "webdoc":
        if not args.url:
            return None, "--url is required for --type webdoc"
        block = {"type": "webdoc", "url": args.url}
        if args.max_depth is not None:
            block["max_depth"] = args.max_depth
        if args.max_pages is not None:
            block["max_pages"] = args.max_pages
        if args.request_delay is not None:
            block["request_delay_seconds"] = args.request_delay
        if args.include_url:
            block["include_url_patterns"] = list(args.include_url)
        if args.exclude_url:
            block["exclude_url_patterns"] = list(args.exclude_url)
        if args.render_js:
            block["render_js"] = True
        if args.allow_cross_origin:
            block["same_origin_only"] = False
        return block, None

    # pdf
    block = {"type": "pdf", "path": str(path)}
    if args.no_recursive:
        block["recursive"] = False
    if args.file_glob:
        block["file_glob"] = args.file_glob
    if args.extractor:
        block["extractor"] = {"backend": args.extractor}
    if args.watcher:
        block["watcher"] = {"enabled": True}
    if args.watcher_debounce is not None:
        block.setdefault("watcher", {})["debounce_seconds"] = args.watcher_debounce
    return block, None


def _cmd_source(args) -> int:
    """Dispatch `lynx source add|remove`.

    Mutates config.json only — no index is touched (except `remove --purge`,
    and `add --build`). The write goes through the same validate-then-write
    helper as the web UI, so a rejected config leaves the file untouched.
    """
    sub = getattr(args, "source_command", None)
    if sub not in ("add", "remove"):
        print(
            "error: `lynx source` requires a sub-command (add|remove). "
            "Run `lynx source --help` for details.",
            file=sys.stderr,
        )
        return 2

    from .config import resolve_config_path
    config_path = resolve_config_path(getattr(args, "config", None))
    if not config_path.is_file():
        print(
            f"[cli] config file not found at {config_path}. Run "
            f"`lynx manager init` to create one, or pass --config PATH.",
            file=sys.stderr,
        )
        return 1

    if sub == "add":
        return _cmd_source_add(args, config_path)
    return _cmd_source_remove(args, config_path)


def _emit_json(payload) -> None:
    """Write one JSON object to stdout. Human-facing lines go to stderr in
    --json mode so the stream stays parseable by `jq` and friends."""
    print(json.dumps(payload, indent=2, default=str))


@contextlib.contextmanager
def _muted_stdout(enabled: bool = True):
    """Send everything written to fd 1 to fd 2 for the duration.

    Building a SourceManager imports llama_index, which prints "LLM is
    explicitly disabled. Using MockLLM." straight to stdout, and an index
    build logs its progress there too. Harmless in text mode, fatal for
    `--json | jq`: the JSON object stops being the only thing on stdout.
    `server.py` performs the same dance around the MCP stdio channel, for
    the same reason — the library writes below Python's logging, so
    redirecting the file descriptor is the only thing that catches it.
    """
    if not enabled:
        yield
        return
    sys.stdout.flush()
    saved = os.dup(1)
    try:
        os.dup2(2, 1)
        yield
    finally:
        # Flush before restoring, or output buffered while muted lands on
        # the real stdout afterwards — right in the middle of the JSON.
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os.dup2(saved, 1)
        os.close(saved)


def _cmd_source_add(args, config_path: Path) -> int:
    from .manager.sources import (
        add_source, load_config_dict, SOURCE_NAME_RE, SOURCE_NAME_HELP,
    )
    as_json = getattr(args, "as_json", False)

    def _fail(msg: str, code: int = 1) -> int:
        if as_json:
            _emit_json({"ok": False, "error": msg})
        else:
            print(f"[cli] {msg}", file=sys.stderr)
        return code

    # Check the name up front. `add_source` checks it again — it is the
    # contract both front-ends rely on — but building the block first would
    # mean a rejected name is reported only after a full folder walk.
    name = (args.name or "").strip()
    if not SOURCE_NAME_RE.match(name):
        return _fail(SOURCE_NAME_HELP)
    try:
        existing = load_config_dict(config_path).get("sources") or {}
    except Exception as e:
        return _fail(f"couldn't read {config_path}: {e}")
    if name in existing:
        return _fail(f"a source named {name!r} already exists in {config_path}.")

    block, err = _source_block_from_args(args, quiet=as_json)
    if err:
        return _fail(err, code=2)

    res = add_source(config_path, name, block)
    if not res.ok:
        return _fail(res.message)

    if not as_json:
        print(res.message)
        print(f"  config: {config_path}")
        if res.defaults_applied:
            print("  ignores: applied the default VCS/deps/build ignore list "
                  "(set ignored_path_fragments to override)")

    build_rc = 0
    built = None
    if args.build:
        # `name`, not `args.name`: add_source stored the stripped form, and
        # a build for a name that isn't in the config fails with "unknown
        # source" on the line right after reporting success.
        build_args = argparse.Namespace(
            config=getattr(args, "config", None), source=name,
        )
        # The build logs progress to stdout; in --json mode that would sit
        # in front of the object we're about to print.
        with _muted_stdout(as_json):
            build_rc = _cmd_build(build_args)
        built = build_rc == 0

    if as_json:
        payload = {
            "ok": build_rc == 0, "added": True, "name": name,
            "config": str(config_path),
            # What landed in the file, defaults included — reporting the
            # input instead would tell a script the source has no ignores
            # while config.json says otherwise.
            "block": res.written_block if res.written_block is not None else block,
            "defaults_applied": res.defaults_applied,
        }
        if built is not None:
            payload["built"] = built
            if not built:
                # An `ok: false` with no `error` was the one mute failure
                # left in the family.
                payload["error"] = (
                    f"source {name!r} was added, but indexing it failed "
                    f"(exit {build_rc}); see stderr, then retry with "
                    f"`lynx build --source {name}`"
                )
        _emit_json(payload)
    elif not args.build:
        print(f"  next:   lynx build --source {name}")
    return build_rc


def _cmd_source_remove(args, config_path: Path) -> int:
    as_json = getattr(args, "as_json", False)
    name = (args.name or "").strip()

    if not args.yes and sys.stdin.isatty():
        what = f"remove source {name!r} from {config_path}"
        if args.purge:
            what += " AND delete its index from disk"
        if not _confirm(f"This will {what}."):
            return 1

    from .manager.sources import remove_source
    res = remove_source(config_path, name, purge=args.purge)

    if as_json:
        _emit_json({
            "ok": res.ok,
            "name": name,
            "config": str(config_path),
            "purged_path": res.purged_path,
            **({} if res.ok else {"error": res.message}),
        })
        return 0 if res.ok else 1

    if not res.ok:
        # Includes the failed-purge case, where nothing was changed at all.
        print(f"[cli] {res.message}", file=sys.stderr)
        return 1

    print(res.message)
    if res.purged_path:
        print(f"  index wiped: {res.purged_path}")
    elif args.purge:
        print("  (no index directory on disk to remove)")
    else:
        print("  its index is still on disk — re-add the source to reuse it, "
              "or re-run with --purge to reclaim the space.")
    return 0


def _resolve_graph_source(manager, args):
    """Pick the source to operate on for `lynx graph ...`.

    Returns `(name, error_message)`. If --source is provided, validate it
    has the graph layer enabled; otherwise default to the single source
    with graph enabled, and report zero or more than one as an error.

    The error is returned rather than printed-and-exited so `graph query
    --json` can render it as an object like every other failure of that
    command. A helper that calls `sys.exit` leaves its caller no say in
    how the failure is reported — which is how the JSON mode came to emit
    an empty stdout with a non-zero exit and nothing to parse.
    """
    candidates = [
        n for n, b in manager.backends.items()
        if getattr(b, "graph", None) is not None
    ]
    if not candidates:
        return None, ("no source has the graph layer enabled. Add "
                      "`graph: { enabled: true }` to a codebase source's config.")
    if args.source:
        if args.source not in manager.backends:
            return None, (f"unknown source {args.source!r}. "
                          f"Available: {list(manager.backends)}")
        if args.source not in candidates:
            return None, f"source {args.source!r} has no graph layer enabled."
        return args.source, None
    if len(candidates) == 1:
        return candidates[0], None
    return None, (f"multiple sources have the graph layer enabled "
                  f"({candidates}); specify --source NAME")


def _cmd_graph(args) -> int:
    sub = getattr(args, "graph_command", None)
    if sub not in ("build", "status", "export", "query"):
        print("error: `lynx graph` requires a sub-command "
              "(build|status|export|query). "
              "Run `lynx graph --help` for details.", file=sys.stderr)
        return 2

    # Loading the manager pulls in llama_index, which greets stdout on
    # import. Mute it while there's a JSON object to keep clean.
    as_json = getattr(args, "as_json", False)
    with _muted_stdout(as_json):
        # Questions read the graph alone: a running `lynx serve` may hold the
        # vector store, and the embedding model took 24 s to load for nothing.
        config, manager = _build_manager(getattr(args, "config", None),
                                         graph_only=sub in ("query", "status"))

    if sub == "query":
        # Rendering is shared with the `graph_query` MCP tool, so without
        # --json the terminal shows exactly what an agent would receive.
        from .graph.dispatch import query_graph
        source, err = _resolve_graph_source(manager, args)
        if err:
            # Same shape and keys as every other --json failure of this
            # command: a script must never have to tell "no object" apart
            # from "an object saying no". `source` is null here because
            # resolving it IS the failure.
            if as_json:
                _emit_json({"ok": False, "operation": args.op, "source": None,
                            "error": err})
            else:
                print(f"error: {err}", file=sys.stderr)
            return 2
        try:
            with _muted_stdout(as_json):
                res = query_graph(
                    manager, source, args.op,
                    symbol=args.symbol,
                    target=args.target,
                    relation_filter=args.relation_filter,
                    depth=args.depth,
                    limit=args.limit,
                    max_hops=args.max_hops,
                    top_n=args.top_n,
                    min_community_size=args.min_community_size,
                )
        except Exception as e:
            # The MCP tool wraps this same dispatch in a try/except; without
            # this one, the CLI's --json contract (exactly one object on
            # stdout, always) died on the first unexpected error — empty
            # stdout, a traceback, nothing to parse.
            msg = f"{type(e).__name__}: {e}"
            if as_json:
                _emit_json({"ok": False, "operation": args.op,
                            "source": source, "error": msg})
            else:
                print(f"error: {msg}", file=sys.stderr)
            return 1
        if as_json:
            _emit_json({"ok": res.ok, **res.data})
        else:
            print(res.text)
        # ok=False means a usage problem (unknown op, missing --symbol).
        # An operation that ran and found nothing is a real answer: exit 0.
        return 0 if res.ok else 1

    if sub == "export":
        from pathlib import Path
        source, err = _resolve_graph_source(manager, args)
        if err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        if getattr(args, "symbol", None):
            mode, target = "symbol", args.symbol
        else:
            mode, target = "module", args.module
        res = manager.export_graph(source, mode, target, depth=getattr(args, "depth", 2))
        if res.get("empty"):
            print(f"Nothing to export: {res.get('reason')}", file=sys.stderr)
            return 1
        if getattr(args, "out", None):
            out_path = Path(args.out)
        else:
            from .config import reports_dir
            out_path = reports_dir(config) / res["suggested_name"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(res["content"], encoding="utf-8")
        print(f"Wrote self-contained graph view to {out_path}")
        return 0

    if sub == "build":
        source, err = _resolve_graph_source(manager, args)
        if err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        force = bool(getattr(args, "force", False))
        print(f"Rebuilding graph for source {source!r} (force={force})...")
        summary = manager.get(source).graph.rebuild(force=force)
        print(f"  candidates:       {summary['candidates']}")
        print(f"  added:            {summary['added']}")
        print(f"  changed:          {summary['changed']}")
        print(f"  removed:          {summary['removed']}")
        print(f"  unchanged:        {summary['unchanged']}")
        print(f"  extracted_files:  {summary['extracted_files']}")
        print(f"  nodes_total:      {summary['nodes_total']}")
        print(f"  edges_total:      {summary['edges_total']}")
        print(f"  resolved_x-file:  {summary['resolved_cross_file']}")
        return 0

    # status
    if args.source:
        source, err = _resolve_graph_source(manager, args)
        if err:
            print(f"error: {err}", file=sys.stderr)
            return 2
        sources = [source]
    else:
        sources = [
            n for n, b in manager.backends.items()
            if getattr(b, "graph", None) is not None
        ]
        if not sources:
            print("No source has the graph layer enabled.", file=sys.stderr)
            return 0
    for name in sources:
        st = manager.graph_status(name)
        print(f"=== Graph status: {name} ===")
        print(f"  schema_version:    {st['schema_version']}")
        print(f"  nodes:             {st['nodes']}")
        print(f"  edges:             {st['edges']}")
        print(f"  files_indexed:     {st['files_indexed']}")
        print(f"  raw_calls_pending: {st['raw_calls_pending']}")
        print(f"  last_update:       {st['last_update']}")
        print(f"  last_full_rebuild: {st['last_full_rebuild']}")
        print(f"  by_language:       {st['by_language']}")
        print(f"  by_kind:           {st['by_kind']}")
        print(f"  by_relation:       {st['by_relation']}")
        print()
    return 0


def _cmd_manager(args) -> int:
    """Dispatch the `lynx manager <cmd>` sub-namespace.

    Lazy-import the manager package so users who never run a `lynx
    manager *` command don't pay its import cost (FastAPI alone is
    ~300ms cold).
    """
    sub = getattr(args, "manager_command", None)
    if sub is None:
        print(
            "error: `lynx manager` requires a sub-command "
            "(init | doctor | install | feedback | ui).\n"
            "Run `lynx manager --help` for details.",
            file=sys.stderr,
        )
        return 2
    from .manager import cli as manager_cli
    return manager_cli.dispatch(sub, args)


def _cmd_query(args) -> int:
    """Route the retrieval / navigation subcommands.

    Lazy-imported so `lynx serve` and the config-only commands never pay
    for the formatting layer, and injected with the two CLI helpers rather
    than letting `query_cli` import this module back.
    """
    from . import query_cli
    return query_cli.dispatch(args.command, args, _build_manager,
                              _muted_stdout)


def _cmd_connect(args) -> int:
    """Wire Lynx into a supported AI editor's MCP config safely (with .bak)."""
    from .client_connector import (
        connect_client,
        disconnect_client,
        inspect_all_clients,
    )
    from .config import resolve_config_path

    as_json = getattr(args, "as_json", False)
    client_key = getattr(args, "client", None)

    if not client_key:
        statuses = inspect_all_clients()
        if as_json:
            _emit_json([
                {
                    "key": st.spec.key,
                    "label": st.spec.short_label,
                    "detected": st.detected,
                    "connected": st.connected,
                    "supports_auto_connect": st.spec.supports_auto_connect,
                    "config_path": str(st.config_path) if st.config_path else None,
                    "locations": list(st.locations),
                    "error": st.error,
                }
                for st in statuses
            ])
            return 0
        print("Supported AI clients:")
        for st in statuses:
            if not st.spec.supports_auto_connect:
                continue
            badge = "CONNECTED" if st.connected else ("detected" if st.detected else "not found")
            path_s = str(st.config_path) if st.config_path else "-"
            print(f"  {st.spec.key:<15} [{badge:<9}]  {path_s}")
            for where in st.locations:
                print(f"  {'':<15}  - {where}")
        print("\nRun `lynx connect <client>` (e.g. `lynx connect cursor --path .` or `lynx connect claude`).")
        return 0

    if getattr(args, "disconnect", False):
        res = disconnect_client(client_key)
        if as_json:
            _emit_json({"ok": res.ok, "client": res.client_key, "message": res.message,
                        "config_path": str(res.config_path) if res.config_path else None})
        else:
            stream = sys.stdout if res.ok else sys.stderr
            print(res.message, file=stream)
        return 0 if res.ok else 1

    repo_path = getattr(args, "path", None)
    cfg_arg = getattr(args, "config", None)
    url = getattr(args, "url", None)
    if (repo_path and cfg_arg) or (url and (repo_path or cfg_arg)):
        msg = ("--url cannot be combined with --path or --config: the server it names "
               "has its own." if url else "--config cannot be combined with --path.")
        if as_json:
            _emit_json({"ok": False, "error": msg})
        else:
            print(f"[cli] error: {msg}", file=sys.stderr)
        return 2

    resolved_repo = Path(repo_path).expanduser().resolve() if repo_path else None
    if resolved_repo is not None and not resolved_repo.is_dir():
        msg = f"path does not exist or is not a directory: {resolved_repo}"
        if as_json:
            _emit_json({"ok": False, "error": msg})
        else:
            print(f"[cli] error: {msg}", file=sys.stderr)
        return 2

    resolved_cfg = None
    if resolved_repo is None and not url:
        candidate = resolve_config_path(cfg_arg)
        if candidate.is_file():
            resolved_cfg = candidate
        elif cfg_arg is not None:
            msg = f"config file not found: {candidate}"
            if as_json:
                _emit_json({"ok": False, "error": msg})
            else:
                print(f"[cli] error: {msg}", file=sys.stderr)
            return 2
        else:
            # No config.json here: zero-config mode. Claude Code starts its MCP
            # servers inside the project it has open, so a literal "." gives
            # every project its own index. Other editors start them elsewhere
            # and get this folder's full path.
            from .client_connector import get_client_spec
            spec = get_client_spec(client_key)
            resolved_repo = Path(".") if spec is not None and spec.key == "claude" else Path.cwd().resolve()

    res = connect_client(
        client_key,
        config_path=resolved_cfg,
        repo_path=resolved_repo,
        profile=getattr(args, "profile", None),
        dry_run=getattr(args, "dry_run", False),
        hook=not getattr(args, "no_hook", False),
        distill=getattr(args, "distill", False),
        url=url,
    )
    if as_json:
        _emit_json({
            "ok": res.ok,
            "client": res.client_key,
            "message": res.message,
            "config_path": str(res.config_path) if res.config_path else None,
            "backup_path": str(res.backup_path) if res.backup_path else None,
            "dry_run": res.dry_run,
        })
    else:
        stream = sys.stdout if res.ok else sys.stderr
        print(res.message, file=stream)
        if res.dry_run and res.preview_json:
            print(res.preview_json)
    return 0 if res.ok else 1


def _cmd_distill(args) -> int:
    """`lynx distill -- <command>`: run it, print the distilled output, keep
    the rest (lynx/distill.py). Imports nothing else of Lynx."""
    from . import distill
    if args.hook:
        print(distill.hook(sys.stdin.read()))
        return 0
    if args.saved:
        print(distill.saved())
        return 0
    command = list(args.argv or [])
    if command[:1] == ["--"]:
        command = command[1:]
    return distill.run(command)


def _cmd_expand(args) -> int:
    from . import distill
    return distill.expand(args.ref, lines=args.lines, grep=args.grep)


def _cmd_runtime(args) -> int:
    """`lynx runtime [status | import FILE... | clear]`: profiles and timings
    tied to the graph's functions (lynx/runtime.py)."""
    from . import runtime as rt
    from .query_cli import _GitOnly, _is_codebase, resolve_backend

    as_json = bool(getattr(args, "as_json", False))
    manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _is_codebase, "codebase source")
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    b = manager.backends[source]
    store = rt.store_for(b.storage_dir)
    try:
        if args.action == "import":
            if not args.files:
                print("error: give the profiles or timing reports to import", file=sys.stderr)
                return 2
            G = manager._graph(source)
            if G is None:
                print(f"error: source {source!r} has no graph on disk: a profile is tied to its functions",
                      file=sys.stderr)
                return 2
            out = rt.import_reports(args.files, G, b.source_config["path"], store)
        elif args.action == "clear":
            store.unlink(missing_ok=True)
            out = {}
        else:
            out = rt.summary(rt.load(store))
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if as_json:
        _emit_json({"ok": True, "operation": "runtime", "source": source, **out})
        return 0
    if args.action == "clear":
        print(f"runtime evidence of {source!r} cleared.")
    elif not out:
        print(f"no runtime evidence for {source!r}: `lynx runtime import PROFILE...` (speedscope, collapsed stacks, "
              ".cpuprofile, pstats, JUnit XML, BenchmarkDotNet).")
    else:
        print(f"runtime evidence of {source!r} ({'/'.join(out.get('formats') or [])}, {out['unit']}): "
              f"{out['functions']} functions tied"
              + (f", {round(out['untied_share'] * 100)}% of the self time not tied to a function of the source"
                 if out.get("untied_share") else "") + ".")
        for h in out["hot"]:
            print(f"  {round(h['share'] * 100, 1):>5}%  {h['function']}  ({h['file']}; self {h['self']}, "
                  f"total {h['total']})")
        for t in out.get("slow_tests") or ():
            print(f"  test {t['test']}: {t['seconds']} s")
        for x in out.get("benchmarks") or ():
            print(f"  benchmark {x['benchmark']}: {round(x['mean_ns'] / 1000, 2)} us")
    return 0


def _cmd_wiki(args) -> int:
    """`lynx wiki [PATH]`: a page of the wiki built from the code (a folder
    or a file), or with --export every page as Markdown (lynx/wiki.py)."""
    from . import wiki as wk
    from .history import history_for
    from .query_cli import _GitOnly, _is_codebase, resolve_backend

    manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _is_codebase, "codebase source")
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    b = manager.backends[source]
    cfg = b.source_config
    G = manager._graph(source)
    if G is None:
        print(f"error: source {source!r} has no graph on disk: the wiki is built from it", file=sys.stderr)
        return 2
    history = history_for(cfg, b.storage_dir) \
        if (cfg.get("git_integration") or {}).get("enabled") else None
    try:
        from .decisions import read_decisions
        decisions = read_decisions(cfg["path"])
    except Exception:  # no decisions is no reason for no wiki
        decisions = []
    w = wk.Wiki(G, cfg["path"], history, decisions)
    if args.export:
        n = wk.export(w, args.export)
        print(f"wrote {n} pages of {source!r} to {args.export} (start at index.md)")
        return 0
    try:
        page = w.page(args.path or "")
    except KeyError:
        print(f"error: no folder or code file {args.path!r} in {source!r}", file=sys.stderr)
        return 2
    if args.as_json:
        _emit_json({"ok": True, "operation": "wiki", "source": source, **page})
    else:
        print(wk.render(page), end="")
    return 0


def _cmd_suspects(args) -> int:
    """`lynx suspects SYMPTOM`: the recent commits most likely to have
    brought a symptom (lynx/suspects.py); `--check` measures the ranking on
    the repository's own fix commits."""
    from . import suspects as sp

    root = args.path or os.getcwd()
    if not os.path.isdir(root):
        print(f"error: not a folder: {root}", file=sys.stderr)
        return 2
    try:
        if args.check:
            out = sp.check(root, sample=args.sample, commit_language=args.commit_language)
            text = sp.render_check(out)
        else:
            symptom = " ".join(args.symptom or [])
            if args.file:
                symptom += "\n" + (sys.stdin.read() if args.file == "-" else
                                   Path(args.file).read_text(encoding="utf-8", errors="replace"))
            if not symptom.strip():
                print("error: give the symptom: an error message, a stack trace (--file), a test name",
                      file=sys.stderr)
                return 2
            out = sp.suspects(root, symptom, days=args.days, limit=args.limit)
            text = sp.render(out)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.as_json:
        _emit_json({"ok": True, "operation": "suspects", **out})
    else:
        print(text)
    return 0


def _cmd_ci(args) -> int:
    """`lynx ci [PATH]`: the checks of a CI job on a change, with no index
    and no configuration (lynx/ci.py). Exit 1 when a gate asked for in
    --fail-on fails, 2 on an error."""
    from . import ci

    fail_on = tuple(g.strip() for g in (args.fail_on or "").split(",") if g.strip())
    unknown = [g for g in fail_on if g not in ci.GATES]
    if unknown:
        print(f"error: unknown gate {', '.join(unknown)}; gates: {', '.join(ci.GATES)}", file=sys.stderr)
        return 2
    base = args.base if args.base is not None else ci.auto_base(args.path or ".")
    try:
        r = ci.run(args.path or ".", base=base or None, storage=args.storage, days=args.days,
                   commit_language=args.commit_language,
                   coverage_report=args.coverage, min_coverage=args.min_coverage, fail_on=fail_on,
                   dead=not args.no_dead_code, drift=not args.no_doc_drift)
    except Exception as e:  # git missing, a base that does not exist: one line, exit 2
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    ci.write_outputs(r, sarif_path=args.sarif, codequality_path=args.codequality, summary_path=args.summary)
    if args.as_json:
        _emit_json({"ok": True, "operation": "ci", "gates": r["gates"], "failed": r["failed"],
                    "new": r["new"], "secrets": r["secrets"], "coverage": r.get("coverage")})
    else:
        print(ci.summary(r), end="")
    return 1 if r["failed"] else 0


def _cmd_secrets(args) -> int:
    """`lynx secrets [PATH]`: secrets and risky patterns in a tree, and with
    --history in every line a commit added (lynx/secret_scan.py). Exit 1
    when a secret outside the baseline is found (or a risky pattern, with
    --fail-on-risky), 2 on an error."""
    from . import secret_scan as ss

    ignored: list = []
    root = args.path
    if not root:
        try:
            from .query_cli import _GitOnly, _is_codebase, resolve_backend
            manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
            source, err = resolve_backend(manager, getattr(args, "source", None), _is_codebase, "codebase source")
            if err:
                raise ValueError(err)
            cfg = manager.backends[source].source_config
            root, ignored = cfg["path"], list(cfg.get("ignored_path_fragments") or ())
        except (SystemExit, Exception):
            if getattr(args, "config", None) or getattr(args, "source", None):
                raise
            root = os.getcwd()  # no config: the folder it runs in
    if not os.path.isdir(root):
        print(f"error: not a folder: {root}", file=sys.stderr)
        return 2
    baseline = ss.load_baseline(root, args.baseline)
    tree = ss.scan_tree(root, ignored=ignored, risky=not args.no_risky, baseline=baseline)
    history = None
    if args.history:
        try:
            history = ss.scan_history(root, baseline=baseline, tree_prints={s["fingerprint"] for s in tree["secrets"]},
                                      since=args.since)
        except OSError as e:
            print(f"error: git: {e}", file=sys.stderr)
            return 2
    written = None
    if args.update_baseline:
        written = ss.write_baseline(root, tree["secrets"] + ((history or {}).get("secrets") or []), args.baseline)
        baseline = ss.load_baseline(root, args.baseline)
        for s in tree["secrets"] + ((history or {}).get("secrets") or []):
            s["known"] = s["fingerprint"] in baseline
        tree["new"] = 0
    if args.format == "sarif":
        text = json.dumps(ss.sarif(tree, history), indent=2)
    elif args.format == "json":
        text = json.dumps({"ok": True, "operation": "secrets", "root": root, "tree": tree, "history": history,
                           "baseline_written": written}, indent=2)
    else:
        text = ss.render(root, tree, history, written)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    new = tree["new"] + sum(1 for s in (history or {}).get("secrets") or () if not s.get("known")
                            and not s.get("in_tree"))
    if args.update_baseline:
        new = 0
    return 1 if new or (args.fail_on_risky and tree["risky"]) else 0


def _cmd_coverage(args) -> int:
    """`lynx coverage [status | import [REPORT] | check]`: measured coverage
    from a report the tests wrote (lynx/coverage.py). No index is loaded."""
    from . import coverage as cv
    from .fs_scan import list_candidate_files
    from .query_cli import _GitOnly, _is_codebase, resolve_backend

    as_json = bool(getattr(args, "as_json", False))
    manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))
    source, err = resolve_backend(manager, getattr(args, "source", None), _is_codebase, "codebase source")
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    b = manager.backends[source]
    cfg = b.source_config
    root = cfg["path"]
    store = cv.store_for(b.storage_dir)
    try:
        if args.action == "import":
            reports = args.report or cv.discover(root)
            if not reports:
                print("error: no coverage report found under the usual paths; give its path", file=sys.stderr)
                return 2
            files = list_candidate_files(root, cfg.get("supported_extensions") or (),
                                         cfg.get("ignored_path_fragments") or (), cfg.get("ignored_globs") or ())
            rels = [os.path.relpath(f, root).replace("\\", "/") for f in files]
            out = cv.import_report(reports, root, rels, store)
            what, its = (reports[0], "its") if len(reports) == 1 else \
                (f"{len(reports)} reports ({', '.join(reports)})", "their")
            text = (f"imported {what} ({out['format']}): {out['files_matched']} of {its} {out['files_in_report']} "
                    f"files are in {source!r}; {out['covered']:,} of {out['lines']:,} lines run ({out['percent']}%).")
            if out["written_after"]:
                text += " Written after the report, left out: " + ", ".join(out["written_after"][:5]) + "."
            if out["unmatched"]:
                text += " Not in the source: " + ", ".join(out["unmatched"][:5])
        elif args.action == "check":
            out = cv.check(store, root, args.base)
            if out["percent"] is None:
                text = f"{out['what']}: no changed line the report knows."
            else:
                text = (f"{out['what']}: the tests run {out['covered']} of the {out['coverable']} changed lines "
                        f"({out['percent']}%).")
            if out["unknown"]:
                text += " No coverage for: " + ", ".join(out["unknown"][:8])
        else:
            cov = cv.Coverage(store, root)
            if not cov:
                text, out = f"no coverage imported for {source!r}: `lynx coverage import [REPORT]`.", {}
            else:
                d = cov.data
                out = {"report": d.get("report"), "format": d.get("format"), "files": len(d.get("files") or {}),
                       "stale": cov.stale_files(), **cv.summary(d)}
                text = (f"{source!r}: {d.get('report')} ({d.get('format')}), {out['files']} files, "
                        f"{out['covered']:,} of {out['lines']:,} lines run ({out['percent']}%)")
                if out["stale"]:
                    text += f"; {len(out['stale'])} files changed since and are left out"
    except (OSError, ValueError) as e:
        if as_json:
            _emit_json({"ok": False, "operation": "coverage", "error": str(e)})
        else:
            print(f"error: {e}", file=sys.stderr)
        return 2
    if as_json:
        _emit_json({"ok": True, "operation": "coverage", "source": source, **out})
    else:
        print(text)
    if args.action == "check" and args.min is not None and out.get("percent") is not None \
            and out["percent"] < args.min:
        return 1
    return 0


def _cmd_brief(args) -> int:
    """`lynx brief`: a short map of a codebase for the agents that work in
    it, printed, or written into CLAUDE.md / AGENTS.md between its markers
    (lynx/brief.py). Reads the graph on disk and git; no index to load."""
    from .brief import build, write
    from .history import history_for
    from .query_cli import _GitOnly, _is_codebase, resolve_backend

    manager = _GitOnly(_load_config_or_exit(getattr(args, "config", None)))

    def has_graph(b):
        return _is_codebase(b) and (b.source_config.get("graph") or {}).get("enabled")

    source, err = resolve_backend(manager, getattr(args, "source", None), has_graph,
                                  "codebase source with the graph")
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    G = manager._graph(source)
    if G is None:
        print(f"error: source {source!r} has no graph on disk yet: `lynx graph build --source {source}`",
              file=sys.stderr)
        return 2
    b = manager.backends[source]
    cfg = b.source_config
    history = (history_for(cfg, b.storage_dir)
               if (cfg.get("git_integration") or {}).get("enabled") else None)
    text = build(cfg["path"], G, history=history)
    if getattr(args, "write", None):
        how = write(args.write, text)
        print(f"{how} the Lynx brief in {args.write}")
    else:
        print(text, end="")
    return 0


def _cmd_update(args) -> int:
    """Check PyPI for updates and upgrade Lynx automatically."""
    from .updater import wait_for_exit

    as_json = getattr(args, "as_json", False)
    check_only = getattr(args, "check", False)
    dry_run = getattr(args, "dry_run", False)
    wait_pid = getattr(args, "wait_pid", None)
    restart_manager = getattr(args, "restart_manager", False)

    if wait_pid:
        print("[update] waiting for LynxManager to close...")
        if not wait_for_exit(wait_pid):
            print(f"[update] LynxManager (pid {wait_pid}) is still running; close it and run "
                  "`lynx update`.", file=sys.stderr)
            _pause_if_own_window(restart_manager)
            return 1

    rc = _check_and_upgrade(as_json=as_json, check_only=check_only, dry_run=dry_run)
    if restart_manager and not dry_run:
        # The manager closed itself to let the update through: bring it back
        # whatever happened, and keep the window open if something failed.
        _reopen_manager(getattr(args, "manager_args", None) or [])
        if rc != 0:
            _pause_if_own_window(True)
    return rc


def _check_and_upgrade(*, as_json: bool, check_only: bool, dry_run: bool) -> int:
    from .updater import check_latest_version, run_upgrade

    status = check_latest_version(force=True)
    if as_json:
        _emit_json(status.to_dict())
        return 0 if status.checked else 1

    if not status.checked:
        print(f"[update] {status.error}", file=sys.stderr)
        print(f"[update] Current version: v{status.current_version} ({status.install.method})")
        print(f"[update] Manual upgrade:  {status.install.command_display}")
        return 1

    if not status.update_available:
        print(f"Lynx v{status.current_version} is already up to date (latest: v{status.latest_version}).")
        return 0

    print(
        f"Update available: v{status.current_version} -> v{status.latest_version} "
        f"(detected install: {status.install.method})"
    )
    if check_only:
        print(f"Run `lynx update` or: {status.install.command_display}")
        return 0

    rc, output = run_upgrade(dry_run=dry_run, install_info=status.install)
    stream = sys.stdout if rc == 0 else sys.stderr
    print(output, file=stream)
    return rc


def _reopen_manager(manager_args=()) -> None:
    """Start LynxManager again, detached, after an update launched from it,
    with the arguments it was started with (`--config`, `--port`, `--host`).
    Runs the interpreter of this install, which now carries the new code."""
    import subprocess

    kwargs = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(
            [sys.executable, "-m", "lynx", "manager", "ui", *manager_args],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            **kwargs,
        )
        print("[update] reopening LynxManager...")
    except OSError as e:
        print(f"[update] could not reopen LynxManager ({e}); run `lynx manager ui`.", file=sys.stderr)


def _pause_if_own_window(own_window: bool) -> None:
    # The manager starts the update in a console of its own, which closes
    # with the process: keep it open so the message can be read.
    if own_window and sys.stdin and sys.stdin.isatty():
        try:
            input("Press Enter to close this window.")
        except (EOFError, KeyboardInterrupt):
            pass


_DISPATCH = {
    "serve": _cmd_serve,
    "build": _cmd_build,
    "search": _cmd_search,
    "status": _cmd_status,
    "reset": _cmd_reset,
    "list-sources": _cmd_list_sources,
    "source": _cmd_source,
    "graph": _cmd_graph,
    "manager": _cmd_manager,
    "migrate-config": _cmd_migrate_config,
    "connect": _cmd_connect,
    "update": _cmd_update,
    "brief": _cmd_brief,
    "distill": _cmd_distill,
    "coverage": _cmd_coverage,
    "secrets": _cmd_secrets,
    "ci": _cmd_ci,
    "suspects": _cmd_suspects,
    "wiki": _cmd_wiki,
    "runtime": _cmd_runtime,
    "expand": _cmd_expand,
}

# The retrieval / navigation commands all route through one handler; their
# names are listed in `query_cli.COMMANDS`, but importing that module here
# would cost every invocation the formatting layer. Kept in sync by
# test_query_cli.py, which asserts the two lists match.
_QUERY_COMMANDS = (
    "deep-search", "find-definition", "find-usages", "find-tests-for",
    "find-similar", "describe-symbol", "impact", "repo-overview",
    "module-summary", "search-diff", "history", "change-risk", "health", "dead-code", "doc-drift", "why", "recipe",
)
_DISPATCH.update({name: _cmd_query for name in _QUERY_COMMANDS})


def main(argv: Optional[List[str]] = None) -> int:
    # Must run before anything imports `ssl` (transitively via requests /
    # huggingface_hub / chromadb): strips an antivirus-injected SSLKEYLOGFILE
    # that otherwise aborts the bundled interpreter on first TLS use.
    from .config import sanitize_tls_keylog_env
    sanitize_tls_keylog_env()

    parser = _build_parser()
    args = parser.parse_args(argv)
    command = args.command or "serve"
    if command not in _DISPATCH:
        parser.error(f"unknown command: {command!r}")
    return _DISPATCH[command](args)


def main_mcp(argv: Optional[List[str]] = None) -> int:
    """Entry point for the `lynx-mcp` script (same name as the PyPI package,
    so `uvx lynx-mcp` works out of the box).

    With arguments, delegates to `main`. With no arguments, loads the resolved
    `config.json` (`RAG_CONFIG_PATH` or `./config.json`) if it exists, else
    falls back to zero-config `lynx serve .` on the current working directory.
    """
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw:
        return main(raw)
    if _lynx_config_to_serve():
        return main(["serve"])
    return main(["serve", "."])


def _lynx_config_to_serve() -> bool:
    """A file named by RAG_CONFIG_PATH is served as it is, and when it is
    missing `lynx serve` says so: the user asked for that config, and
    indexing the current folder instead would hide the mistake. A
    `./config.json` is served only if it is Lynx's (every Lynx config has
    `config_version`): plenty of projects keep a config.json of their own,
    and `uvx lynx-mcp` started in one must index the project, not exit on
    that file."""
    from .config import resolve_config_path
    if os.environ.get("RAG_CONFIG_PATH"):
        return True
    path = resolve_config_path()
    if not path.is_file():
        return False
    try:
        # utf-8-sig, as the loader reads it: Notepad and PowerShell 5 write a BOM.
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "config_version" in data


if __name__ == "__main__":
    sys.exit(main())
