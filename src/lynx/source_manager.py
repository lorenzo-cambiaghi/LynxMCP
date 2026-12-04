"""Multi-source dispatcher.

Owns N `SourceBackend` instances (one per entry in `config.sources`) and
exposes:

  - Per-source operations (`search`, `deep_search`, `update`) routed by name.
  - Cross-source operations (`search_all`, `deep_search_all`) that run every
    backend and fuse results via Reciprocal Rank Fusion.
  - Lifecycle: starts each backend's watcher (if applicable).

The MCP server layer exposes a fixed tool set (`search`, `deep_search`,
`graph_query`, ...) that routes here via a `source` argument. No tool is
hardcoded to a specific source name.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from .sources import SOURCE_BACKENDS, SourceBackend


def with_identifiers(query: str, identifiers=None) -> str:
    """`query` with guessed identifiers appended, as the MCP `search` tool
    and `lynx search --identifiers` both send it. On 22 bug reports
    (lynx-zombie-bench E24b) Claude's queries found the fix's file at MRR
    0.626, 0.684 with its guessed identifiers added; it never wrote
    identifiers into a query without a slot for them."""
    if identifiers and str(identifiers).strip():
        return f"{query} {str(identifiers).replace(',', ' ').strip()}"
    return query


class SourceManager:
    """Holds N backends and dispatches operations to them."""

    def __init__(self, config: Any, *, probe_integrity: bool = True,
                 graph_only: bool = False):
        """`graph_only` brings up the graph of each codebase source that has
        one and nothing else (see CodebaseBackend)."""
        self.config = config
        # Lazy shared cross-encoder for cross-source reranking (search_all).
        # Per-source search already reranks within a source; this reorders the
        # MERGED candidate pool so the final cross-source order is content-aware
        # too. Built on first use, only when search.reranker.enabled.
        self._reranker = None
        self.backends: dict[str, SourceBackend] = {}
        # Sources we could NOT bring up (corrupt index, construction failure).
        # Kept separate from `backends` so one bad source never takes down the
        # whole manager — the UI/CLI list them as "corrupt" with a reset hint.
        # name -> {name, type, path, error, storage_dir, crashed}
        self.broken: dict[str, dict] = {}
        self._probe_integrity = probe_integrity

        storage_root = Path(config.storage_path)
        storage_root.mkdir(parents=True, exist_ok=True)

        for name, src_cfg in config.sources.items():
            type_name = src_cfg["type"]
            backend_cls = SOURCE_BACKENDS.get(type_name)
            if backend_cls is None:
                raise ValueError(
                    f"Unknown source type {type_name!r} for source {name!r}. "
                    f"Supported types: {list(SOURCE_BACKENDS.keys())}"
                )

            per_source_storage = storage_root / name
            extra = {}
            if graph_only:
                if type_name != "codebase" or not (src_cfg.get("graph") or {}).get("enabled"):
                    continue
                if not (per_source_storage / "graph" / "nodes.json").exists():
                    print(f"[manager] source {name!r} has no graph on disk yet: "
                          f"`lynx graph build --source {name}` makes it.", file=sys.stderr)
                extra = {"graph_only": True}

            # Pre-flight integrity probe (out-of-process): a corrupt or
            # version-incompatible Chroma index can SEGFAULT on open/count,
            # which no try/except can catch — it would kill the whole host
            # process. Probing in a child means a crash there only fails the
            # probe; we mark the source broken and never touch the bad index.
            if probe_integrity and type_name == "codebase" and not graph_only:
                from .integrity import check_index
                result = check_index(per_source_storage, name)
                if result["status"] == "corrupt":
                    self._register_broken(
                        name, type_name, src_cfg, per_source_storage,
                        result["detail"], crashed=result.get("crashed", False),
                    )
                    continue
                if result["status"] == "unverified":
                    # The probe timed out — ambiguous, NOT proven corruption. We
                    # still don't open the index in-process (crash-safety), but
                    # we don't brand it corrupt or push the user to reset it.
                    self._register_unverified(
                        name, type_name, src_cfg, per_source_storage,
                        result["detail"],
                    )
                    continue
                if result["status"] == "in_use":
                    # Another running Lynx process (usually `lynx serve`) holds
                    # the store. The index is healthy and serving queries there;
                    # ChromaDB just won't let a second process use it, so we
                    # can't open or verify it here. Nothing is wrong.
                    self._register_in_use(
                        name, type_name, src_cfg, per_source_storage,
                        result["detail"],
                    )
                    continue

            try:
                self.backends[name] = backend_cls(
                    name=name,
                    source_config=src_cfg,
                    shared_config=config,
                    storage_dir=per_source_storage,
                    **extra,
                )
            except Exception as e:
                # Any failure to bring a source up is isolated: register it as
                # broken and keep the other sources alive. But distinguish the
                # cause — a missing embedding/reranker model fails EVERY source
                # the same way and is NOT a corrupt index, so don't tell the
                # user to `lynx reset` (which rebuilds but still needs the
                # model → loop). See `_required_models_missing`.
                missing = self._required_models_missing()
                if missing:
                    self._register_model_unavailable(
                        name, type_name, src_cfg, per_source_storage, missing,
                    )
                    continue
                from .errors import CorruptIndexError
                detail = e.detail if isinstance(e, CorruptIndexError) else f"{type(e).__name__}: {e}"
                self._register_broken(
                    name, type_name, src_cfg, per_source_storage, detail,
                )

    def _register_broken(self, name, type_name, src_cfg, storage_dir, detail,
                         *, crashed: bool = False) -> None:
        self.broken[name] = {
            "name": name,
            "type": type_name,
            "path": str(src_cfg.get("path") or src_cfg.get("url") or ""),
            "error": detail,
            "storage_dir": str(storage_dir),
            "crashed": crashed,
            "health": "corrupt",
        }
        print(
            f"[manager] source {name!r}: index is corrupt — {detail} "
            f"Run `lynx reset --source {name}` (or use the dashboard's Reset "
            f"button); the data is disposable and rebuilds from your files.",
            file=sys.stderr,
        )

    def _register_unverified(self, name, type_name, src_cfg, storage_dir,
                             detail) -> None:
        """Register a source whose integrity probe TIMED OUT. Distinct from
        `_register_broken`: a timeout is not proof of corruption, so the fix is
        usually to retry (close other Lynx processes, restart) — NOT to `lynx
        reset`, which would wipe a likely-healthy index. We still keep it out of
        `backends` so the host never opens a possibly-bad index in-process."""
        self.broken[name] = {
            "name": name,
            "type": type_name,
            "path": str(src_cfg.get("path") or src_cfg.get("url") or ""),
            "error": detail,
            "storage_dir": str(storage_dir),
            "crashed": False,
            "health": "unverified",
        }
        print(
            f"[manager] source {name!r}: {detail}. Lynx left it unopened to stay "
            f"safe. Close any other running Lynx process (a build or a second "
            f"manager) and restart; if it persists, `lynx reset --source {name}` "
            f"rebuilds from your files.",
            file=sys.stderr,
        )

    def _register_in_use(self, name, type_name, src_cfg, storage_dir,
                         detail) -> None:
        """Register a source whose store is held by ANOTHER Lynx process
        (usually `lynx serve`). Unlike `_register_broken`/`_register_unverified`
        this is a healthy, expected state — the index is fine and busy serving
        the other process; it just can't be opened twice. Never suggest reset:
        wiping files a live server holds open is the one action that could
        actually cause damage here."""
        self.broken[name] = {
            "name": name,
            "type": type_name,
            "path": str(src_cfg.get("path") or src_cfg.get("url") or ""),
            "error": detail,
            "storage_dir": str(storage_dir),
            "crashed": False,
            "health": "in_use",
        }
        print(
            f"[manager] source {name!r}: {detail}. This is normal while "
            f"`lynx serve` is running; stop it and reload if you need to "
            f"manage this source here.",
            file=sys.stderr,
        )

    def _required_models_missing(self) -> list:
        """Embedding/reranker models the config needs that are NOT in the HF
        cache. Empty list when everything is present (or the probe can't run).

        Pure cache probe — no huggingface_hub import — so it stays cheap and
        never itself touches the network. Used to tell a "model not downloaded"
        backend failure apart from a genuinely corrupt index."""
        try:
            from .config import _hf_model_cached
            models = [self.config.embedding.model_name]
            if self.config.search.reranker.enabled:
                models.append(self.config.search.reranker.model_name)
            return [m for m in models if not _hf_model_cached(m)]
        except Exception:
            return []

    def _register_model_unavailable(self, name, type_name, src_cfg, storage_dir,
                                    missing: list) -> None:
        """Register a source as broken because its embedding/reranker model
        could not be loaded (not in cache + couldn't be fetched). Distinct from
        `_register_broken`: the index is fine, so the fix is to get the model,
        NOT to `lynx reset`."""
        model_list = ", ".join(missing)
        detail = (
            f"embedding/reranker model not available: {model_list}. The local "
            f"index is intact — Lynx just couldn't load (or download) the model."
        )
        self.broken[name] = {
            "name": name,
            "type": type_name,
            "path": str(src_cfg.get("path") or src_cfg.get("url") or ""),
            "error": detail,
            "storage_dir": str(storage_dir),
            "crashed": False,
        }
        print(
            f"[manager] source {name!r}: {detail} Get the model with one of:\n"
            f"  - `lynx manager install --model` (needs network access to "
            f"huggingface.co)\n"
            f"  - set HF_ENDPOINT to a reachable mirror, then retry the install\n"
            f"  - `lynx manager install --from-archive <path|url>` (offline / "
            f"air-gapped: import a model archive shared from another machine).\n"
            f"This is almost certainly a model issue, so `lynx reset` won't "
            f"help (it rebuilds the index but still needs the model).",
            file=sys.stderr,
        )

    def reset_source(self, name: str, *, rebuild: bool = True) -> dict:
        """Wipe a source's storage dir and (optionally) rebuild from scratch.

        Works whether the source is currently healthy or registered broken.
        The vector index holds only derived embeddings, so wiping it is safe;
        a rebuild re-reads the files on disk. What the user put in the folder
        (USER_FILES: verdicts on findings, imported coverage and profiles)
        stays. Returns the fresh status() dict
        (or a minimal dict when rebuild=False).

        Two paths, because a LIVE Chroma client keeps the HNSW segment files
        open and Windows then refuses to delete them (WinError 32):

          - healthy source + rebuild → rebuild *in place* via the backend's own
            force-update (Chroma drops & recreates the collection through its
            API; no rmtree, no fight with the open handle).
          - broken source, or wipe-without-rebuild → delete the storage dir.
            A broken source was never opened, so nothing holds its files.
        """
        import shutil

        if name not in self.config.sources:
            raise KeyError(
                f"Unknown source {name!r}. Available: {list(self.config.sources)}"
            )

        src_cfg = self.config.sources[name]
        backend = self.backends.get(name)

        # Healthy + rebuild: clean rebuild without touching the filesystem out
        # from under the live Chroma client. backend.reset() empties the store
        # through Chroma's API + clears the SHA cache, then reindexes — a true
        # wipe-and-rebuild with no rmtree (which Windows blocks on the open
        # HNSW handle).
        if backend is not None and rebuild:
            backend.reset()
            status = backend.status()
            status.setdefault("health", "ok")
            return status

        # Otherwise we delete the storage dir — but never out from under
        # another live process. rmtree would delete the unlocked files first
        # and then fail on the held sqlite, turning a healthy (just busy)
        # index into a genuinely broken one. Guard BEFORE mutating any state.
        storage_dir = Path(self.config.storage_path) / name
        from .integrity import store_in_use_by_other_process
        if storage_dir.exists() and store_in_use_by_other_process(storage_dir):
            raise RuntimeError(
                f"the index for {name!r} is open in another running Lynx "
                f"process (usually `lynx serve`); wiping it now would only "
                f"half-succeed and cause real damage. Stop the other process "
                f"and retry."
            )

        # Drop the backend and stop its watcher first; a broken source has no
        # live backend at all.
        self.backends.pop(name, None)
        if backend is not None:
            try:
                backend.stop_watcher()
            except Exception:
                pass
            # Best-effort release of the Chroma client's file handles before
            # the delete (matters only for the rare healthy + no-rebuild call).
            backend = None
            import gc
            gc.collect()
        self.broken.pop(name, None)

        if storage_dir.exists():
            self._wipe_keeping_user_files(storage_dir)

        if not rebuild:
            return {"name": name, "type": src_cfg["type"], "health": "reset"}

        backend_cls = SOURCE_BACKENDS[src_cfg["type"]]
        backend = backend_cls(
            name=name,
            source_config=src_cfg,
            shared_config=self.config,
            storage_dir=storage_dir,
        )
        backend.update(force=True)
        self.backends[name] = backend
        status = backend.status()
        status.setdefault("health", "ok")
        return status

    # What a wipe keeps: what the user put in the folder and no rebuild gives
    # back, the verdicts and notes on findings and the coverage and profiles
    # imported. Everything else there is derived from the source's files.
    USER_FILES = ("findings.sqlite", "findings.sqlite-wal", "findings.sqlite-shm", "coverage.json",
                  "runtime.json")

    @classmethod
    def _wipe_keeping_user_files(cls, storage_dir: Path) -> None:
        import os
        import tempfile
        keep = [storage_dir / n for n in cls.USER_FILES if (storage_dir / n).is_file()]
        aside = Path(tempfile.mkdtemp(prefix=f"{storage_dir.name}.kept-", dir=storage_dir.parent)) if keep else None
        try:
            # Moved inside the try: a second file that cannot move must not
            # leave the first one aside.
            for f in keep:
                os.replace(f, aside / f.name)
            cls._rmtree_with_retry(storage_dir)
        finally:
            # Back in place even when the wipe, or a move, failed half way.
            if aside is not None:
                storage_dir.mkdir(parents=True, exist_ok=True)
                for f in aside.iterdir():
                    os.replace(f, storage_dir / f.name)
                aside.rmdir()

    @staticmethod
    def _rmtree_with_retry(path: Path, attempts: int = 5) -> None:
        """rmtree that tolerates Windows' lazy handle release (WinError 32)."""
        import shutil
        import time
        for i in range(attempts):
            try:
                shutil.rmtree(path)
                return
            except PermissionError:
                if i == attempts - 1:
                    raise
                time.sleep(0.3)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start_watchers(self) -> None:
        """Start the watcher for every backend that supports one. Safe to
        call multiple times — each backend is idempotent."""
        for backend in self.backends.values():
            try:
                backend.start_watcher()
            except Exception as e:
                print(
                    f"[manager] failed to start watcher for {backend.name!r}: {e}",
                    file=sys.stderr,
                )

    def catch_up(self) -> None:
        """Pick up, in the background, what changed while no Lynx process
        watched these sources: files edited, added or deleted meanwhile.

        Only a takeover used to do this. A server starting as the owner did
        not, so a file deleted while nothing ran stayed searchable until
        someone ran a build (158 such files on a real source). Owned sources
        only; call it after `start_watchers`, so nothing in between is missed.
        A one-shot CLI command must not: it would exit in the middle of the
        writes."""
        for backend in self.backends.values():
            if getattr(backend, "is_owner", False):
                backend._catch_up_in_background()

    def warm_up(self) -> None:
        """Load the lexical index of every source that searches with it, so
        the first search of a session does not pay for it: reading and
        tokenizing 53,000 chunks takes about 8 seconds, minutes on a large
        library. It steps aside while a measurement runs (LYNX_PAUSE_FILE):
        it waits before it takes the load, and a measurement that starts
        during the load makes it give the load up and start again after. A
        search meanwhile loads the index itself, as it would without it."""
        from .pause import Paused, check_paused, pausable, wait_while_paused
        for backend in self.backends.values():
            rag = getattr(backend, "rag", None)
            if rag is None or getattr(rag, "search_mode", "dense") == "dense":
                continue
            while True:
                with pausable():
                    wait_while_paused(tag="manager")
                try:
                    rag._ensure_bm25(check=check_paused)
                except Paused:
                    print(f"[manager] the lexical index of {backend.name!r} waits for the "
                          f"measurement and loads again after it", file=sys.stderr)
                    continue
                except Exception as e:
                    print(f"[manager] could not load the lexical index of "
                          f"{backend.name!r}: {e}", file=sys.stderr)
                break

    def close(self) -> None:
        """Stop the watchers and hand back every index this process owns.

        For callers that drop this manager and build another one in the same
        process, as the web UI does whenever the config changes. Without it
        the new manager finds this one's claim still alive, takes it for
        another Lynx process and follows its own index: the UI then refuses
        every build, pointing at its own pid, until it is restarted. The
        engines are left as they are, so a build job still running on this
        manager finishes its write instead of failing halfway."""
        from . import ownership

        for backend in self.backends.values():
            try:
                backend.stop_watcher()
            except Exception as e:
                print(
                    f"[manager] failed to stop watcher for {backend.name!r}: {e}",
                    file=sys.stderr,
                )
            if getattr(backend, "is_owner", False):
                ownership.release(backend.storage_dir)
                backend.is_owner = False

    # ------------------------------------------------------------------
    # Per-source dispatch
    # ------------------------------------------------------------------

    def get(self, source: str) -> SourceBackend:
        if source not in self.backends:
            raise KeyError(
                f"Unknown source {source!r}. Available: {list(self.backends)}"
            )
        return self.backends[source]

    def search(self, source: str, query: str, top_k: int = 5, **kw) -> list[dict]:
        return self.get(source).search(query, top_k=top_k, **kw)

    def lexical_notice(self, names=None) -> str:
        """A line per searched source whose lexical index failed to load.

        Without it a hybrid search that lost its BM25 half looks like any
        other: the same format, worse answers to identifier queries, and
        scores that never pass about 0.016 because only one ranking is fused.
        Empty when every source answered with both halves."""
        lines = []
        for name, backend in self.backends.items():
            if names and name not in names:
                continue
            rag = getattr(backend, "rag", None)
            reason = rag.lexical_unavailable() if rag is not None else None
            if reason:
                lines.append(
                    f"Note: lexical index unavailable for source {name!r}: "
                    f"results are dense-only ({reason[:120]})")
        return "\n".join(lines)

    def search_batch(self, source: str, queries, top_k: int = 5, **kw) -> list:
        """Batch search: one result list per query. The codebase backend
        embeds all queries in a single model call."""
        return self.get(source).search_batch(queries, top_k=top_k, **kw)

    def deep_search(
        self, source: str, queries: list[str], top_k: int = 5, **kw
    ) -> dict:
        return self.get(source).deep_search(queries, top_k=top_k, **kw)

    def update(self, source: str, force: bool = False) -> None:
        self.get(source).update(force=force)

    # ------------------------------------------------------------------
    # Graph layer pass-through (opt-in per source)
    # ------------------------------------------------------------------
    # All of these raise ValueError if the named source doesn't have the
    # graph layer enabled, so callers (the MCP server, the CLI) can fail
    # fast with a clear message instead of returning empty results.

    def _require_graph(self, source: str):
        backend = self.get(source)
        graph = getattr(backend, "graph", None)
        if graph is None:
            raise ValueError(
                f"source {source!r} does not have the graph layer enabled "
                f"(set `graph: {{ enabled: true }}` in its config)"
            )
        return backend

    def get_callers(self, source: str, symbol: str, limit: int = 50) -> list:
        return self._require_graph(source).get_callers(symbol, limit=limit)

    def get_callees(self, source: str, symbol: str, limit: int = 50) -> list:
        return self._require_graph(source).get_callees(symbol, limit=limit)

    def get_subclasses(self, source: str, symbol: str, limit: int = 50, depth: int = 1) -> list:
        return self._require_graph(source).get_subclasses(symbol, limit=limit, depth=depth)

    def get_superclasses(self, source: str, symbol: str, limit: int = 50, depth: int = 1) -> list:
        return self._require_graph(source).get_superclasses(symbol, limit=limit, depth=depth)

    def audit(self, source: str, path: str, per_principle: int = 5) -> str:
        return self._require_graph(source).audit(path, per_principle=per_principle)

    def get_imports(self, source: str, file_or_symbol: str, limit: int = 100) -> list:
        return self._require_graph(source).get_imports(file_or_symbol, limit=limit)

    def get_neighbors(
        self,
        source: str,
        symbol: str,
        relation_filter: str | None = None,
        depth: int = 1,
        limit: int = 100,
    ) -> list:
        return self._require_graph(source).get_neighbors(
            symbol, relation_filter=relation_filter, depth=depth, limit=limit
        )

    def shortest_path(self, source: str, src_symbol: str, target_symbol: str, max_hops: int = 8):
        return self._require_graph(source).shortest_path(
            src_symbol, target_symbol, max_hops=max_hops
        )

    def architectural_overview(self, source: str, top_n_gods: int = 10, min_community_size: int = 3) -> dict:
        return self._require_graph(source).architectural_overview(
            top_n_gods=top_n_gods, min_community_size=min_community_size
        )

    def surprising_connections(self, source: str, top_n: int = 5) -> list:
        return self._require_graph(source).surprising_connections(top_n=top_n)

    def graph_status(self, source: str) -> dict:
        return self._require_graph(source).graph_status()

    # ------------------------------------------------------------------
    # Combined tools pass-through (codebase sources only; graph optional)
    # ------------------------------------------------------------------
    # Unlike the pure-graph methods above, these work for any `codebase`
    # source (with or without graph layer enabled). They raise ValueError
    # if invoked on a non-codebase source so the AI client gets a clear
    # error instead of silent garbage.

    def _require_codebase(self, source: str):
        backend = self.get(source)
        if backend.type_name != "codebase":
            raise ValueError(
                f"source {source!r} is type={backend.type_name!r}; combined "
                f"tools (find_definition, find_usages, find_tests_for, "
                f"find_similar) are only available on codebase sources"
            )
        return backend

    def find_definition(self, source: str, symbol: str, limit: int = 10) -> list:
        return self._require_codebase(source).find_definition(symbol, limit=limit)

    def find_usages(self, source: str, symbol: str, limit: int = 50) -> list:
        return self._require_codebase(source).find_usages(symbol, limit=limit)

    def find_tests_for(
        self, source: str, symbol: str, limit: int = 20,
        test_path_pattern: str | None = None,
    ) -> list:
        return self._require_codebase(source).find_tests_for(
            symbol, limit=limit, test_path_pattern=test_path_pattern,
        )

    def find_similar(self, source: str, snippet: str, top_k: int = 10) -> list:
        return self._require_codebase(source).find_similar(snippet, top_k=top_k)

    def describe_symbol(self, source: str, symbol: str, **kw) -> dict:
        return self._require_codebase(source).describe_symbol(symbol, **kw)

    def impact_of(self, source: str, symbol: str, **kw) -> dict:
        return self._require_codebase(source).impact_of(symbol, **kw)

    def module_summary(self, source: str, file_or_symbol: str, **kw) -> dict:
        return self._require_codebase(source).module_summary(file_or_symbol, **kw)

    def repo_overview(self, source: str, **kw) -> dict:
        return self._require_codebase(source).repo_overview(**kw)

    def export_graph(self, source: str, mode: str, target: str, **kw) -> dict:
        return self._require_codebase(source).export_graph(mode, target, **kw)

    def search_diff(
        self, source: str, query: str,
        base: str | None = None, top_k: int = 8, **kw,
    ) -> dict:
        """Pass-through to backend.search_diff (codebase only).

        Returns a dict (NOT a list) — see CodebaseBackend.search_diff
        for the shape. Raises ValueError on non-codebase sources.
        """
        return self._require_codebase(source).search_diff(
            query, base=base, top_k=top_k, **kw,
        )

    def history(self, source: str, target: str = "", days: int = 180) -> dict:
        """What git says about a file or folder of a codebase source."""
        return self._require_codebase(source).history(target, days=days)

    def suspects(self, source: str, symptom: str, days: int = 30, limit: int = 10) -> dict:
        """The recent commits of a codebase source most likely to have
        brought a symptom."""
        return self._require_codebase(source).suspects(symptom, days=days, limit=limit)

    def history_stats(self, source: str, days: int = 180) -> dict:
        return self._require_codebase(source).history_stats(days=days)

    def doc_drift(self, source: str, target: str = "", include_possible: bool = False, limit: int = 200) -> dict:
        """The docs of a codebase source that name what its code no longer has."""
        return self._require_codebase(source).doc_drift(target, include_possible=include_possible, limit=limit)

    def recipe(self, source: str, like: str) -> dict:
        """What adding another one like `like` touches in a codebase source."""
        return self._require_codebase(source).recipe(like)

    def why(self, source: str, target: str = "") -> dict:
        """The decisions a codebase source records about a target."""
        return self._require_codebase(source).why(target)

    def dead_code(self, source: str, target: str = "", include_low: bool = False, limit: int = 100) -> dict:
        """The code nothing reaches in a codebase source."""
        return self._require_codebase(source).dead_code(target, include_low=include_low, limit=limit)

    def health(self, source: str, target: str = "", days: int = 180, limit: int = 20, view: str = "hotspots",
               mark: str | None = None) -> dict:
        """The hotspots of a codebase source, the check of the ranking, and
        its findings as a queue or a list; `mark` sets a finding's status."""
        return self._require_codebase(source).health(target, days=days, limit=limit, view=view, mark=mark)

    def change_risk(self, source: str, base: str | None = None) -> dict:
        """What a codebase source's uncommitted changes, or its branch since
        `base`, touch and may break."""
        return self._require_codebase(source).change_risk(base=base)

    # ------------------------------------------------------------------
    # Cross-source operations
    # ------------------------------------------------------------------

    def search_all(self, query: str, top_k: int = 5, *, only=None, **kw) -> list[dict]:
        """Run `query` against every source and fuse the rankings via RRF.

        Each result is tagged with `source` so the AI can tell which source
        produced it. RRF constant `k` comes from the shared search config so
        the fusion is consistent with the intra-source hybrid fusion.

        `only` (optional): an iterable of source names to restrict the fusion to
        — the per-query way to scope a search to a subset of sources without
        touching config. None = every source. Unknown names are ignored here
        (the tool layer validates and reports them).
        """
        only = set(only) if only is not None else None
        pool_size = max(top_k, self.config.search.candidate_pool_size)
        per_source_results = []
        for name, backend in self.backends.items():
            if only is not None and name not in only:
                continue
            try:
                hits = backend.search(query, top_k=pool_size, **kw)
            except Exception as e:
                print(
                    f"[manager] search on source {name!r} failed: {e}",
                    file=sys.stderr,
                )
                continue
            # Tag each hit with its source so we can present it later AND so
            # ids don't collide across sources during fusion.
            for h in hits:
                h["source"] = name
                # Make the id source-scoped to avoid accidental cross-source
                # id collisions (a chunk id like "node-123" could exist in
                # multiple sources).
                h["_fusion_id"] = f"{name}::{h.get('id') or h.get('file_path', '')}"
            per_source_results.append(hits)

        # When the cross-encoder reranker is enabled, reorder the MERGED pool by
        # content relevance so cross-source ranking isn't just RRF-by-position.
        # Disabled by default → existing behavior (pure RRF) is unchanged.
        reranker = self._get_reranker()
        if reranker is not None:
            return self._rerank_union(reranker, query, per_source_results, top_k)
        return self._rrf_fuse(per_source_results, self.config.search.rrf_k, top_k)

    def deep_search_all(
        self,
        queries: list[str],
        top_k: int = 5,
        *,
        min_score=None,
        min_results=None,
        only=None,
        **kw,
    ) -> dict:
        """Multi-query + multi-source fallback.

        Tries each query variant in order across ALL sources (RRF-fused), or the
        subset named in `only` (per-query source scoping).
        First variant whose fused top-K passes the weakness threshold wins.
        Threshold uses the same mode-aware logic as deep_search; the mode for
        threshold lookup is `self.config.search.mode` since fusion is mode-
        independent.
        """
        if not isinstance(queries, (list, tuple)) or not queries:
            raise ValueError("queries must be a non-empty list of strings")

        thresholds = self.config.search.deep.score_thresholds
        # Pick the weakness threshold on the scale `search_all` actually returns:
        #  - reranker ON  → cross-encoder scores (relevant > 0), so use 0.0;
        #  - reranker OFF → RRF-fused scores, so use the hybrid (RRF) threshold.
        # An explicit `min_score` always wins.
        rerank_on = getattr(
            getattr(self.config.search, "reranker", None), "enabled", False
        )
        if min_score is not None:
            threshold = float(min_score)
        elif rerank_on:
            threshold = 0.0
        else:
            threshold = float(thresholds.get("hybrid", 0.012))
        eff_min_results = int(min_results) if min_results is not None else 2

        best_results: list[dict] = []
        best_top: float = float("-inf")
        winning_idx = None

        for idx, variant in enumerate(queries):
            results = self.search_all(variant, top_k=top_k, only=only, **kw)
            top_score = results[0]["score"] if results else float("-inf")
            if top_score > best_top:
                best_top = top_score
                best_results = results
            passes = len(results) >= eff_min_results and top_score >= threshold
            if passes:
                winning_idx = idx + 1
                return {
                    "results": results,
                    "winning_variant_index": winning_idx,
                    "variants_tried": idx + 1,
                    "all_weak": False,
                }

        return {
            "results": best_results,
            "winning_variant_index": None,
            "variants_tried": len(queries),
            "all_weak": True,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_reranker(self):
        """Lazy shared cross-encoder for cross-source reranking.

        Reuses the server-wide `search.reranker` config (same model all
        codebase sources use). Returns None when reranking is disabled or the
        model can't be constructed — callers then fall back to RRF.
        """
        rcfg = getattr(self.config.search, "reranker", None)
        if rcfg is None or not getattr(rcfg, "enabled", False):
            return None
        if self._reranker is None:
            try:
                from .reranker import Reranker
                self._reranker = Reranker(model_name=rcfg.model_name)
            except Exception as e:
                print(f"[manager] cross-source reranker init failed: {e}",
                      file=sys.stderr)
                return None
        return self._reranker

    def _rerank_union(self, reranker, query: str,
                      rankings: list[list[dict]], top_k: int) -> list[dict]:
        """Content-aware cross-source ranking: dedup the union of the per-source
        candidate pools (by `_fusion_id`) and rerank the whole set with the
        shared cross-encoder, so the final order reflects relevance across
        sources, not just per-source rank position. Falls back to RRF if the
        rerank fails for any reason."""
        union: list[dict] = []
        seen: set = set()
        for ranking in rankings:
            for item in ranking:
                fid = item.get("_fusion_id")
                if not fid or fid in seen:
                    continue
                seen.add(fid)
                union.append(item)
        if not union:
            return []
        try:
            reranked = reranker.rerank(query, union, top_k=top_k)
        except Exception as e:
            print(f"[manager] cross-source rerank failed ({e}); falling back to RRF",
                  file=sys.stderr)
            return self._rrf_fuse(rankings, self.config.search.rrf_k, top_k)
        out = []
        for item in reranked:
            item = dict(item)
            item.pop("_fusion_id", None)
            out.append(item)
        return out

    def _rrf_fuse(
        self, rankings: list[list[dict]], k: int, top_k: int
    ) -> list[dict]:
        """RRF fusion across source-tagged ranking lists.

        Identical math to the intra-source RRF but uses `_fusion_id` (which
        embeds the source name) as the key so the same chunk id appearing in
        two sources is treated as two distinct documents.
        """
        fused_scores: dict = {}
        item_by_id: dict = {}
        for ranking in rankings:
            for rank, item in enumerate(ranking):
                fid = item.get("_fusion_id")
                if not fid:
                    continue
                fused_scores[fid] = fused_scores.get(fid, 0.0) + 1.0 / (k + rank + 1)
                item_by_id.setdefault(fid, item)
        sorted_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:top_k]
        out = []
        for fid in sorted_ids:
            item = dict(item_by_id[fid])
            item["score"] = fused_scores[fid]
            item.pop("_fusion_id", None)
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def list_sources(self) -> list[dict]:
        rows: list[dict] = []
        for backend in self.backends.values():
            st = backend.status()
            st.setdefault("health", "ok")
            # Several sessions can read one index; only the owner writes it.
            # Surfacing which one we are explains why this session's watcher
            # is quiet without it looking like a fault.
            st.setdefault("owner", getattr(backend, "is_owner", True))
            rows.append(st)
        # Append sources that failed to load so the UI/CLI can surface them
        # (with a reset affordance) instead of silently hiding them.
        for info in self.broken.values():
            rows.append({
                "name": info["name"],
                "type": info["type"],
                "path": info["path"],
                "health": info.get("health", "corrupt"),
                "error": info["error"],
                "chunk_count": None,
                "last_commit": None,
                "last_update": None,
                "drift_severity": None,
            })
        return rows
