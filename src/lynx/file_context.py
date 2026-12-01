"""What an agent should know about a file when it reads or edits it, for
Claude Code's PostToolUse hook (type mcp_tool) on Read, Edit, Write and
MultiEdit.

An agent that opens a file sees its text and nothing of its place in the
project: who leans on it, which files change with it, where the fixes went,
whether a test reaches it. Lynx has all of that already (the graph, the git
history, the test reach); the hook puts a few lines of it next to the file,
once per file and session, at the moment the agent is looking at it:

- after the first Read: the files that use it, the files that usually change
  with it, its fix commits and the functions they touched, its rank among
  the hotspots, the tests that call into it or that none reaches it;
- after an edit: the files that usually change with it and that this session
  has not edited yet (what a complete change of this kind also touched), and
  the fixes that went to the code just edited.

Sessions also see each other. One Lynx server can serve every session on a
machine (`lynx serve --http`), and stdio servers on one index share its
storage folder, so the sessions' reads and edits go to one log there: a
session about to work on a file hears that another one edited it a few
minutes ago, and which functions. A client with one process per session
cannot know that.

Probe of 2026-12-01 (Claude Code 2.1.333, headless): the hook JSON's
`additionalContext` of a PostToolUse and of a PreToolUse `mcp_tool` hook
reaches the model, and the hook input can carry `${session_id}`,
`${tool_name}` and `${tool_input.file_path}`.

Everything here is deterministic and reads no model. Standard library only;
the server gathers the facts.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

# Another session's edit is news for this long.
OTHERS_WINDOW = 3600
# The log forgets what is older than this.
KEEP_SECONDS = 2 * 86400
# Files that change with this one: shown when they shared at least this many
# commits and this share of the file's own.
PARTNER_MIN_COMMITS = 3
PARTNER_MIN_SHARE = 0.3
MAX_PARTNERS = 3
MAX_NAMES = 3
# A hotspot is worth a line when it ranks this high.
HOTSPOT_TOP = 20
# An edit warns about fixes this recent.
RECENT_FIX_DAYS = 90

READ_TOOLS = frozenset({"Read"})
EDIT_TOOLS = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})


def store_for(source_storage_dir) -> Path:
    return Path(source_storage_dir) / "sessions.sqlite"


class SessionLog:
    """Who read and edited which file, per session, in a small SQLite file
    in the source's storage folder: every Lynx process serving that source
    (the shared server, an owner and its followers) writes to the same one.

    kind: 'read' and 'edit' (what the session did, `detail` naming the
    functions an edit touched), 'shown' and 'shown_edit' (what Lynx already
    told it about the file), 'told' (the last time it heard about other
    sessions' edits of the file)."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._pruned = 0.0

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(str(self.path), timeout=5)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE IF NOT EXISTS events (session TEXT, file TEXT, kind TEXT, ts REAL, detail TEXT)")
        db.execute("CREATE INDEX IF NOT EXISTS events_file ON events(file, kind)")
        return db

    def _prune(self, db, now: float) -> None:
        if now - self._pruned < 3600:
            return
        self._pruned = now
        db.execute("DELETE FROM events WHERE ts < ?", (now - KEEP_SECONDS,))

    def record(self, session: str, file: str, kind: str, detail: str = "", now: Optional[float] = None) -> None:
        now = now if now is not None else time.time()
        with self._lock:
            db = self._connect()
            try:
                self._prune(db, now)
                db.execute("INSERT INTO events VALUES (?, ?, ?, ?, ?)", (session, file, kind, now, detail))
                db.commit()
            finally:
                db.close()

    def has(self, session: str, file: str, kind: str) -> bool:
        with self._lock:
            db = self._connect()
            try:
                return db.execute("SELECT 1 FROM events WHERE session = ? AND file = ? AND kind = ? LIMIT 1",
                                  (session, file, kind)).fetchone() is not None
            finally:
                db.close()

    def last(self, session: str, file: str, kind: str) -> float:
        with self._lock:
            db = self._connect()
            try:
                row = db.execute("SELECT max(ts) FROM events WHERE session = ? AND file = ? AND kind = ?",
                                 (session, file, kind)).fetchone()
                return float(row[0] or 0.0)
            finally:
                db.close()

    def edits_by_others(self, session: str, file: str, since: float) -> list:
        """[(other session, time of its last edit of `file`, functions it
        edited there)] for the edits after `since`, the latest first."""
        with self._lock:
            db = self._connect()
            try:
                rows = db.execute(
                    "SELECT session, ts, detail FROM events WHERE file = ? AND kind = 'edit' AND session != ?"
                    " AND ts > ? ORDER BY ts DESC", (file, session, since)).fetchall()
            finally:
                db.close()
        out: dict = {}
        for other, ts, detail in rows:
            entry = out.setdefault(other, [ts, []])
            for name in (detail or "").split(","):
                if name and name not in entry[1]:
                    entry[1].append(name)
        return [(other, ts, names) for other, (ts, names) in out.items()]

    def edited_files(self, session: str) -> set:
        with self._lock:
            db = self._connect()
            try:
                return {f for (f,) in db.execute(
                    "SELECT DISTINCT file FROM events WHERE session = ? AND kind = 'edit'", (session,))}
            finally:
                db.close()


def fix_spots(hunks: list, extract: Callable[[str], list]) -> list:
    """[(function, fix commits that touched it)] from `fix_hunks` of a file,
    most touched first. `extract(content)` gives the graph nodes of the file
    as that commit left it (graph/extractor.py), so the lines map to the
    functions they were in then, not to whatever sits on them today."""
    from .change_risk import _symbols_hit
    counts: Counter = Counter()
    for h in hunks:
        try:
            nodes = extract(h["content"])
        except Exception:
            continue
        hit = {d.get("label") for _n, d in _symbols_hit([(n.get("id"), n) for n in nodes], h["ranges"])
               if d.get("label")}
        counts.update(hit)
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def _ago(ts: float, now: float) -> str:
    s = max(0, int(now - ts))
    if s < 90:
        return "a minute ago"
    if s < 3600:
        return f"{s // 60} minutes ago"
    if s < 2 * 3600:
        return "an hour ago"
    if s < 86400:
        return f"{s // 3600} hours ago"
    return f"{s // 86400} days ago"


def _day(ts) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else "?"


def _names(items, total: int) -> str:
    shown = ", ".join(items[:MAX_NAMES])
    return shown + (f" and {total - MAX_NAMES} more" if total > MAX_NAMES else "")


def _partners(facts: dict, leave_out: set = frozenset()) -> list:
    return [p for p in facts.get("partners") or ()
            if p.get("together", 0) >= PARTNER_MIN_COMMITS and p.get("share", 0) >= PARTNER_MIN_SHARE
            and p.get("path") not in leave_out][:MAX_PARTNERS]


def _partner_text(partners: list) -> str:
    return ", ".join(f"{p['path']} ({p['together']} commits, {round(p['share'] * 100)}%)" for p in partners)


def read_lines(facts: dict) -> list:
    """What to say after the first Read of a file."""
    out = []
    if facts.get("graph"):
        n = facts.get("dependents") or 0
        if n:
            out.append(f"Imported or called from {n} other file{'s' if n != 1 else ''} (as the graph resolves them): "
                       f"{_names(facts.get('dependent_files') or [], n)}.")
        else:
            out.append("No other file imports it or calls into it (as far as the graph resolves).")
    partners = _partners(facts)
    if partners:
        out.append("Usually changes together with: " + _partner_text(partners) + ".")
    fixes = facts.get("fix_commits") or 0
    if fixes:
        last = (facts.get("fixes") or [{}])[0]
        line = (f"{fixes} fix commit{'s' if fixes != 1 else ''} touched it, the last on {_day(last.get('date'))}"
                f" ({last.get('subject', '')!r})")
        spots = [f"{name} ({n})" for name, n in (facts.get("fix_spots") or [])[:MAX_NAMES]]
        out.append(line + (f"; in {', '.join(spots)}" if spots else "") + ".")
    rank = facts.get("rank")
    if rank and rank[0] <= HOTSPOT_TOP:
        out.append(f"Hotspot {rank[0]} of {rank[1]} files: {facts.get('recent_commits') or 0} commits in "
                   f"{facts.get('days') or 180} days on {facts.get('branches') or 0} branches.")
    cov = facts.get("coverage")
    if cov and cov.get("coverable"):
        line = (f"Coverage report: the tests run {cov['covered']} of its {cov['coverable']} lines "
                f"({round(100 * cov['covered'] / cov['coverable'])}%)")
        if cov.get("untested"):
            line += "; none of " + _names(cov["untested"], len(cov["untested"]))
        out.append(line + ".")
    tests = facts.get("tests") or []
    if tests:
        out.append(f"Tests that call into it: {_names(tests, len(tests))}.")
    elif facts.get("reached") is False and facts.get("functions"):
        out.append("No test reaches its functions through calls (read from the graph, no test was run).")
    from .vendor_docs import line_for
    out += line_for(facts.get("vendor_docs") or [])
    uses = facts.get("engine_uses") or []
    if uses:
        files = len({asset for asset, _obj in uses})
        shown = [f"{asset} ({obj})" if obj else asset for asset, obj in uses[:MAX_NAMES]]
        what = "scene, prefab or asset" if files == 1 else "scenes, prefabs or assets"
        out.append(f"Attached in {files} {what}: " + _names(shown, len(uses))
                   + ". They save its serialized fields: one renamed or removed loses the values they hold.")
    if facts.get("decisions"):
        out.append("Decisions that govern it: " + "; ".join(facts["decisions"]) + ".")
    if (facts.get("authors") or 0) >= 2 and facts.get("bus_factor") == 1:
        out.append(f"One of its {facts['authors']} authors wrote most of it.")
    return out


def edit_lines(facts: dict, edited: set, symbols: list, now: float) -> list:
    """What to say after the first edit of a file: what usually changes with
    it and this session has not touched, and the fixes that went to the code
    just edited (or recent ones to the file)."""
    out = []
    r = facts.get("recipe")
    if r:
        n = len(r["siblings"])
        files = ", ".join(f"{f['path']} ({f['commits']} of {n})" for f in r["files"][:MAX_PARTNERS + 1]
                          if f["path"] not in edited)
        new = ", ".join(f"a new {f['pattern']}" for f in r["new_files"][:2])
        if files or new:
            out.append(f"New {r['family']} came with changes to " + (files or "no other file")
                       + (f", and {new}" if new else "") + f" (the {n} latest additions); `recipe` gives the lines.")
    if facts.get("decisions"):
        out.append("Before changing it, the decisions that govern it: " + "; ".join(facts["decisions"]) + ".")
    partners = _partners(facts, leave_out=edited)
    if partners:
        out.append("Commits that change this file usually change " + _partner_text(partners)
                   + " too; not edited in this session yet.")
    spots = dict(facts.get("fix_spots") or [])
    hit = [f"{s} ({spots[s]})" for s in symbols if s in spots]
    if hit:
        out.append(f"Fix commits went to what you just edited before: {', '.join(hit[:MAX_NAMES])}.")
    else:
        recent = [f for f in facts.get("fixes") or () if f.get("date") and now - f["date"] <= RECENT_FIX_DAYS * 86400]
        if len(recent) >= 2:
            out.append(f"{len(recent)} fix commits touched this file in the last {RECENT_FIX_DAYS} days,"
                       f" the last on {_day(recent[0]['date'])}.")
    return out


def decide(tool: str, rel: str, session: str, log: SessionLog, facts: Callable[[], dict], *,
           symbols: Callable[[], list] = lambda: [], now: Optional[float] = None) -> str:
    """The hook's answer for `tool` on the source file `rel`: hook JSON with
    the lines to add, or "{}" for nothing. `facts()` is called only when
    there is something new to say, so a file seen before costs a lookup."""
    now = now if now is not None else time.time()
    session = session or "unknown"
    is_edit = tool in EDIT_TOOLS
    if not is_edit and tool not in READ_TOOLS:
        return "{}"
    lines = []
    since = max(now - OTHERS_WINDOW, log.last(session, rel, "told"))
    others = log.edits_by_others(session, rel, since)
    for other, ts, names in others[:2]:
        what = f": {', '.join(names[:MAX_NAMES])}" if names else ""
        lines.append(f"Another session ({other[:8]}) edited this file {_ago(ts, now)}{what}.")
    if others:
        log.record(session, rel, "told", now=now)
    kind = "shown_edit" if is_edit else "shown"
    touched = (symbols() or []) if is_edit else []
    if not log.has(session, rel, kind):
        f = facts() or {}
        if is_edit:
            lines += edit_lines(f, log.edited_files(session) | {rel}, touched, now)
        else:
            lines += read_lines(f)
        log.record(session, rel, kind, now=now)
    if is_edit:
        log.record(session, rel, "edit", ",".join(touched[:10]), now=now)
    else:
        log.record(session, rel, "read", now=now)
    if not lines:
        return "{}"
    text = f"Lynx on {rel}:\n" + "\n".join(f"- {line}" for line in lines)
    return json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": text}})


# ----------------------------------------------------------------------
# Facts from the graph and the history (the server caches what is costly)
# ----------------------------------------------------------------------

def _norm(path) -> str:
    return os.path.normcase(os.path.normpath(os.path.abspath(str(path))))


def file_index(G) -> dict:
    """Normalised file path -> the graph nodes it holds."""
    out: dict = {}
    for n, d in G.nodes(data=True):
        f = d.get("file")
        if f:
            out.setdefault(_norm(f), []).append(n)
    return out


def graph_facts(G, abs_path: str, root: str, index: dict, reached: Optional[set] = None) -> dict:
    """Who uses the file (other files that import it or call into it, the
    most bound first), which of them are tests, its functions and branches,
    and whether a test reaches any of its functions."""
    from .file_kinds import is_test_path
    me = _norm(abs_path)
    own = index.get(me, [])
    users: Counter = Counter()
    functions, branches = [], 0
    for n in own:
        d = G.nodes[n]
        kind = d.get("kind")
        if kind == "function":
            functions.append(n)
            branches += int(d.get("branches") or 0)
        wanted = ("imports", "imports_from") if kind == "file" else ("calls",)
        if kind not in ("file", "function", "class"):
            continue
        for u, _v, e in G.in_edges(n, data=True):
            if e.get("relation") not in wanted:
                continue
            f = G.nodes[u].get("file")
            if f and _norm(f) != me:
                users[f] += 1
    rel_users = []
    for f, n in sorted(users.items(), key=lambda kv: (-kv[1], kv[0])):
        try:
            rel = os.path.relpath(f, root).replace("\\", "/")
        except ValueError:
            rel = f
        rel_users.append(rel)
    tests = [r for r in rel_users if is_test_path(r)]
    others = [r for r in rel_users if not is_test_path(r)]
    reached_any = None if reached is None else any(n in reached for n in functions)
    return {"graph": True, "dependents": len(others), "dependent_files": others[:MAX_NAMES],
            "tests": tests, "functions": len(functions), "branches": branches, "reached": reached_any}


def ranking(metrics: dict, stats: dict) -> dict:
    """Source-relative path -> (rank, files ranked) by the hotspot score of
    lynx/health.py, commits in the window x sqrt(1 + branches), from
    `health.file_metrics` and `GitHistory.file_stats`."""
    from .health import _score
    rows = []
    for p, m in metrics.items():
        recent = (stats.get(p) or {}).get("recent_commits", 0)
        if recent:
            rows.append((_score(recent, m["branches"]), p))
    rows.sort(key=lambda r: (-r[0], r[1]))
    return {p: (i + 1, len(rows)) for i, (_s, p) in enumerate(rows)}


def symbols_at(content: str, new_string: str, nodes: list) -> list:
    """The functions (or types) of the file now holding the text an edit
    wrote, from the file's own nodes."""
    from .change_risk import _symbols_hit
    if not new_string or not content:
        return []
    at = content.find(new_string)
    if at < 0:
        at = content.find(new_string.strip()[:200]) if new_string.strip() else -1
    if at < 0:
        return []
    first = content.count("\n", 0, at) + 1
    last = first + new_string.count("\n")
    hit = _symbols_hit([(n.get("id"), n) for n in nodes if n.get("kind") in ("function", "class")],
                       [(first, last)])
    return [d.get("label") for _n, d in hit if d.get("label")]
