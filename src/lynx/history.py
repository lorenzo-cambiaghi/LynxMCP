"""The git history of a codebase source: how often its files change, who
wrote them, which files change together, and which commits fixed bugs.

The history lives in a small SQLite store next to the source's index. Each
question first brings it up to date, reading only the commits made since
the last one, so it is never behind the checkout. Paths follow renames: the
commits of `old.py` count for the file now called `new.py`. Everything is
git and SQL, with no model.

What the numbers mean:

- churn: lines added plus lines removed, over a window of days;
- co-change: two files changed by the same commit, counted over the commits
  of a normal size (a commit touching more than LARGE_COMMIT files is a
  sweep, a rename or a reformat, and ties nothing together);
- owners: authors by the commits they made to the target, one per email
  (or per name when a commit has none), as the repository's .mailmap maps
  them; the bus factor is the fewest authors behind 80% of those commits;
- fix commits: commits whose message says fix, bug, hotfix, regression or
  crash (`fix:` and `fix(..):` included), and the words of the language the
  source writes its commits in (`language.commits`: an Italian history says
  correzione, corregge, difetto, regressione, guasto, rotto). A rule on
  words, and said so.
"""
from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

LARGE_COMMIT = 40
FIX_MESSAGE = re.compile(r"(?i)(^(fix|hotfix|bugfix)(\([^)]*\))?!?:)|\b(fix|fixes|fixed|bug|bugs|bugfix|hotfix|regression|crash)\b")
# The words that say a fix in a language other than English, added to the
# English ones (a history mixes them). Words that also mean something else
# stay out: Italian "corretto" is as often "right" as "corrected", and
# "risolti" is as often a merge's conflicts as a bug.
FIX_WORDS = {
    # "rotta" and "rotte" are also a ship's course and routes: the masculine forms only.
    "it": r"correzion[ei]|corregg\w*|difett[oi]|regression[ei]|guast[oaie]|rott[oi]",
}


def _codes(language) -> list:
    """`"en,it"` -> ["en", "it"], sorted (the same languages, one key)."""
    return sorted({c.strip().lower() for c in str(language or "en").split(",") if c.strip()}) or ["en"]


def fix_key(language) -> str:
    """The languages a fix rule reads, as the history store records them:
    English and those with words of their own (`"it"`, `"en,it"` and
    `"it,de"` are one rule, "en,it")."""
    return ",".join(sorted({"en"} | {c for c in _codes(language) if c in FIX_WORDS}))


def fix_pattern(language: str = "en") -> "re.Pattern":
    """The fix rule for a history written in `language`: ISO 639-1 codes,
    several separated by commas; English always counts."""
    words = [FIX_WORDS[c] for c in _codes(language) if c in FIX_WORDS]
    if not words:
        return FIX_MESSAGE
    return re.compile(FIX_MESSAGE.pattern + rf"|\b({'|'.join(words)})\b")


def history_for(source_config: dict, storage_dir) -> "GitHistory":
    """The GitHistory of a codebase source, with its commits' language."""
    return GitHistory(source_config["path"], store_for(storage_dir),
                      commit_language=(source_config.get("language") or {}).get("commits", "en"))


_SCHEMA = 1
_SEP_RECORD, _SEP_FIELD = "\x1e", "\x1f"


_ESCAPES = {"n": b"\n", "t": b"\t", '"': b'"', "\\": b"\\", "a": b"\a", "b": b"\b", "f": b"\f",
            "r": b"\r", "v": b"\v"}
_BRACE_RENAME = re.compile(r"\{([^{}]*) => ([^{}]*)\}")


def unquote_git_path(p: str) -> str:
    """A path as git writes it, unquoted: git puts a path with a quote, a
    backslash or a control character between double quotes, with C escapes
    and octal bytes (`core.quotepath=off` keeps the rest as it is)."""
    if len(p) < 2 or p[0] != '"' or p[-1] != '"':
        return p
    s, out, i = p[1:-1], bytearray(), 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            n = s[i + 1]
            if n in "01234567" and i + 3 < len(s) + 1 and all(x in "01234567" for x in s[i + 1:i + 4]):
                out.append(int(s[i + 1:i + 4], 8) & 0xFF)
                i += 4
                continue
            out += _ESCAPES.get(n, n.encode("utf-8"))
            i += 2
            continue
        out += c.encode("utf-8")
        i += 1
    return out.decode("utf-8", errors="replace")


# A diff read line by line names its files with these prefixes whatever the
# user's diff.noprefix or diff.mnemonicPrefix say.
DIFF_PREFIXES = ("--src-prefix=a/", "--dst-prefix=b/")


def diff_header_path(rest: str, side: str) -> "str | None":
    """The path of a `--- ` or `+++ ` line of a diff made with
    DIFF_PREFIXES (`rest` is what follows the marker, `side` "a" or "b"):
    unquoted, without the tab git writes after a name with a space, without
    its prefix; None for /dev/null."""
    p = unquote_git_path(rest.rstrip("\t"))
    return p[2:] if p.startswith(side + "/") else None


def _rename(path: str):
    """(old, new) for a numstat path that records a rename, else None:
    `old => new`, or `src/{a => b}/f.py` for the part that changed. The
    braces of the rename are the pair with ` => ` inside: a path may hold
    braces of its own (`routes/{id}/{old.ts => new.ts}`)."""
    if " => " not in path:
        return None
    m = _BRACE_RENAME.search(path)
    if m:
        head, tail = path[:m.start()], path[m.end():]
        return ((head + m.group(1) + tail).replace("//", "/"),
                (head + m.group(2) + tail).replace("//", "/"))
    old, new = path.split(" => ", 1)
    return unquote_git_path(old), unquote_git_path(new)


_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", re.M)


def hunk_ranges(diff: str) -> list:
    """The (first, last) lines each hunk of a unified diff changed on its
    new side; a hunk that only removed lines marks the line it removed
    them at."""
    out = []
    for m in _HUNK.finditer(diff or ""):
        start, count = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
        out.append((max(start, 1), max(start, 1) + max(count, 1) - 1))
    return out


def store_for(source_storage_dir) -> Path:
    """Where a source's history lives: next to its index."""
    return Path(source_storage_dir) / "history" / "history.sqlite"


class GitHistoryError(RuntimeError):
    """The source is not in a git repository, or git is missing."""


class GitHistory:
    def __init__(self, source_path, store_path, commit_language: str = "en"):
        self.source = os.path.normpath(os.path.abspath(str(source_path)))
        self.store_path = Path(store_path)
        self.commit_language = ",".join(_codes(commit_language))
        self._fix = fix_pattern(self.commit_language)
        self._fix_key = fix_key(self.commit_language)
        self._lock = threading.Lock()
        self._top = None
        self._prefix = None

    # ------------------------------------------------------------------
    # git and the store
    # ------------------------------------------------------------------

    def _git(self, *args, check=True) -> str:
        try:
            r = subprocess.run(["git", "-C", self.source, *args], capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except FileNotFoundError as e:
            raise GitHistoryError("git is not installed or not on PATH") from e
        if check and r.returncode != 0:
            raise GitHistoryError(r.stderr.strip() or f"git {args[0]} failed")
        return r.stdout

    def _is_ancestor(self, a: str, b: str) -> bool:
        r = subprocess.run(["git", "-C", self.source, "merge-base", "--is-ancestor", a, b], capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.returncode == 0

    def _locate(self) -> None:
        if self._top is not None:
            return
        top = self._git("rev-parse", "--show-toplevel").strip()
        if not top:
            raise GitHistoryError(f"{self.source} is not in a git repository")
        self._top = os.path.normpath(top)
        rel = os.path.relpath(self.source, self._top).replace("\\", "/")
        self._prefix = "" if rel == "." else rel.rstrip("/") + "/"

    def _connect(self) -> sqlite3.Connection:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        # Several Lynx processes can serve one index (owner and followers).
        db = sqlite3.connect(str(self.store_path), timeout=30)
        # Readers in other processes keep reading while one of them writes.
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS commits (id INTEGER PRIMARY KEY, hash TEXT UNIQUE, ts INTEGER,
                author TEXT, author_key TEXT, subject TEXT, fix INTEGER, nfiles INTEGER);
            CREATE TABLE IF NOT EXISTS changes (commit_id INTEGER, path TEXT, added INTEGER, deleted INTEGER);
            CREATE INDEX IF NOT EXISTS changes_path ON changes(path);
            CREATE INDEX IF NOT EXISTS changes_commit ON changes(commit_id);
        """)
        return db

    def _relabel_fixes(self, db) -> None:
        """Mark the fix commits again from their subjects, which the store
        keeps, when the language of the commits changed: no git, no re-read.
        A store from before the setting was read with the English words."""
        held = self._meta(db, "fix_lang") or "en"
        if held == self._fix_key:
            return
        # One writer at a time, the language read again inside: another
        # process may have relabeled the store meanwhile. Inside a
        # transaction the caller opened, the work joins it.
        began = not db.in_transaction
        if began:
            db.execute("BEGIN IMMEDIATE")
        try:
            if (self._meta(db, "fix_lang") or "en") != self._fix_key:
                rows = db.execute("SELECT id, subject FROM commits").fetchall()
                db.executemany("UPDATE commits SET fix = ? WHERE id = ?",
                               [(1 if self._fix.search(s or "") else 0, i) for i, s in rows])
                db.execute("INSERT OR REPLACE INTO meta VALUES ('fix_lang', ?)", (self._fix_key,))
            if began:
                db.commit()
        except BaseException:
            if began:
                db.rollback()
            raise

    def _meta(self, db, key):
        row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def is_ready(self) -> bool:
        """Whether the store has read the history once: the first read of a
        long history takes tens of seconds, the next ones read what is new."""
        if not self.store_path.exists():
            return False
        try:
            db = sqlite3.connect(str(self.store_path), timeout=5)
            try:
                row = db.execute("SELECT value FROM meta WHERE key = 'head'").fetchone()
            finally:
                db.close()
        except sqlite3.Error:
            return False
        return bool(row and row[0])

    def update(self) -> dict:
        """Read the commits since the last update (all of them the first
        time, or when the branch no longer contains the last one read)."""
        self._locate()
        with self._lock:
            db = self._connect()
            try:
                head = self._git("rev-parse", "--verify", "-q", "HEAD", check=False).strip()
                if not head:
                    return {"commits": 0, "read": 0}
                last = self._meta(db, "head")
                if self._meta(db, "schema") != str(_SCHEMA) or self._meta(db, "prefix") != self._prefix:
                    last = None
                else:
                    self._relabel_fixes(db)
                if last == head:
                    return {"commits": db.execute("SELECT count(*) FROM commits").fetchone()[0], "read": 0}
                # A last commit the branch no longer contains (a rebase, a
                # checkout of another branch): read the branch again.
                incremental = bool(last) and self._is_ancestor(last, head)
                rng = f"{last}..{head}" if incremental else head
                args = ["-c", "core.quotepath=off", "log", "--no-merges", "--numstat", "-M", "--no-color",
                        "--format=%x1e%H%x1f%at%x1f%aN%x1f%aE%x1f%s", rng]  # %aN/%aE: .mailmap merges identities
                if self._prefix:  # from the top: git runs in the source folder
                    args += ["--", f":(top){self._prefix}"]
                # git first: if it fails, the store keeps what it had. Then the
                # wipe and the new rows in one transaction, taken before any
                # write, so another process never sees, nor commits, half.
                out = self._git(*args)
                db.execute("BEGIN IMMEDIATE")
                if not incremental:
                    for table in ("commits", "changes", "meta"):
                        db.execute(f"DELETE FROM {table}")
                read = self._ingest(db, out, incremental)
                db.execute("INSERT OR REPLACE INTO meta VALUES ('head', ?)", (head,))
                db.execute("INSERT OR REPLACE INTO meta VALUES ('schema', ?)", (str(_SCHEMA),))
                db.execute("INSERT OR REPLACE INTO meta VALUES ('prefix', ?)", (self._prefix,))
                db.execute("INSERT OR REPLACE INTO meta VALUES ('fix_lang', ?)", (self._fix_key,))
                db.commit()
                return {"commits": db.execute("SELECT count(*) FROM commits").fetchone()[0], "read": read}
            finally:
                db.close()

    def _ingest(self, db, out: str, incremental: bool) -> int:
        """Store `git log --numstat` output, newest commit first. A rename
        sends the older commits of the old path to the file's current name;
        on an update, the rows already stored follow the renames too."""
        before = db.execute("SELECT coalesce(max(id), 0) FROM commits").fetchone()[0]
        alias: dict = {}
        read = 0
        for record in out.split(_SEP_RECORD):
            if not record.strip():
                continue
            header, _, body = record.partition("\n")
            parts = header.split(_SEP_FIELD)
            if len(parts) < 5:
                continue
            sha, ts, name, email, subject = parts[0], parts[1], parts[2], parts[3], _SEP_FIELD.join(parts[4:])
            rows = []
            for line in body.splitlines():
                cols = line.split("\t")
                if len(cols) != 3:
                    continue
                added = int(cols[0]) if cols[0].isdigit() else 0
                deleted = int(cols[1]) if cols[1].isdigit() else 0
                ren = _rename(cols[2])
                if ren:
                    old, new = ren
                    cur = alias.get(new, new)
                    alias[old] = cur
                    path = cur
                else:
                    plain = unquote_git_path(cols[2])
                    path = alias.get(plain, plain)
                rows.append((path, added, deleted))
            who = email.strip().lower() or "name:" + " ".join(name.lower().split())
            key = hashlib.sha1(who.encode("utf-8")).hexdigest()[:12]
            cur = db.execute("INSERT OR IGNORE INTO commits (hash, ts, author, author_key, subject, fix, nfiles)"
                             " VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (sha, int(ts or 0), name, key, subject, 1 if self._fix.search(subject) else 0, len(rows)))
            if cur.rowcount:
                cid = cur.lastrowid
                db.executemany("INSERT INTO changes VALUES (?, ?, ?, ?)", [(cid, p, a, d) for p, a, d in rows])
                read += 1
        if incremental and alias:
            # Through names no path can have, so that a chain (b -> old while
            # old -> new) or a swap moves each stored row once.
            items = list(alias.items())
            for i, (old, _) in enumerate(items):
                db.execute("UPDATE changes SET path = ? WHERE path = ? AND commit_id <= ?", (f"\x00{i}", old, before))
            for i, (_, new) in enumerate(items):
                db.execute("UPDATE changes SET path = ? WHERE path = ?", (new, f"\x00{i}"))
        return read

    # ------------------------------------------------------------------
    # Questions
    # ------------------------------------------------------------------

    def _target(self, target: str):
        """The repository path of a source-relative target, and whether it
        is a folder ('' or '.' is the whole source)."""
        self._locate()  # a read with update=False may come first
        t = (target or "").replace("\\", "/").strip("/")
        if t in ("", "."):
            return self._prefix.rstrip("/"), True
        full = os.path.join(self.source, t)
        return (self._prefix + t), os.path.isdir(full)

    def _where(self, path: str, folder: bool):
        if not folder:
            return "ch.path = ?", (path,)
        if not path:
            return "1 = 1", ()
        return "ch.path >= ? AND ch.path < ?", (path + "/", path + "0")

    def _show(self, repo_path: str) -> str:
        return repo_path[len(self._prefix):] if self._prefix and repo_path.startswith(self._prefix) else repo_path

    def summary(self, target: str = "", days: int = 180, now: float | None = None, update: bool = True) -> dict:
        """What the history says about a file or a folder of the source.
        `update=False` reads the store as it is (a caller that updated it
        once for many questions)."""
        if update:
            self.update()
        path, folder = self._target(target)
        where, args = self._where(path, folder)
        since = int((now or time.time()) - days * 86400)
        db = self._connect()
        try:
            q = (f"SELECT count(DISTINCT c.id), coalesce(sum(ch.added + ch.deleted), 0), min(c.ts), max(c.ts)"
                 f" FROM changes ch JOIN commits c ON c.id = ch.commit_id WHERE {where}")
            total, lines, first, last = db.execute(q, args).fetchone()
            if not total:
                return {"target": target or ".", "folder": folder, "commits": 0, "days": days}
            recent, recent_lines = db.execute(
                f"SELECT count(DISTINCT c.id), coalesce(sum(ch.added + ch.deleted), 0)"
                f" FROM changes ch JOIN commits c ON c.id = ch.commit_id WHERE {where} AND c.ts >= ?",
                args + (since,)).fetchone()
            owners = [{"author": a, "commits": n, "last": t} for a, n, t in db.execute(
                f"SELECT max(c.author), count(DISTINCT c.id) n, max(c.ts) FROM changes ch JOIN commits c"
                f" ON c.id = ch.commit_id WHERE {where} GROUP BY c.author_key ORDER BY n DESC, max(c.author)", args)]
            covered, bus = 0, 0
            for o in owners:
                if covered >= 0.8 * total:
                    break
                covered += o["commits"]
                bus += 1
            fixes = db.execute(
                f"SELECT DISTINCT c.hash, c.ts, c.subject FROM changes ch JOIN commits c ON c.id = ch.commit_id"
                f" WHERE {where} AND c.fix = 1 ORDER BY c.ts DESC", args).fetchall()
            out = {
                "target": target or ".", "folder": folder, "days": days,
                "commits": total, "lines": lines, "first": first, "last": last,
                "recent_commits": recent, "recent_lines": recent_lines,
                "owners": owners[:5], "authors": len(owners), "bus_factor": bus,
                "fix_commits": len(fixes),
                "fixes": [{"commit": h[:10], "date": t, "subject": s} for h, t, s in fixes[:5]],
            }
            if folder:
                out["hotspots"] = [{"path": self._show(p), "commits": n, "lines": ln} for p, n, ln in db.execute(
                    f"SELECT ch.path, count(DISTINCT c.id) n, sum(ch.added + ch.deleted) ln FROM changes ch"
                    f" JOIN commits c ON c.id = ch.commit_id WHERE {where} AND c.ts >= ?"
                    f" GROUP BY ch.path ORDER BY n DESC, ln DESC, ch.path LIMIT 10", args + (since,))
                    if os.path.exists(os.path.join(self._top, p))]
            else:
                out["co_changes"] = self._co_changes(db, path)
            return out
        finally:
            db.close()

    def recent(self, target: str = "", limit: int = 5, update: bool = True) -> list:
        """The newest commits that touched a file or a folder: hash, date,
        author, subject and whether it is a fix."""
        if update:
            self.update()
        path, folder = self._target(target)
        where, args = self._where(path, folder)
        db = self._connect()
        try:
            return [{"commit": h[:10], "date": t, "author": a, "subject": s, "fix": bool(f)}
                    for h, t, a, s, f in db.execute(
                        f"SELECT DISTINCT c.hash, c.ts, c.author, c.subject, c.fix FROM changes ch"
                        f" JOIN commits c ON c.id = ch.commit_id WHERE {where} ORDER BY c.ts DESC LIMIT ?",
                        args + (limit,))]
        finally:
            db.close()

    def _co_changes(self, db, path: str, limit: int = 10) -> list:
        """The files that change in the same commits as `path`, with how many
        commits they share and the share of `path`'s commits that is."""
        own = db.execute("SELECT count(DISTINCT c.id) FROM changes ch JOIN commits c ON c.id = ch.commit_id"
                         " WHERE ch.path = ? AND c.nfiles <= ?", (path, LARGE_COMMIT)).fetchone()[0]
        if not own:
            return []
        rows = db.execute(
            "SELECT o.path, count(DISTINCT c.id) n FROM changes ch JOIN commits c ON c.id = ch.commit_id"
            " JOIN changes o ON o.commit_id = c.id AND o.path != ch.path"
            " WHERE ch.path = ? AND c.nfiles <= ? GROUP BY o.path HAVING n >= 2 ORDER BY n DESC, o.path",
            (path, LARGE_COMMIT)).fetchall()
        out = []
        for p, n in rows:
            if self._prefix and not p.startswith(self._prefix):
                continue
            if not os.path.exists(os.path.join(self._top, p)):
                continue  # a file deleted since: nothing to change with it now
            out.append({"path": self._show(p), "together": n, "share": round(n / own, 2)})
            if len(out) >= limit:
                break
        return out

    def co_changes(self, target: str, limit: int = 10) -> list:
        """The files that change in the same commits as a source file."""
        self.update()
        path, _ = self._target(target)
        db = self._connect()
        try:
            return self._co_changes(db, path, limit)
        finally:
            db.close()

    def fix_counts(self, targets) -> dict:
        """Source path -> (fix commits, date of the latest) for each file
        that has any."""
        self.update()
        db = self._connect()
        try:
            out = {}
            for t in targets:
                path, _ = self._target(t)
                n, last = db.execute(
                    "SELECT count(DISTINCT c.id), max(c.ts) FROM changes ch JOIN commits c ON c.id = ch.commit_id"
                    " WHERE ch.path = ? AND c.fix = 1", (path,)).fetchone()
                if n:
                    out[t] = (n, last)
            return out
        finally:
            db.close()

    def fix_hunks(self, target: str, limit: int = 6) -> list:
        """The latest `limit` fix commits of a source file, each with its
        time, subject, the file as that commit left it and the line ranges
        it changed there: what tells which functions the fixes went to.
        A commit made when the file had another name is skipped."""
        self.update()
        path, _ = self._target(target)
        db = self._connect()
        try:
            rows = db.execute(
                "SELECT DISTINCT c.hash, c.ts, c.subject FROM changes ch JOIN commits c ON c.id = ch.commit_id"
                " WHERE ch.path = ? AND c.fix = 1 ORDER BY c.ts DESC LIMIT ?", (path, limit)).fetchall()
        finally:
            db.close()
        if not rows:
            return []
        # Two git processes for all of them: one diff, one batch of blobs
        # (on Windows a git process costs tens of milliseconds by itself).
        shas = [sha for sha, _ts, _s in rows]
        diffs = {}
        out_text = self._git("show", "-U0", "--no-color", f"--format={_SEP_RECORD}%H", *shas,
                             "--", f":(top){path}", check=False)
        for record in out_text.split(_SEP_RECORD):
            sha, _, diff = record.partition("\n")
            if sha.strip():
                diffs[sha.strip()] = diff
        contents = self._blobs([f"{sha}:{path}" for sha in shas])
        out = []
        for (sha, ts, subject), content in zip(rows, contents):
            ranges = hunk_ranges(diffs.get(sha, ""))
            if content and ranges:
                out.append({"commit": sha[:10], "date": ts, "subject": subject,
                            "content": content, "ranges": ranges})
        return out

    def _blobs(self, specs: list) -> list:
        """The text of each `rev:path` (None for one git does not have), read
        by one `git cat-file --batch`."""
        try:
            r = subprocess.run(["git", "-C", self.source, "cat-file", "--batch"],
                               input=("\n".join(specs) + "\n").encode("utf-8"), capture_output=True,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except FileNotFoundError as e:
            raise GitHistoryError("git is not installed or not on PATH") from e
        data, at, out = r.stdout, 0, []
        for _spec in specs:
            end = data.find(b"\n", at)
            if end < 0:
                out.append(None)
                continue
            header = data[at:end].split()
            at = end + 1
            if len(header) < 3 or header[-1] == b"missing" or not header[2].isdigit():
                out.append(None)
                continue
            size = int(header[2])
            out.append(data[at:at + size].decode("utf-8", errors="replace"))
            at += size + 1
        return out

    def recent_sizes(self, n: int = 200) -> list:
        """(lines changed, files touched) of the source's last `n` commits."""
        self.update()
        db = self._connect()
        try:
            return db.execute(
                "SELECT sum(ch.added + ch.deleted), count(*) FROM commits c JOIN changes ch ON ch.commit_id = c.id"
                " GROUP BY c.id ORDER BY max(c.ts) DESC, c.id DESC LIMIT ?", (n,)).fetchall()
        finally:
            db.close()

    def commit_index(self, days: int = 180, now: float | None = None) -> dict:
        """Per file of the source, the ids of the commits that touched it and
        its lines changed in the window; per commit, its time, author and
        whether it is a fix. What a folder's numbers are added up from
        without counting twice a commit that touched two of its files."""
        self.update()
        since = int((now or time.time()) - days * 86400)
        db = self._connect()
        try:
            where, args = self._where(self._prefix.rstrip("/"), True)
            files: dict = {}
            lines: dict = {}
            for p, cid, ts, n in db.execute(
                    f"SELECT ch.path, c.id, c.ts, ch.added + ch.deleted FROM changes ch"
                    f" JOIN commits c ON c.id = ch.commit_id WHERE {where}", args):
                key = self._show(p)
                files.setdefault(key, set()).add(cid)
                if ts >= since:
                    lines[key] = lines.get(key, 0) + n
            commits = {cid: (ts, author, fix, nfiles) for cid, ts, author, fix, nfiles in db.execute(
                "SELECT id, ts, author_key, fix, nfiles FROM commits")}
            return {"files": files, "lines": lines, "commits": commits, "since": since, "days": days}
        finally:
            db.close()

    def file_stats(self, days: int = 180, now: float | None = None) -> dict:
        """Per file of the source: commits and lines changed in the window,
        commits ever, fix commits ever, authors ever, last change. For
        overlays and rankings over a whole codebase."""
        self.update()
        since = int((now or time.time()) - days * 86400)
        db = self._connect()
        try:
            where, args = self._where(self._prefix.rstrip("/"), True)
            out = {}
            for p, n, fixes, authors, last, rn, rl in db.execute(
                    f"SELECT ch.path, count(DISTINCT c.id), count(DISTINCT CASE WHEN c.fix = 1 THEN c.id END),"
                    f" count(DISTINCT c.author_key), max(c.ts),"
                    f" count(DISTINCT CASE WHEN c.ts >= ? THEN c.id END),"
                    f" coalesce(sum(CASE WHEN c.ts >= ? THEN ch.added + ch.deleted END), 0)"
                    f" FROM changes ch JOIN commits c ON c.id = ch.commit_id WHERE {where} GROUP BY ch.path",
                    (since, since) + args):
                out[self._show(p)] = {"commits": n, "fixes": fixes, "authors": authors, "last": last,
                                      "recent_commits": rn, "recent_lines": rl}
            return out
        finally:
            db.close()
