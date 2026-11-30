"""The git history layer (lynx/history.py): churn, owners, files that change
together, fix commits, renames, incremental reads."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lynx.history import LARGE_COMMIT, GitHistory

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

DAY = 86400
NOW = 1_800_000_000


def _git(root: Path, *args, env=None):
    subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True,
                   env={**os.environ, **(env or {})})


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    return root


def _commit(root: Path, files: dict, msg: str, *, who=("Ann", "ann@example.com"), days_ago=10, mv=None):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    if mv:
        _git(root, "mv", *mv)
    when = f"{NOW - days_ago * DAY} +0000"
    env = {"GIT_AUTHOR_NAME": who[0], "GIT_AUTHOR_EMAIL": who[1], "GIT_COMMITTER_NAME": who[0],
           "GIT_COMMITTER_EMAIL": who[1], "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", msg, env=env)


def _history(tmp_path, source):
    return GitHistory(source, tmp_path / "store" / "history.sqlite")


def test_churn_owners_and_the_bus_factor(tmp_path):
    root = _repo(tmp_path)
    for i in range(4):
        _commit(root, {"a.py": "x\n" * (i + 1)}, f"step {i}", days_ago=400 if i == 0 else 10 + i)
    _commit(root, {"a.py": "y\n"}, "bob's turn", who=("Bob", "bob@example.com"), days_ago=5)
    s = _history(tmp_path, root).summary("a.py", days=180, now=NOW)
    assert s["commits"] == 5 and s["recent_commits"] == 4, s
    assert [(o["author"], o["commits"]) for o in s["owners"]] == [("Ann", 4), ("Bob", 1)]
    assert s["bus_factor"] == 1, "Ann alone made 80% of the commits"


def test_files_that_change_together_and_a_sweep_that_ties_nothing(tmp_path):
    root = _repo(tmp_path)
    for i in range(3):
        _commit(root, {"a.py": f"{i}\n", "b.py": f"{i}\n"}, f"together {i}")
    _commit(root, {"a.py": "c\n", "c.py": "c\n"}, "once with c")
    sweep = {f"gen/f{i}.py": "s\n" for i in range(LARGE_COMMIT)}
    _commit(root, {**sweep, "a.py": "s1\n", "d.py": "s1\n"}, "reformat everything")
    _commit(root, {**{k: "t\n" for k in sweep}, "a.py": "s2\n", "d.py": "s2\n"}, "reformat again")
    s = _history(tmp_path, root).summary("a.py", now=NOW)
    assert s["co_changes"] == [{"path": "b.py", "together": 3, "share": 0.75}], s["co_changes"]


def test_fix_commits_are_the_ones_whose_message_says_so(tmp_path):
    root = _repo(tmp_path)
    _commit(root, {"a.py": "1\n"}, "fix(net): drop the stale peer")
    _commit(root, {"a.py": "2\n"}, "Fixes a crash on close")
    _commit(root, {"a.py": "3\n"}, "prefix handling for paths")
    _commit(root, {"a.py": "4\n"}, "add a debug overlay")
    s = _history(tmp_path, root).summary("a.py", now=NOW)
    assert s["fix_commits"] == 2 and [f["subject"] for f in s["fixes"]] == [
        "Fixes a crash on close", "fix(net): drop the stale peer"]


def test_a_rename_carries_the_history_also_after_an_update(tmp_path):
    root = _repo(tmp_path)
    body = "".join(f"line {i}\n" for i in range(30))
    _commit(root, {"old.py": body}, "first", days_ago=30)
    _commit(root, {"old.py": body + "more\n"}, "second", days_ago=20)
    _commit(root, {}, "rename", mv=("old.py", "new.py"), days_ago=15)
    h = _history(tmp_path, root)
    assert h.summary("new.py", now=NOW)["commits"] == 3
    _commit(root, {}, "rename again", mv=("new.py", "newer.py"), days_ago=10)
    assert h.summary("newer.py", now=NOW)["commits"] == 4, "the stored rows did not follow the rename"
    fresh = GitHistory(root, tmp_path / "fresh" / "history.sqlite")
    assert fresh.summary("newer.py", now=NOW)["commits"] == 4, "two renames read at once lost the oldest commits"


def test_only_the_new_commits_are_read_until_the_history_is_rewritten(tmp_path):
    root = _repo(tmp_path)
    for i in range(3):
        _commit(root, {"a.py": f"{i}\n"}, f"c{i}")
    h = _history(tmp_path, root)
    assert h.update() == {"commits": 3, "read": 3}
    assert h.update() == {"commits": 3, "read": 0}
    _commit(root, {"a.py": "3\n"}, "c3")
    assert h.update() == {"commits": 4, "read": 1}
    _git(root, "reset", "-q", "--hard", "HEAD~2")
    _commit(root, {"a.py": "x\n"}, "another way")
    assert h.update() == {"commits": 3, "read": 3}, "a branch that lost the last commit read is read again"


def test_a_source_inside_a_repository_sees_its_own_paths(tmp_path):
    root = _repo(tmp_path)
    for i in range(2):
        _commit(root, {"sub/x.py": f"{i}\n", "sub/y.py": f"{i}\n", "other/z.py": f"{i}\n"}, f"c{i}")
    _commit(root, {"other/z.py": "only there\n"}, "elsewhere")
    h = _history(tmp_path, root / "sub")
    assert h.update()["commits"] == 2, "a commit outside the source was read"
    whole = h.summary(".", now=NOW)
    assert whole["folder"] and {p["path"] for p in whole["hotspots"]} == {"x.py", "y.py"}
    assert h.summary("x.py", now=NOW)["co_changes"] == [{"path": "y.py", "together": 2, "share": 1.0}]
    assert set(h.file_stats(now=NOW)) == {"x.py", "y.py"}


def test_the_mailmap_makes_one_author_of_two_identities(tmp_path):
    root = _repo(tmp_path)
    _commit(root, {".mailmap": "Bob <bob@example.com> <bob@home.example>\n", "a.py": "1\n"}, "c0",
            who=("Bob", "bob@example.com"))
    _commit(root, {"a.py": "2\n"}, "c1", who=("bobby", "bob@home.example"))
    _commit(root, {"a.py": "3\n"}, "c2", who=("Ann", "ann@example.com"))
    s = _history(tmp_path, root).summary("a.py", now=NOW)
    assert [(o["author"], o["commits"]) for o in s["owners"]] == [("Bob", 2), ("Ann", 1)], s["owners"]


def test_a_path_git_quotes_is_read_back_as_written():
    from lynx.history import unquote_git_path
    assert unquote_git_path(r'"caf\303\251 \"x\".py"') == 'café "x".py'
    assert unquote_git_path("plain/path.py") == "plain/path.py"


def test_a_rename_inside_a_folder_with_braces_of_its_own(tmp_path):
    root = _repo(tmp_path)
    body = "".join(f"line {i}\n" for i in range(30))
    _commit(root, {"routes/{id}/old.ts": body}, "first", days_ago=20)
    _commit(root, {}, "rename", mv=("routes/{id}/old.ts", "routes/{id}/new.ts"), days_ago=10)
    assert _history(tmp_path, root).summary("routes/{id}/new.ts", now=NOW)["commits"] == 2


def test_a_chain_of_renames_read_in_one_update_moves_each_stored_row_once(tmp_path):
    root = _repo(tmp_path)
    body = "".join(f"line {i}\n" for i in range(30))
    _commit(root, {"old.py": body, "b.py": body.replace("line", "row")}, "start", days_ago=30)
    h = _history(tmp_path, root)
    h.update()
    _commit(root, {}, "old becomes new", mv=("old.py", "new.py"), days_ago=20)
    _commit(root, {}, "b takes the old name", mv=("b.py", "old.py"), days_ago=10)
    fresh = GitHistory(root, tmp_path / "fresh" / "history.sqlite")
    for p in ("old.py", "new.py"):
        assert h.summary(p, now=NOW)["commits"] == fresh.summary(p, now=NOW)["commits"] == 2, p


def test_a_git_failure_leaves_the_store_as_it_was(tmp_path, monkeypatch):
    import sqlite3
    root = _repo(tmp_path)
    for i in range(3):
        _commit(root, {"a.py": f"{i}\n"}, f"c{i}")
    h = _history(tmp_path, root)
    h.update()
    _git(root, "reset", "-q", "--hard", "HEAD~1")
    _commit(root, {"a.py": "other\n"}, "rewritten")
    real = h._git

    def failing(*args, **kw):
        if "log" in args:
            raise RuntimeError("git died")
        return real(*args, **kw)

    monkeypatch.setattr(h, "_git", failing)
    with pytest.raises(RuntimeError):
        h.update()
    db = sqlite3.connect(str(tmp_path / "store" / "history.sqlite"))
    assert db.execute("SELECT count(*) FROM commits").fetchone()[0] == 3, "a failed read wiped the store"
