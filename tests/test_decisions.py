"""Decisions kept in the repository (lynx/decisions.py): decision files and
WHY/DECISION comments, what they govern, and their state."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lynx import decisions as dec
from lynx.decisions import Decision, assess, for_file, governs, markers_in, parse_record

NYGARD = """# 3. Retries live in the HTTP client

Date: 2026-10-02

## Status

Superseded by [ADR-0007](0007-retries-in-the-queue.md)

## Context

Callers set different timeouts and three of them forgot to retry.

## Decision

Retries live in `app/http/client.py`, not in the callers.
Callers pass a deadline instead.

Second paragraph, not part of the summary.
"""

MADR = """---
status: accepted
date: 2026-11-20
scope:
  - src/engine/
  - src/render/pass.py
---
# Use one render pass per material

## Considered Options

Two passes, or one pass per material.

## Decision Outcome

One pass per material, batched by `MaterialKey`; see [the pass](src/render/pass.py).
"""

PLAIN = """# Keep the index next to the source

Status: Accepted
Scope: src/lynx/history.py, `src/lynx/sources/`
Pinned: yes

## Decision

The history store lives in the source's storage folder.
"""


def test_a_nygard_record_reads_title_status_date_and_the_decision():
    d = parse_record(NYGARD, "docs/adr/0003-retries-in-the-client.md")
    assert (d.id, d.title, d.status, d.superseded_by, d.date) == (
        "0003", "Retries live in the HTTP client", "superseded", "0007", "2026-10-02")
    assert d.text == "Retries live in `app/http/client.py`, not in the callers. Callers pass a deadline instead."
    assert "app/http/client.py" in d.scope


def test_front_matter_and_links_give_the_scope():
    d = parse_record(MADR, "docs/decisions/0012-render-pass.md")
    assert (d.title, d.status, d.date) == ("Use one render pass per material", "accepted", "2026-11-20")
    assert d.scope == ["src/engine/", "src/render/pass.py"], "the link repeats a scope entry, the name is no path"
    assert d.text.startswith("One pass per material")


def test_a_status_line_a_scope_line_and_a_pin():
    d = parse_record(PLAIN, "decisions/0001-index-next-to-source.md")
    assert (d.title, d.status, d.pinned) == ("Keep the index next to the source", "accepted", True)
    assert d.scope == ["src/lynx/history.py", "src/lynx/sources/"]
    assert parse_record(PLAIN, "decisions/README.md") is None, "not NNNN-title.md: not a record"


CODE_PY = '''import time


def retry(call):
    # WHY: the server drops idle connections after 30 s, so a retry
    # opens a new one instead of reusing the pool.
    return call()


def other():
    msg = "WHY: inside a string is no decision"
    x = 1  # DECISION: x stays 1 for the old clients.
    return msg, x
'''

CODE_CS = '''class Pool {
    /* WHY: pooled to keep GC pauses under 1 ms. */
    void Rent() {}
    // DECISION: no locks here; one thread owns the pool.
    // Measured 2026-10-01.
    void Return() {}
}
'''


def test_why_and_decision_comments_in_any_language():
    py = markers_in(CODE_PY, "app/net.py")
    assert [(d.line, d.title) for d in py] == [
        (5, "the server drops idle connections after 30 s, so a retry opens a new one instead of reusing the pool."),
        (12, "x stays 1 for the old clients.")]
    assert all(d.kind == "inline" and d.status == "accepted" and d.scope == ["app/net.py"] for d in py)
    cs = markers_in(CODE_CS, "Pool.cs")
    assert [d.text for d in cs] == ["pooled to keep GC pauses under 1 ms.",
                                     "no locks here; one thread owns the pool. Measured 2026-10-01."]


def test_what_a_decision_governs():
    d = Decision(id="0001", title="t", status="accepted", path="docs/decisions/0001-t.md",
                 scope=["src/engine/", "./src/render/pass.py", "MaterialKey"])
    assert governs(d, "src/engine/core.py") and governs(d, "src/render/pass.py")
    assert not governs(d, "src/engineering/x.py"), "a folder is a folder, not a prefix of a name"
    assert governs(d, "src/other.py", symbols=["MaterialKey"]) and not governs(d, "src/other.py")
    inline = Decision(id="a.py:3", title="t", status="accepted", path="a.py", kind="inline", scope=["a.py"])
    assert governs(inline, "a.py") and not governs(inline, "b.py")


class _History:
    """commit_index as lynx/history.py gives it: per file the commit ids,
    per commit (time, author, fix, files)."""

    def __init__(self, files: dict, times: dict):
        self.files, self.times, self.reads = files, times, 0

    def commit_index(self, days=180, now=None):
        self.reads += 1
        return {"files": self.files, "commits": {c: (t, "a", 0, 1) for c, t in self.times.items()}}


def test_the_state_of_each_decision(tmp_path):
    (tmp_path / "src" / "engine").mkdir(parents=True)
    (tmp_path / "src" / "busy.py").write_text("x\n", encoding="utf-8")
    mk = lambda i, **kw: Decision(id=f"{i:04d}", title=f"d{i}", path=f"docs/decisions/{i:04d}-d.md",  # noqa: E731
                                  **{"status": "accepted", "scope": ["src/engine/"], **kw})
    records = [
        mk(1, status="superseded"),
        mk(2, status="proposed"),
        mk(3, committed=False),
        mk(4, scope=["src/gone.py"]),
        mk(5, scope=["src/busy.py"], date="2026-01-01"),
        mk(6, date="2026-01-01"),
    ]
    jan = 1767225600  # 2026-01-01 00:00 UTC
    # 12 commits to busy.py after the decision's day, 5 before it.
    times = {c: jan + 3 * 86400 + c for c in range(12)}
    times.update({c: jan - 10 * 86400 + c for c in range(100, 105)})
    history = _History({"src/busy.py": set(range(12)) | set(range(100, 105)), "src/engine/a.py": {1, 2}}, times)
    assess(records, str(tmp_path), history=history)
    assert [d.state for d in records] == ["retired", "background", "background", "stale", "needs review", "in force"]
    assert records[3].missing == ["src/gone.py"] and records[4].commits_since == 12
    assert history.reads == 1, "the history is read once for all the decisions, not once for each"


def test_the_decisions_of_a_file_pinned_first():
    a = Decision(id="0001", title="old", status="accepted", path="d/0001-a.md", scope=["src/"], state="in force")
    b = Decision(id="0004", title="new", status="accepted", path="d/0004-b.md", scope=["src/"], state="in force")
    c = Decision(id="0002", title="law", status="accepted", path="d/0002-c.md", scope=["src/"], state="in force",
                 pinned=True)
    gone = Decision(id="0003", title="gone", status="superseded", path="d/0003-d.md", scope=["src/"], state="retired")
    assert [d.id for d in for_file([a, b, c, gone], "src/x.py")] == ["0002", "0004", "0001"]


def test_adding_a_decision_writes_the_next_numbered_file(tmp_path):
    (tmp_path / "docs" / "adr").mkdir(parents=True)
    (tmp_path / "docs" / "adr" / "0007-earlier.md").write_text("# Earlier\n\nStatus: accepted\n", encoding="utf-8")
    rel = dec.add(str(tmp_path), title="Retries live in the queue", decision="The queue retries; callers never do.",
                  context="Two retry layers doubled the load.", alternatives=["Retry in callers"],
                  consequences=["Callers stay simple"], scope=["app/queue/"], date="2026-12-01")
    assert rel == "docs/adr/0008-retries-live-in-the-queue.md"
    d = parse_record((tmp_path / rel).read_text(encoding="utf-8"), rel)
    assert (d.id, d.title, d.status, d.date, d.scope) == (
        "0008", "Retries live in the queue", "accepted", "2026-12-01", ["app/queue/"])
    assert d.text == "The queue retries; callers never do."
    with pytest.raises(ValueError):
        dec.add(str(tmp_path), title="", decision="x")


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_reading_a_repository_finds_records_and_markers_and_what_is_committed(tmp_path):
    root = tmp_path / "repo"
    (root / "docs" / "decisions").mkdir(parents=True)
    (root / "app").mkdir()
    (root / "docs" / "decisions" / "0001-index-next-to-source.md").write_text(PLAIN, encoding="utf-8")
    (root / "app" / "net.py").write_text(CODE_PY, encoding="utf-8")
    (root / "notes.md").write_text("WHY: prose in a doc is not a marker\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    (root / "docs" / "decisions" / "0002-not-yet.md").write_text("# Not yet\n\nStatus: accepted\n", encoding="utf-8")
    found = {d.id: d for d in dec.read_decisions(str(root))}
    assert set(found) == {"0001", "0002", "app/net.py:5", "app/net.py:12"}
    assert found["0001"].committed and not found["0002"].committed
    assess(list(found.values()), str(root))
    assert found["0002"].state == "background" and found["app/net.py:5"].state == "in force"


# ----------------------------------------------------------------------
# the answer of `why`, its text, the command line and the hook
# ----------------------------------------------------------------------

def _records():
    law = Decision(id="0002", title="One pool per thread", status="accepted", path="docs/decisions/0002-pool.md",
                   scope=["src/pool/", "PoolKey"], pinned=True, date="2026-10-01", text="Each thread owns its pool.")
    new = Decision(id="0005", title="Retries in the client", status="accepted", path="docs/decisions/0005-retry.md",
                   scope=["src/net/client.py"], date="2026-11-01")
    old = Decision(id="0001", title="Retries in callers", status="superseded", superseded_by="0005",
                   path="docs/decisions/0001-retry.md", scope=["src/net/client.py"])
    gone = Decision(id="0003", title="Cache in the gateway", status="accepted", path="docs/decisions/0003-cache.md",
                    scope=["src/gateway.py"])
    mark = Decision(id="src/pool/pool.py:12", title="no locks here", status="accepted", path="src/pool/pool.py",
                    line=12, kind="inline", scope=["src/pool/pool.py"], text="no locks here; one thread owns it.")
    far = Decision(id="src/pool/pool.py:40", title="sizes are powers of two", status="accepted",
                   path="src/pool/pool.py", line=40, kind="inline", scope=["src/pool/pool.py"])
    return [law, new, old, gone, mark, far]


def _tree(tmp_path):
    for rel in ("src/pool/pool.py", "src/net/client.py", "src/other.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x\n", encoding="utf-8")
    return assess(_records(), str(tmp_path))


def test_why_with_no_target_gives_the_state_of_them_all(tmp_path):
    recs = _tree(tmp_path)
    out = dec.why(str(tmp_path), "", decisions=recs)
    assert out["mode"] == "overview" and out["counts"] == {"in force": 4, "retired": 1, "stale": 1}
    assert [d["id"] for d in out["in_force"]] == ["0002", "0005", "src/pool/pool.py:12", "src/pool/pool.py:40"],         "pinned first"
    assert [d["id"] for d in out["stale"]] == ["0003"]


def test_why_of_a_file_a_folder_a_symbol_and_words(tmp_path):
    import networkx as nx
    recs = _tree(tmp_path)
    out = dec.why(str(tmp_path), "src/net/client.py", decisions=recs)
    assert out["mode"] == "path" and [d["id"] for d in out["decisions"]] == ["0005"]
    assert [d["id"] for d in out["retired"]] == ["0001"], "what it replaced, kept apart"
    out = dec.why(str(tmp_path), "src/pool", decisions=recs)
    assert [d["id"] for d in out["decisions"]] == ["0002", "src/pool/pool.py:12", "src/pool/pool.py:40"]
    G = nx.DiGraph()
    G.add_node("k", kind="class", label="PoolKey", file=str(tmp_path / "src/other.py"), start_line=1, end_line=5)
    G.add_node("r", kind="function", label="rent", file=str(tmp_path / "src/pool/pool.py"),
               start_line=10, end_line=20)
    out = dec.why(str(tmp_path), "PoolKey", G=G, decisions=recs)
    assert out["mode"] == "symbol" and [d["id"] for d in out["decisions"]] == ["0002"]
    out = dec.why(str(tmp_path), "rent", G=G, decisions=recs)
    assert [d["id"] for d in out["decisions"]] == ["0002", "src/pool/pool.py:12"],         "its file's decisions and the comment inside it, not the one at line 40"
    out = dec.why(str(tmp_path), "where do retries happen", decisions=recs)
    assert out["mode"] == "words" and [d["id"] for d in out["decisions"]] == ["0005"]


def test_the_text_of_the_answer():
    from lynx._format import _format_why
    none = _format_why("lib", {"mode": "overview", "total": 0, "counts": {}, "folders": []})
    assert "none recorded" in none and "--add" in none
    recs = _records()
    recs[1].state, recs[1].commits_since = "needs review", 14
    for d in recs:
        d.state = d.state or "in force"
    text = _format_why("lib", {"mode": "path", "target": "src/net/client.py", "counts": {},
                               "decisions": [recs[1].as_dict()], "retired": [recs[2].as_dict()]})
    assert "0005  Retries in the client  (accepted, 2026-11-01, needs review: 14 commits to its code since)" in text
    assert "Retired" in text and "0001  Retries in callers" in text
    assert _format_why("lib", {"mode": "words", "target": "zzz", "counts": {}, "decisions": [], "retired": []}) \
        == "decisions matching 'zzz' in 'lib': none."


def _config(tmp_path, root):
    import json
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "storage"),
                               "sources": {"app": {"type": "codebase", "path": str(root)}}}), encoding="utf-8")
    return str(cfg)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_command_line_records_one_and_checks_them(tmp_path, capsys):
    import json
    from lynx import cli
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    cfg = _config(tmp_path, root)
    assert cli.main(["why", "--config", cfg, "--add", "Keep one entry point", "--decision", "Only main() starts it.",
                     "--scope", "src/app.py", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and out["added"] == "docs/decisions/0001-keep-one-entry-point.md"
    assert cli.main(["why", "--config", cfg, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"] == {"background": 1}, "not committed yet"
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    assert cli.main(["why", "--config", cfg, "--json", "--check"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"] == {"in force": 1}
    (root / "src" / "app.py").unlink()
    assert cli.main(["why", "--config", cfg, "--check"]) == 1, "a decision about a file that is gone fails the check"
    assert "stale" in capsys.readouterr().out
    assert cli.main(["why", "--config", cfg, "--add", "", "--decision", "x"]) != 0


def test_the_hook_names_the_decisions_of_a_file():
    from lynx.file_context import edit_lines, read_lines
    facts = {"decisions": ["0002 'One pool per thread' (accepted, pinned)"]}
    assert read_lines(facts) == ["Decisions that govern it: 0002 'One pool per thread' (accepted, pinned)."]
    assert edit_lines(facts, set(), [], 0)[0].startswith("Before changing it, the decisions that govern it: 0002")


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_backend_never_reads_a_long_history_for_the_hook(tmp_path):
    """The hook asks for a file's decisions on its first read: the first
    read of a whole history (23 s on 6,765 commits) is never done there."""
    from lynx.sources.codebase import CodebaseBackend
    root = tmp_path / "repo"
    (root / "docs" / "decisions").mkdir(parents=True)
    # Dated and in force: what asks the history how much its code changed since.
    (root / "docs" / "decisions" / "0001-index-next-to-source.md").write_text(
        PLAIN.replace("Status: Accepted", "Status: Accepted\nDate: 2026-11-01"), encoding="utf-8")
    (root / "src" / "lynx" / "sources").mkdir(parents=True)
    (root / "src" / "lynx" / "history.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    b = CodebaseBackend.__new__(CodebaseBackend)
    b.name, b.storage_dir = "demo", tmp_path / "store"
    b.source_config = {"path": str(root), "git_integration": {"enabled": True}}
    b._before_read = lambda: None
    b.graph = None
    assert [d.id for d in b.decisions()] == ["0001"]
    assert not b._git_history().is_ready(), "no history was read to assess them"
    assert [d["id"] for d in b.why("src/lynx/history.py")["decisions"]] == ["0001"]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_decisions_read_while_the_history_loads_are_read_again_once_it_is_ready(tmp_path):
    """Read before the history, a decision counts no commits since its
    date: that list may not stand once the history can count them."""
    from lynx.sources.codebase import CodebaseBackend
    root = tmp_path / "repo"
    (root / "docs" / "decisions").mkdir(parents=True)
    (root / "docs" / "decisions" / "0001-index-next-to-source.md").write_text(
        PLAIN.replace("Status: Accepted", "Status: Accepted\nDate: 2026-11-01"), encoding="utf-8")
    (root / "src" / "lynx" / "sources").mkdir(parents=True)
    (root / "src" / "lynx" / "history.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    b = CodebaseBackend.__new__(CodebaseBackend)
    b.name, b.storage_dir = "demo", tmp_path / "store"
    b.source_config = {"path": str(root), "git_integration": {"enabled": True}}
    b._before_read = lambda: None
    b.graph = None
    assert b.decisions()[0].commits_since == 0 and not b._git_history().is_ready()
    b._git_history().update()
    assert b.decisions()[0].commits_since == 1, "the list read without the history was served"


def test_a_failed_or_older_read_for_the_hook_never_stands_for_the_decisions(tmp_path, monkeypatch):
    """A read that failed in the hook's thread is not "no decisions" to
    `why`, and a read that began first and ended last does not replace the
    newer one."""
    import threading
    from lynx.sources.codebase import CodebaseBackend
    root = tmp_path / "repo"
    (root / "docs" / "decisions").mkdir(parents=True)
    (root / "docs" / "decisions" / "0001-index-next-to-source.md").write_text(PLAIN, encoding="utf-8")
    real_read = dec.read_decisions

    def backend():
        b = CodebaseBackend.__new__(CodebaseBackend)
        b.name, b.storage_dir = "demo", tmp_path / "store"
        b.source_config = {"path": str(root)}
        return b

    def join(b):
        for job in b._background_reads.values():
            job.join(30)

    def fails(root):
        raise OSError("the folder is busy")

    b = backend()
    monkeypatch.setattr(dec, "read_decisions", fails)
    assert b.decisions(wait=False) == []
    join(b)
    monkeypatch.setattr(dec, "read_decisions", real_read)
    assert [d.id for d in b.decisions()] == ["0001"], "the failed read was served as no decisions"

    gate, calls = threading.Event(), []

    def first_slow(root):
        calls.append(root)
        if len(calls) == 1:
            gate.wait(30)
            return []  # what the folder held when this read began
        return real_read(root)

    b = backend()
    monkeypatch.setattr(dec, "read_decisions", first_slow)
    assert b.decisions(wait=False) == []
    assert [d.id for d in b.decisions()] == ["0001"]
    gate.set()
    join(b)
    assert [d.id for d in b.decisions(wait=False)] == ["0001"], "the older read replaced the newer"


def test_the_hook_never_waits_for_the_decisions_or_the_vendor_docs(tmp_path, monkeypatch):
    """A `git grep` of a large repository, or a glob of a dump of thousands
    of pages, is done in a thread: the hook gets what was read last."""
    import threading
    import time
    from lynx import vendor_docs
    from lynx.sources.codebase import CodebaseBackend
    gate = threading.Event()
    real_read, real_index = dec.read_decisions, vendor_docs.index_for
    monkeypatch.setattr(dec, "read_decisions", lambda root: (gate.wait(30), real_read(root))[1])
    monkeypatch.setattr(vendor_docs, "index_for", lambda dirs: (gate.wait(30), real_index(dirs))[1])
    root = tmp_path / "repo"
    (root / "docs" / "decisions").mkdir(parents=True)
    (root / "docs" / "decisions" / "0001-index-next-to-source.md").write_text(PLAIN, encoding="utf-8")
    b = CodebaseBackend.__new__(CodebaseBackend)
    b.name, b.storage_dir = "demo", tmp_path / "store"
    b.source_config = {"path": str(root)}
    t = time.perf_counter()
    assert b.decisions(wait=False) == [] and b.vendor_index(wait=False) is None
    assert time.perf_counter() - t < 5, "the hook waited for a read"
    gate.set()
    for job in b._background_reads.values():
        job.join(30)
    assert [d.id for d in b.decisions(wait=False)] == ["0001"]
    assert b.vendor_index(wait=False) is not None


def test_decisions_in_subfolders_come_in_name_order_on_every_file_system(tmp_path, monkeypatch):
    """Windows lists a folder by name, Linux in no order: the decisions of
    nested folders come in the same order either way."""
    for rel, n in (("b/0001-index-next-to-source.md", "0001"), ("a/0002-index-next-to-source.md", "0002")):
        path = tmp_path / "docs" / "decisions" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(PLAIN, encoding="utf-8")

    def backwards(top):
        names = os.listdir(top)
        dirs = sorted((n for n in names if os.path.isdir(os.path.join(top, n))), reverse=True)
        files = sorted((n for n in names if not os.path.isdir(os.path.join(top, n))), reverse=True)
        yield top, dirs, files
        for d in dirs:  # the caller's sorting of `dirs` holds, as in os.walk
            yield from backwards(os.path.join(top, d))

    monkeypatch.setattr(dec.os, "walk", backwards)
    assert [d.id for d in dec.read_decisions(str(tmp_path))] == ["0002", "0001"]
