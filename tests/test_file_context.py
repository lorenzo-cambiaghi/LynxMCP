"""The edit-time context hook (lynx/file_context.py): what a session hears
about a file it reads or edits, once, and what other sessions did to it."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import networkx as nx
import pytest

from lynx import file_context as fc
from lynx.file_context import SessionLog, decide, edit_lines, graph_facts, read_lines, symbols_at

NOW = 1_800_000_000.0
DAY = 86400


def _log(tmp_path) -> SessionLog:
    return SessionLog(tmp_path / "sessions.sqlite")


def _context(answer: str) -> str:
    if answer == "{}":
        return ""
    out = json.loads(answer)["hookSpecificOutput"]
    assert out["hookEventName"] == "PostToolUse"
    return out["additionalContext"]


FACTS = {
    "graph": True, "dependents": 4, "dependent_files": ["a.py", "b.py", "c.py"], "tests": [],
    "functions": 3, "branches": 9, "reached": False, "days": 180,
    "commits": 12, "recent_commits": 7, "authors": 1, "bus_factor": 1,
    "fix_commits": 2, "fixes": [{"commit": "abc", "date": NOW - 3 * DAY, "subject": "fix: stop crashing"},
                                {"commit": "def", "date": NOW - 40 * DAY, "subject": "fix: the other one"}],
    "fix_spots": [("stop", 2), ("start", 1)],
    "partners": [{"path": "core/tool_docs.py", "together": 6, "share": 0.5},
                 {"path": "README.md", "together": 2, "share": 0.9},
                 {"path": "notes.md", "together": 5, "share": 0.1}],
    "rank": (3, 120),
}


# ----------------------------------------------------------------------
# what is said
# ----------------------------------------------------------------------

def test_a_first_read_says_who_uses_the_file_what_changes_with_it_and_where_fixes_went():
    text = "\n".join(read_lines(FACTS))
    assert "Imported or called from 4 other files (as the graph resolves them): a.py, b.py, c.py and 1 more." in text
    # A partner needs 3 commits together and 30% of the file's own.
    assert "core/tool_docs.py (6 commits, 50%)" in text
    assert "README.md" not in text and "notes.md" not in text
    assert "2 fix commits" in text and "'fix: stop crashing'" in text and "stop (2), start (1)" in text
    assert "Hotspot 3 of 120 files" in text
    assert "No test reaches its functions" in text
    # One author of one: nothing to say about owners.
    assert "authors" not in text


def test_quiet_facts_say_little():
    facts = {**FACTS, "rank": (40, 120), "reached": True, "fix_commits": 0, "partners": [],
             "tests": ["tests/test_core.py"], "authors": 3, "bus_factor": 1}
    text = "\n".join(read_lines(facts))
    assert "Hotspot" not in text and "fix" not in text and "No test" not in text
    assert "Tests that call into it: tests/test_core.py." in text
    assert "One of its 3 authors wrote most of it." in text
    assert read_lines({"days": 180}) == []
    # A file with no commit yet: history gives no numbers, nothing breaks.
    assert read_lines({"days": 180, "authors": None, "fix_commits": None, "bus_factor": None,
                       "rank": None, "partners": None}) == []
    # Reach not known yet (the ranking thread has not run), or no function
    # to reach: nothing said about tests.
    one = ["Imported or called from 1 other file (as the graph resolves them): a.py."]
    assert read_lines({"graph": True, "dependents": 1, "dependent_files": ["a.py"], "functions": 2,
                       "reached": None}) == one
    assert read_lines({"graph": True, "dependents": 1, "dependent_files": ["a.py"], "functions": 0,
                       "reached": False}) == one


def test_an_edit_names_the_partners_not_edited_yet_and_the_fixes_in_what_it_touched():
    lines = edit_lines(FACTS, edited={"core/tool_docs.py"}, symbols=["stop"], now=NOW)
    assert not any("core/tool_docs.py" in line for line in lines), "already edited in this session"
    assert lines == ["Fix commits went to what you just edited before: stop (2)."]
    lines = edit_lines(FACTS, edited=set(), symbols=["elsewhere"], now=NOW)
    assert "core/tool_docs.py (6 commits, 50%)" in lines[0]
    assert lines[1].startswith("2 fix commits touched this file in the last 90 days")


# ----------------------------------------------------------------------
# once per file and session, and the other sessions
# ----------------------------------------------------------------------

def test_the_context_comes_once_per_file_and_session(tmp_path):
    log, calls = _log(tmp_path), []

    def facts():
        calls.append(1)
        return FACTS

    first = _context(decide("Read", "core/engine.py", "s1", log, facts, now=NOW))
    assert first.startswith("Lynx on core/engine.py:\n- Imported or called from 4 other files")
    assert decide("Read", "core/engine.py", "s1", log, facts, now=NOW + 5) == "{}"
    assert len(calls) == 1, "a file seen before costs a lookup, not the facts"
    assert _context(decide("Read", "core/engine.py", "s2", log, facts, now=NOW + 6)), "another session hears it too"
    assert decide("Grep", "core/engine.py", "s3", log, facts, now=NOW) == "{}"


def test_a_session_hears_what_another_one_edited(tmp_path):
    log = _log(tmp_path)
    quiet = lambda: {}  # noqa: E731
    assert decide("Edit", "core/engine.py", "aaaaaaaa-1111", log, quiet,
                  symbols=lambda: ["stop", "start"], now=NOW) == "{}"
    heard = _context(decide("Read", "core/engine.py", "bbbbbbbb-2222", log, quiet, now=NOW + 240))
    assert heard == "Lynx on core/engine.py:\n- Another session (aaaaaaaa) edited this file 4 minutes ago: stop, start."
    # Told once; a new edit is news again.
    assert decide("Edit", "core/engine.py", "bbbbbbbb-2222", log, quiet, now=NOW + 300) == "{}"
    decide("Edit", "core/engine.py", "aaaaaaaa-1111", log, quiet, symbols=lambda: ["halt"], now=NOW + 400)
    again = _context(decide("Read", "core/engine.py", "bbbbbbbb-2222", log, quiet, now=NOW + 460))
    assert "edited this file a minute ago: halt" in again
    # An hour-old edit is old.
    assert decide("Read", "core/engine.py", "cccccccc-3333", log, quiet, now=NOW + 400 + fc.OTHERS_WINDOW + 1) == "{}"


def test_a_session_s_own_edits_are_not_news_to_it(tmp_path):
    log = _log(tmp_path)
    quiet = lambda: {}  # noqa: E731
    decide("Edit", "app.py", "dddddddd-4444", log, quiet, symbols=lambda: ["main"], now=NOW)
    assert decide("Read", "app.py", "dddddddd-4444", log, quiet, now=NOW + 60) == "{}"
    assert decide("Edit", "app.py", "dddddddd-4444", log, quiet, now=NOW + 120) == "{}"


def test_two_processes_share_one_log(tmp_path):
    a, b = _log(tmp_path), _log(tmp_path)
    a.record("s1", "x.py", "edit", "run", now=NOW)
    assert b.edits_by_others("s2", "x.py", since=NOW - 10) == [("s1", NOW, ["run"])]
    assert b.edited_files("s1") == {"x.py"}


# ----------------------------------------------------------------------
# the facts
# ----------------------------------------------------------------------

def _g(root: Path) -> nx.DiGraph:
    G = nx.DiGraph()
    f = lambda rel: str(root / rel)  # noqa: E731
    for nid, rel, kind, extra in [
            ("f:core", "core/engine.py", "file", {}), ("run", "core/engine.py", "function", {"branches": 3}),
            ("stop", "core/engine.py", "function", {"branches": 2}),
            ("f:app", "app.py", "file", {}), ("main", "app.py", "function", {}),
            ("f:cli", "cli.py", "file", {}), ("cli", "cli.py", "function", {}),
            ("f:t", "tests/test_engine.py", "file", {}), ("t", "tests/test_engine.py", "function", {})]:
        G.add_node(nid, file=f(rel), kind=kind, label=nid, **extra)
    G.add_edge("main", "run", relation="calls")
    G.add_edge("main", "stop", relation="calls")
    G.add_edge("f:cli", "f:core", relation="imports")
    G.add_edge("t", "run", relation="calls")
    G.add_edge("run", "stop", relation="calls")  # inside the file: no user
    return G


def test_graph_facts_count_other_files_tests_and_reach(tmp_path):
    G = _g(tmp_path)
    out = graph_facts(G, str(tmp_path / "core" / "engine.py"), str(tmp_path), fc.file_index(G), reached={"run"})
    assert out["dependent_files"] == ["app.py", "cli.py"], "app.py calls twice, cli.py imports it"
    assert out["dependents"] == 2 and out["tests"] == ["tests/test_engine.py"]
    assert out["functions"] == 2 and out["branches"] == 5 and out["reached"] is True
    assert graph_facts(G, str(tmp_path / "core" / "engine.py"), str(tmp_path), fc.file_index(G))["reached"] is None


def test_the_ranking_follows_the_hotspot_score():
    metrics = {"a.py": {"branches": 0}, "b.py": {"branches": 15}, "c.py": {"branches": 50}}
    stats = {"a.py": {"recent_commits": 9}, "b.py": {"recent_commits": 4}, "c.py": {"recent_commits": 0}}
    # a: 9 x 1 = 9, b: 4 x 4 = 16, c: no recent commit, unranked
    assert fc.ranking(metrics, stats) == {"b.py": (1, 2), "a.py": (2, 2)}


PY = "def alpha(x):\n    if x:\n        return 1\n    return 0\n\n\ndef beta():\n    return 2\n"


def test_an_edit_maps_to_the_function_that_now_holds_its_text():
    nodes = [{"id": "a", "kind": "function", "label": "alpha", "start_line": 1, "end_line": 4},
             {"id": "b", "kind": "function", "label": "beta", "start_line": 7, "end_line": 8}]
    assert symbols_at(PY, "    return 2\n", nodes) == ["beta"]
    assert symbols_at(PY, "nowhere", nodes) == []
    assert symbols_at(PY, "", nodes) == []


# ----------------------------------------------------------------------
# fix commits, read as each commit left the file
# ----------------------------------------------------------------------

def _git(root: Path, *args, env=None):
    subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True,
                   env={**os.environ, **(env or {})})


def _commit(root: Path, text: str, msg: str, days_ago: int):
    (root / "mod.py").write_text(text, encoding="utf-8")
    when = f"{int(NOW) - days_ago * DAY} +0000"
    env = {"GIT_AUTHOR_NAME": "Ann", "GIT_AUTHOR_EMAIL": "ann@example.com", "GIT_COMMITTER_NAME": "Ann",
           "GIT_COMMITTER_EMAIL": "ann@example.com", "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", msg, env=env)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_fix_commits_are_mapped_to_the_functions_they_touched_then(tmp_path):
    from lynx.graph.extractor import extract_file
    from lynx.history import GitHistory
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, PY, "start", 30)
    _commit(root, PY.replace("return 1", "return 11"), "fix: alpha", 20)
    _commit(root, PY.replace("return 1", "return 12").replace("return 2", "return 22"), "fix: both", 10)
    # A function added above them later moves every line: the fixes still
    # map to the functions as each commit had them.
    _commit(root, "def gamma():\n    return 3\n\n\n" + PY.replace("return 1", "return 12").replace("return 2", "return 22"),
            "add gamma", 5)
    h = GitHistory(root, tmp_path / "h.sqlite")
    hunks = h.fix_hunks("mod.py")
    assert [x["subject"] for x in hunks] == ["fix: both", "fix: alpha"]
    path = str(root / "mod.py")
    spots = fc.fix_spots(hunks, lambda content: (extract_file(path, content) or {}).get("nodes", []))
    assert spots == [("alpha", 2), ("beta", 1)]


def test_hunk_ranges_read_the_new_side():
    from lynx.history import hunk_ranges
    diff = "@@ -3,2 +3,3 @@ def a\n+x\n@@ -10 +11 @@\n-y\n+z\n@@ -20,4 +21,0 @@\n-gone\n"
    assert hunk_ranges(diff) == [(3, 5), (11, 11), (21, 21)]


# ----------------------------------------------------------------------
# the tool the hook calls
# ----------------------------------------------------------------------

class _Rag:
    def __init__(self, root):
        self.codebase_path = root
        self.ignored_path_fragments = ["/node_modules/"]

    def is_supported(self, path):
        return Path(path).suffix == ".py"


class _Backend:
    type_name = "codebase"

    def __init__(self, root, log):
        self.rag = _Rag(root)
        self.source_config = {"path": str(root)}
        self._log = log
        self.asked = []

    def session_log(self):
        return self._log

    def file_context(self, rel, for_edit=False):
        self.asked.append(rel)
        return FACTS

    def edited_symbols(self, rel, new_string):
        return ["stop"] if "stop" in new_string else []


class _Manager:
    def __init__(self, root, log):
        self.backends = {"demo": _Backend(root, log)}


def _call(manager, **args):
    from mcp.server.fastmcp import FastMCP
    from lynx.server import _register_search_tools
    mcp = FastMCP("t")
    _register_search_tools(mcp, manager)
    content = asyncio.run(mcp.call_tool("file_context", args))
    blocks = content[0] if isinstance(content, tuple) else content
    return blocks[0].text


def test_the_tool_answers_for_indexed_files_only_and_never_fails(tmp_path):
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "engine.py").write_text("def stop():\n    pass\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "lib.py").write_text("x = 1\n", encoding="utf-8")
    m = _Manager(tmp_path, _log(tmp_path / "store"))

    text = _context(_call(m, file_path=str(tmp_path / "core" / "engine.py"), tool="Read", session="s1"))
    assert text.startswith("Lynx on core/engine.py:")
    # Optional hook parameters may arrive as JSON null (e.g. new_string on Read).
    assert _call(m, file_path=str(tmp_path / "core" / "engine.py"), tool="Read", session="s1", new_string=None) == "{}"
    assert _call(m, file_path=None, tool="Read", session=None, new_string=None) == "{}"
    assert _call(m, file_path=str(tmp_path / "notes.txt"), tool="Read", session="s1") == "{}"
    assert _call(m, file_path=str(tmp_path / "node_modules" / "lib.py"), tool="Read", session="s1") == "{}"
    assert _call(m, file_path=str(tmp_path / "elsewhere.py"), tool="Read", session="s1") == "{}"
    edit = _context(_call(m, file_path=str(tmp_path / "core" / "engine.py"), tool="Edit", session="s1",
                          new_string="def stop():"))
    assert "Fix commits went to what you just edited before: stop (2)." in edit

    class _Broken(_Manager):
        @property
        def backends(self):
            raise RuntimeError("Lynx is still opening its indexes")

        @backends.setter
        def backends(self, value):
            pass
    assert _call(_Broken(tmp_path, None), file_path=str(tmp_path / "core" / "engine.py"),
                 tool="Read", session="s1") == "{}"


def test_each_thread_parses_with_a_parser_of_its_own():
    import threading
    from lynx.chunking import _get_parser
    mine = _get_parser("python")
    assert _get_parser("python") is mine
    other = []
    t = threading.Thread(target=lambda: other.append(_get_parser("python")))
    t.start()
    t.join()
    assert other[0] is not mine, "a parser holds the parse it is in: never shared by two threads"


ENGINE = "def run(x):\n    if x:\n        return stop()\n    return 0\n\n\ndef stop():\n    return 1\n"
APP = "from core.engine import run\n\n\ndef main():\n    return run(1)\n"
TEST = "from core.engine import run\n\n\ndef test_run():\n    assert run(0) == 0\n"


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_backend_gathers_the_facts_from_the_graph_and_git(tmp_path):
    from lynx.graph import GraphLayer
    from lynx.sources.codebase import CodebaseBackend
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")

    def commit(files, msg, days_ago):
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
        when = f"{int(NOW) - days_ago * DAY} +0000"
        env = {"GIT_AUTHOR_NAME": "Ann", "GIT_AUTHOR_EMAIL": "ann@example.com", "GIT_COMMITTER_NAME": "Ann",
               "GIT_COMMITTER_EMAIL": "ann@example.com", "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "-m", msg, env=env)

    commit({"core/engine.py": ENGINE, "app.py": APP, "tests/test_engine.py": TEST}, "start", 30)
    for i in range(3):
        commit({"core/engine.py": ENGINE + f"\n# {i}\n", "app.py": APP + f"\n# {i}\n"}, f"step {i}", 20 - i)
    commit({"core/engine.py": ENGINE.replace("return 1", "return 2") + "\n# 2\n"}, "fix: stop returned 1", 5)

    b = CodebaseBackend.__new__(CodebaseBackend)
    b.name, b.storage_dir = "demo", tmp_path / "store"
    b.source_config = {"path": str(root), "git_integration": {"enabled": True}}
    b._before_read = lambda: None
    b.graph = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=root, supported_extensions=[".py"])
    b.graph.rebuild(force=True)

    # The history is read once in a thread: until then, nothing from git.
    first = b.file_context("core/engine.py")
    assert "commits" not in first and first["dependent_files"] == ["app.py"]
    b._context_cache()["history_job"].join(30)
    b._SPOTS_WAIT = 0.0
    facts = b.file_context("core/engine.py")
    assert "fix_spots" not in facts, "the functions of the fixes come from a thread the hook does not wait for"
    for job in b._context_cache()["spot_jobs"].values():
        job.join(30)
    facts = b.file_context("core/engine.py")
    assert facts["dependent_files"] == ["app.py"] and facts["tests"] == ["tests/test_engine.py"]
    assert facts["functions"] == 2 and facts["commits"] == 5 and facts["fix_commits"] == 1
    assert facts["fix_spots"] == [("stop", 1)]
    assert [(p["path"], p["together"]) for p in facts["partners"]] == [("app.py", 4)]
    b._context_cache()["job"].join(30)
    facts = b.file_context("core/engine.py")
    assert facts["reached"] is True and facts["rank"][1] >= 1
    assert b.edited_symbols("core/engine.py", "    return 2\n") == ["stop"]
    assert b.session_log().path == tmp_path / "store" / "sessions.sqlite"
