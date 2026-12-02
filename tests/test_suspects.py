"""Suspects (lynx/suspects.py): what a symptom names, how each signal ranks
the recent commits and how the ranks fuse, the commits read from git, the
SZZ check, the command and the history tool."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lynx import suspects as sp

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def test_a_symptom_names_the_frames_of_its_trace_and_its_identifiers():
    py = ('Traceback (most recent call last):\n  File "/ci/work/app/pool.py", line 42, in acquire_slot\n'
          "    raise PoolTimeout()\napp.pool.PoolTimeout: no free slot after 5s\n")
    s = sp.parse_symptom(py)
    assert {(f["file"], f["line"], f["func"]) for f in s["frames"]} >= {("/ci/work/app/pool.py", 42, "acquire_slot")}
    assert {"acquire_slot", "PoolTimeout"} <= s["names"] and {"pool", "timeout", "slot"} <= set(s["words"])
    cs = "   at Game.Net.Session.Connect(String host) in C:\\src\\Net\\Session.cs:line 88\n"
    f = sp.parse_symptom(cs)["frames"]
    assert any(x["func"] == "Connect" and x["line"] == 88 and x["file"].endswith("Net/Session.cs") for x in f)
    js = "    at render (src/view/list.ts:17:9)\n"
    assert any(x["file"] == "src/view/list.ts" and x["line"] == 17 for x in sp.parse_symptom(js)["frames"])


def _commit(h, ts, subject, files, contexts=(), text=()):
    c = {"hash": h * 40, "ts": ts, "author": "a", "subject": subject, "files": files,
         "contexts": list(contexts), "text": list(text), "lines": len(text)}
    sp._finish(c)  # as load_commits leaves it
    return c


def test_the_ranks_of_every_signal_fuse_and_say_why():
    commits = [
        _commit("a", 300, "docs: pool timeouts explained", {"docs/pool.md": [(1, 9)]}, text=["pool timeout slot"]),
        _commit("b", 200, "rework the slot pool", {"app/pool.py": [(40, 44)]}, contexts=["def acquire_slot(self):"],
                text=["        return self.free.pop()"]),
        _commit("c", 100, "unrelated", {"app/ui.py": [(1, 3)]}, text=["button = 1"]),
    ]
    out = sp.rank(commits, 'File "app/pool.py", line 42, in acquire_slot\nPoolTimeout', limit=3)
    assert [s["commit"][:1] for s in out["suspects"]][0] == "b", "the trace, the name and the words agree"
    why = " ".join(out["suspects"][0]["why"])
    assert "in the trace" in why and "acquire_slot" in why
    docs = next(s for s in out["suspects"] if s["commit"].startswith("a"))
    assert not any("shares the words" in w for w in docs["why"]), "a docs-only commit broke no code"
    frames = [{"file": "/ci/x/app/pool.py", "line": 42, "func": ""}]
    near = sp._trace_score(_commit("n", 1, "", {"app/pool.py": [(40, 44)]}), frames)
    far = sp._trace_score(_commit("f", 1, "", {"app/pool.py": [(400, 410)]}), frames)
    assert near > far > 0, "the same file in the trace, nearer the line the higher"


def _git(root: Path, *args, when=None):
    env = {**os.environ}
    if when:
        env.update({"GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when})
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env=env)


def _history(tmp_path):
    root = tmp_path / "repo"
    (root / "app").mkdir(parents=True)
    (root / "app" / "cart.py").write_text("def total(items):\n    s = 0\n    for i in items:\n        s += i\n"
                                          "    return s\n", encoding="utf-8")
    (root / "app" / "ui.py").write_text("def draw():\n    return 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start", when="2026-11-01T10:00:00")
    (root / "app" / "cart.py").write_text("def total(items):\n    s = 0\n    for i in items[1:]:\n        s += i\n"
                                          "    return s\n", encoding="utf-8")
    _git(root, "commit", "-qam", "speed up the cart total", when="2026-11-03T10:00:00")
    for k in range(3):
        (root / "app" / "ui.py").write_text(f"def draw():\n    return {k + 2}\n", encoding="utf-8")
        _git(root, "commit", "-qam", f"tweak the drawing {k}", when=f"2026-11-0{4 + k}T10:00:00")
    (root / "app" / "cart.py").write_text("def total(items):\n    s = 0\n    for i in items:\n        s += i\n"
                                          "    return s\n", encoding="utf-8")
    _git(root, "commit", "-qam", "fix: the cart total skips the first item", when="2026-11-08T10:00:00")
    return root


@needs_git
def test_commits_come_from_git_and_the_check_finds_the_commit_a_fix_undid(tmp_path):
    root = _history(tmp_path)
    commits = sp.load_commits(str(root))
    assert [c["subject"] for c in commits][:2] == ["fix: the cart total skips the first item", "tweak the drawing 2"]
    speed = next(c for c in commits if c["subject"] == "speed up the cart total")
    assert list(speed["files"]) == ["app/cart.py"] and speed["files"]["app/cart.py"] == [(3, 3)]
    assert any("total" in ctx for ctx in speed["contexts"]), "git's hunk header names the function"
    got = sp.check(str(root), sample=5, window_days=30)
    assert got["ok"] and got["cases"] == 1
    case = got["examples"][0]
    assert case["culprit"] == speed["hash"][:10], "blame on the line the fix removed"
    assert case["rank"] == 1 and case["recency_rank"] == 4, "the words and the name beat recency"
    assert "better than recency" in sp.render_check(got)


@needs_git
def test_the_command_and_the_history_tool_answer_with_the_suspects(tmp_path, capsys):
    from lynx import cli
    root = _history(tmp_path)
    assert cli.main(["suspects", "cart total is wrong", "--path", str(root), "--days", "10000", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["suspects"][0]["subject"] in ("fix: the cart total skips the first item", "speed up the cart total")
    assert cli.main(["suspects", "--path", str(root)]) == 2, "no symptom given"

    from mcp.server.fastmcp import FastMCP
    from lynx.server import _register_combined_tools

    class _Backend:
        type_name = "codebase"
        source_config = {"path": str(root), "git_integration": {"enabled": True}}

    class _Manager:
        backends = {"app": _Backend()}
        asked = []

        def suspects(self, source, symptom, days=30, limit=10):
            self.asked.append((symptom, days))
            return sp.suspects(str(root), symptom, days=10000)

    m = _Manager()
    mcp = FastMCP("t")
    _register_combined_tools(mcp, m)
    content = asyncio.run(mcp.call_tool("history", {"symptom": "cart total skips an item"}))
    blocks = content[0] if isinstance(content, tuple) else content
    assert blocks[0].text.startswith("Suspects among") and m.asked == [("cart total skips an item", 30)], \
        "a symptom asks for suspects, over 30 days unless told"


@needs_git
def test_the_commits_keep_quoted_paths_and_ignore_the_diff_prefix_settings(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "diff.noprefix", "true")
    (root / "café.py").write_text("def total():\n    return 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    (root / "café.py").write_text("def total():\n    return 2\n", encoding="utf-8")
    _git(root, "commit", "-qam", "change the total")
    (root / "café.py").write_text("def total():\n    return 1\n", encoding="utf-8")
    _git(root, "commit", "-qam", "fix: the total is one")
    commits = sp.load_commits(str(root))
    assert [list(c["files"]) for c in commits] == [["café.py"]] * 3
    assert sp._blamed(str(root), commits[0]) == commits[1]["hash"]


def test_the_frames_of_node_dotnet_and_java_traces_each_read_once():
    js = "    at async App.handle (file:///app/src/index.js:42:10)\n"
    assert [(f["func"], f["file"], f["line"]) for f in sp.parse_symptom(js)["frames"]] == \
        [("handle", "/app/src/index.js", 42)]
    cs = "   at MyApp.Svc.Run(Int32 x) in C:\My Project\Svc.cs:line 88\n"
    assert [(f["func"], f["file"], f["line"]) for f in sp.parse_symptom(cs)["frames"]] == \
        [("Run", "C:/My Project/Svc.cs", 88)]
    java = "\tat com.acme.Foo.bar(Foo.java:12)\n"
    assert [(f["func"], f["file"], f["line"]) for f in sp.parse_symptom(java)["frames"]] == [("bar", "Foo.java", 12)]


def test_words_are_cut_from_identifiers_and_kept_whole_in_any_alphabet():
    from lynx.suspects import words
    assert words("La visibilità del pannelloHUD è più lenta") == ["visibilità", "del", "pannello", "hud", "più",
                                                                 "lenta"]
    assert words("parseHTTPResponse_v2 MAX_SIZE x2max") == ["parse", "http", "response", "max", "size", "max"], \
        "case turns, a run of capitals, underscores and digits cut a name"


def test_a_commit_keeps_its_words_and_names_not_its_text():
    c = _commit("t", 1, "rework the pool", {"app/pool.py": [(1, 2)]},
                text=["def acquire_slot(self):", "    return self.free.pop()"] + ["cache.refill()"] * 50)
    assert "text" not in c and "acquire_slot" in c["idents"]
    assert (c["words"]["pool"], c["words"]["acquire"], c["words"]["refill"]) == (2, 1, 3), "up to 3 of a word"
