"""An answer says when the index is behind the files, and only then."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from lynx.server import LynxServer, _freshness_note
from lynx.sources.codebase import CodebaseBackend


def _server(state):
    manager = SimpleNamespace(backends={"code": SimpleNamespace(freshness=lambda: state["v"])})
    mcp = LynxServer("lynx")

    @mcp.tool(name="search")
    def _search(query: str) -> str:
        return f"hits for {query}"

    @mcp.tool(name="prompt_hook")
    def _hook(prompt: str) -> str:
        return '{"hookSpecificOutput": {}}'

    mcp.freshness_of = lambda: _freshness_note(manager)
    return mcp


def _texts(result):
    content, structured = result if isinstance(result, tuple) else (result, None)
    return [c.text for c in content], structured


def test_an_answer_says_the_index_is_catching_up_only_when_it_is():
    state = {"v": {"pending": 3, "building": True}}
    mcp = _server(state)
    texts, structured = _texts(asyncio.run(mcp.call_tool("search", {"query": "x"})))
    assert texts[0] == "hits for x"
    assert texts[-1].startswith("Note: the index is catching up ('code': 3 changed files waiting to be indexed "
                                "and a build running)")
    assert structured["result"].endswith(texts[-1])
    state["v"] = None
    assert _texts(asyncio.run(mcp.call_tool("search", {"query": "x"})))[0] == ["hits for x"]


def test_a_hook_answer_is_left_as_it_is():
    mcp = _server({"v": {"pending": 1, "building": False}})
    assert _texts(asyncio.run(mcp.call_tool("prompt_hook", {"prompt": "p"})))[0] == ['{"hookSpecificOutput": {}}']


def test_only_the_process_that_keeps_the_index_reports_it():
    owner = SimpleNamespace(is_owner=True, _handler=SimpleNamespace(_pending={"a.py": 1}, _deferred={"b.py": 1}),
                            rag=SimpleNamespace(building=False))
    assert CodebaseBackend.freshness(owner) == {"pending": 2, "building": False}
    owner._handler = SimpleNamespace(_pending={}, _deferred={})
    assert CodebaseBackend.freshness(owner) is None
    follower = SimpleNamespace(is_owner=False, _handler=None, rag=SimpleNamespace(building=True))
    assert CodebaseBackend.freshness(follower) is None
