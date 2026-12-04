"""Tool profiles: what a session gets, and what it costs in context.

Two things are asserted rather than claimed. First, that the profile table
in `tool_profiles.py` agrees with what `run_server`'s registrars actually
register for each capability mix, so the handshake `instructions` (built
from the table, before FastMCP exists) never name a tool the client will not
see. Second, the size of the tool list itself: every character of
`tools/list` rides in the model's context on every turn, and the budget
below is what stops the descriptions from growing back.
"""
from __future__ import annotations

import asyncio
import json

import pytest
from mcp.server.fastmcp import FastMCP

from lynx import tool_profiles as tp
from lynx.server import (
    LynxServer,
    _build_guide,
    _build_instructions,
    _register_combined_tools,
    _register_global_tools,
    _register_graph_tools,
    _register_search_tools,
    apply_tool_profile,
    hidden_tool_message,
    package_version,
    resolve_profile,
)


# ---------------------------------------------------------------------------
# fakes: only what the registrars read while building the tool list
# ---------------------------------------------------------------------------

class _Backend:
    def __init__(self, type_name="codebase", graph=True, git=True):
        self.type_name = type_name
        self.graph = object() if graph else None
        self.source_config = {"path": "/tmp/demo", "git_integration": {"enabled": git}}


class _Manager:
    def __init__(self, backends):
        self.backends = backends

    class _Config:
        storage_path = "/tmp/storage"
        reports_path = None

    config = _Config()

    def list_sources(self):
        return [{"name": n, "type": b.type_name, "chunk_count": 1}
                for n, b in self.backends.items()]


def _register_all(manager, server=FastMCP):
    """The same four registrar calls `run_server` makes."""
    mcp = server("profiles")
    _register_search_tools(mcp, manager)
    _register_global_tools(mcp, manager)
    if any(b.graph is not None for b in manager.backends.values()):
        _register_graph_tools(mcp, manager)
    if any(b.type_name == "codebase" for b in manager.backends.values()):
        has_graph = any(b.graph is not None for b in manager.backends.values())
        _register_combined_tools(mcp, manager, has_graph=has_graph)
    return mcp


def _listed(mcp) -> list:
    """What a client gets for tools/list: the protocol's handler, not
    FastMCP's method, which LynxServer leaves with the hooks' tools in."""
    from mcp import types
    return asyncio.run(mcp._mcp_server.request_handlers[types.ListToolsRequest](None)).root.tools


def _wire(mcp) -> str:
    """The tools/list payload as the SDK puts it on the wire (no null keys)."""
    return json.dumps([t.model_dump(mode="json", exclude_none=True) for t in _listed(mcp)])


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------

def test_profiles_nest_and_full_is_everything():
    core, standard, full = (set(tp.PROFILES[p]) for p in ("core", "standard", "full"))
    assert core < standard < full
    assert full == set(tp.ALL_TOOLS)
    assert (len(core), len(standard), len(full)) == (8, 17, 27)
    # The answer to "is this a duplicate?" belongs where agents can reach it.
    assert "find_similar" in standard
    assert tp.DEFAULT_PROFILE == "standard"


@pytest.mark.parametrize("graph,git", [(True, True), (True, False), (False, True), (False, False)])
def test_available_tools_mirrors_what_the_registrars_register(graph, git):
    mgr = _Manager({"demo": _Backend(graph=graph, git=git)})
    registered = set(_register_all(mgr)._tool_manager._tools)
    mirrored = set(tp.available_tools(has_codebase=True, has_graph=graph, has_git=git))
    assert registered == mirrored


def test_available_tools_without_a_codebase_source():
    mgr = _Manager({"docs": _Backend(type_name="webdoc", graph=False, git=False)})
    registered = set(_register_all(mgr)._tool_manager._tools)
    assert registered == set(tp.available_tools(has_codebase=False, has_graph=False, has_git=False))
    assert registered == {"search", "prompt_hook", "read_guard", "file_context", "deep_search", "feedback",
                          "list_sources",
                          "get_rag_status", "update_source_index"}


def test_select_tools_include_exclude_and_unknown_names():
    avail = list(tp.ALL_TOOLS)
    kept, dropped = tp.select_tools(avail, "core")
    assert kept == [n for n in tp.ALL_TOOLS if n in tp.CORE_TOOLS]
    assert set(kept) | set(dropped) == set(avail)

    kept, _ = tp.select_tools(avail, "core", include=["graph_query"])
    assert "graph_query" in kept
    kept, _ = tp.select_tools(avail, "full", exclude=["update_source_index", "feedback"])
    assert "update_source_index" not in kept and "feedback" not in kept
    # exclude wins over include
    kept, _ = tp.select_tools(avail, "core", include=["graph_query"], exclude=["graph_query"])
    assert "graph_query" not in kept
    # a tool the profile does not cover but a source cannot provide is simply absent
    kept, dropped = tp.select_tools(["search", "feedback"], "full")
    assert kept == ["search", "feedback"] and dropped == []

    with pytest.raises(tp.ToolProfileError):
        tp.select_tools(avail, "turbo")
    with pytest.raises(tp.ToolProfileError):
        tp.select_tools(avail, "core", include=["grep"])


def test_unknown_registered_names_are_never_hidden():
    kept, dropped = tp.select_tools(["search", "some_plugin_tool"], "core")
    assert "some_plugin_tool" in kept and dropped == []


# ---------------------------------------------------------------------------
# applying a profile to a live FastMCP
# ---------------------------------------------------------------------------

def test_apply_tool_profile_prunes_the_registered_tools():
    mgr = _Manager({"demo": _Backend()})
    mcp = _register_all(mgr)
    assert len(mcp._tool_manager._tools) == 27
    kept, dropped = apply_tool_profile(mcp, "core")
    assert set(mcp._tool_manager._tools) == set(kept) == set(tp.CORE_TOOLS)
    assert len(dropped) == 19


def test_instructions_and_guide_name_only_the_tools_the_client_has():
    mgr = _Manager({"demo": _Backend()})
    core = list(tp.CORE_TOOLS)
    text = _build_instructions(mgr, core, "core")
    assert "Tool profile 'core' (5 of 24 tools" in text, "counted as listed: the hooks' tools are not"
    # A tool the client cannot call is not named at all.
    assert "deep_search" not in text and "find_definition" not in text
    assert "find_usages" in text and "describe_symbol" in text
    assert "lynx://guide" in text

    guide = _build_guide(mgr, core, "core")
    assert "`find_definition(" not in guide and "`search_diff(" not in guide
    assert "`describe_symbol(" in guide and "`impact(" in guide
    assert "## Tool profile" in guide

    full = list(tp.ALL_TOOLS)
    assert "Tool profile" not in _build_instructions(mgr, full, "full")
    assert "## Tool profile" not in _build_guide(mgr, full, "full")


def test_resolve_profile_precedence(monkeypatch):
    class _Cfg:
        class tools:
            profile = "core"
    monkeypatch.delenv("LYNX_TOOL_PROFILE", raising=False)
    assert resolve_profile(_Cfg) == "core"
    monkeypatch.setenv("LYNX_TOOL_PROFILE", "full")
    assert resolve_profile(_Cfg) == "full"
    assert resolve_profile(_Cfg, "standard") == "standard"
    with pytest.raises(tp.ToolProfileError):
        resolve_profile(_Cfg, "turbo")


def test_config_tools_block(tmp_path):
    from lynx.config import load_config

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "config_version": 2, "sources": {},
        "tools": {"profile": "core", "include": ["graph_query"], "exclude": ["feedback"]},
    }), encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg.tools.profile == "core"
    assert cfg.tools.include == ("graph_query",)
    assert cfg.tools.exclude == ("feedback",)

    cfg_path.write_text(json.dumps({"config_version": 2, "sources": {}}), encoding="utf-8")
    assert load_config(cfg_path).tools.profile == "standard"

    cfg_path.write_text(json.dumps({
        "config_version": 2, "sources": {}, "tools": {"profile": "turbo"},
    }), encoding="utf-8")
    with pytest.raises(SystemExit):
        load_config(cfg_path)


# ---------------------------------------------------------------------------
# the budget
# ---------------------------------------------------------------------------

# Wire size of tools/list for a codebase source with graph + git (every tool
# registered), after `apply_tool_profile`. Measured 2026-09-07: 5,176 / 11,295 /
# 16,526 characters, once every overlapping tool named its sibling; 4,783 /
# 10,704 / 15,279 before that, and about 31,000 at full before the profiles
# existed. Headroom is now thin: ~120 characters on core, ~270 on full. Raise a
# ceiling only with a reason written next to it.
# 2026-10-12, standard 11,800 -> 12,400: find_similar joined the profile (12,099
# measured). It is the tool that finds parallel implementations of a draft,
# and agents of the default profile could not see it.
# 2026-11-20, standard 12,400 -> 13,000: module_summary joined the profile
# (12,925 measured; the tool itself is 830). It answers with a file's
# signatures, which is what an agent reads instead of opening the whole file,
# and it no longer needs the graph layer. core and full stayed in budget.
# 2026-11-21, standard 13,000 -> 10,800: deep_search moved to full, feedback
# left core and standard, module_summary moved into core (5,295 / 10,288 /
# 16,545 measured).
# 2026-11-21, later: optional arguments advertised without the null branch,
# shorter search descriptions (4,802 / 9,323 / 14,969 measured).
# 2026-11-21, later still: prompt_hook in every profile, the tool Claude Code's
# UserPromptSubmit hook calls (5,232 / 9,753 / 15,399 measured). Claude Code
# defers it, so there it costs its name only.
# 2026-11-22: describe_symbol takes `file`, to pick one of several
# definitions of a name (a test helper defined in 15 files); 5,329 measured
# for core.
# 2026-11-22, later: read_guard in every profile, the tool the PreToolUse hook
# on Read calls (5,831 / 10,352 / 15,998 measured); deferred by Claude Code.
# 2026-11-22, later: search takes `identifiers`, the guessed names Claude
# only writes when there is a slot for them (E24b; 5,962 / 10,483 / 16,129).
# 2026-11-22, later still: read_guard takes `command`, for the PreToolUse hook
# on Bash (E25: Claude read code through Bash, not Read).
# 2026-11-30: history in standard, git's word on a file before an edit: what
# changes with it, who wrote it, its fix commits (11,238 / 16,884 measured).
# 2026-11-30, later: change_risk in standard, the same after the edit: who
# leans on what changed, what is missing, which tests reach it (11,850 /
# 17,496 measured).
# 2026-11-30, later still: health in full only, the hotspots of a source and
# the check of that ranking against its fix commits (18,170 measured).
# 2026-11-30, last: dead_code in full only, what no edge reaches and no file
# names (18,937 measured).
# 2026-11-30, and doc_drift in full: docs naming what the code no longer has
# (19,652 measured).
# 2026-12-01: file_context in every profile, the tool the PostToolUse hook on
# Read and the edit tools calls: a file's users, history, fixes, tests and
# other sessions' edits next to the file (6,618 / 12,431 / 20,233 measured);
# deferred by Claude Code, so there it costs its name only.
# 2026-12-01, later: why in standard, the decisions the repository records
# (decision files, WHY: and DECISION: comments) that govern a file, folder or
# symbol: what an agent should know before changing code a team chose
# (13,084 / 20,886 measured).
# 2026-12-01, last: recipe in standard, what a complete addition of another
# one touches, learned from the commits that added its siblings: fitting new
# code into a large codebase is what Lynx is for (13,709 / 21,511 measured).
# 2026-12-01, later: health takes `view` and `mark`, the queue of findings to
# fix first (each with its first step and the tests to run) and a person's
# verdict on one by its id; full only (21,948 measured).
# 2026-12-01, later still: graph_query lists cycles, flows, rules and matrix,
# the structure of a codebase (cycles between folders and files, call trees
# from its entry points, the dependency rules a team writes, the folder
# matrix) as operations of the tool it already has (13,799 / 22,059).
# 2026-12-01, last: history takes `symptom`, an error or a stack trace, and
# answers with the recent commits most likely to have brought it: the first
# question when something broke, on the tool that already reads git (13,991 /
# 22,251 measured).
# 2026-12-03: the hooks' three tools leave tools/list (they stay callable by
# name, which is all a Claude Code hook needs), and `why` names its siblings
# (5,030 / 12,561 / 20,834 measured).
# 2026-12-04: health's `mark` says it saves, and health is no longer
# annotated read-only (full 20,841 measured).
_WIRE_BUDGET = {"core": 5_050, "standard": 12_600, "full": 20_850}
_MAX_DESCRIPTION = 450


@pytest.mark.parametrize("profile", ["core", "standard", "full"])
def test_tools_list_stays_within_budget(profile):
    mgr = _Manager({"demo": _Backend()})
    mcp = _register_all(mgr, LynxServer)
    apply_tool_profile(mcp, profile)
    wire = _wire(mcp)
    assert len(wire) <= _WIRE_BUDGET[profile], (
        f"tools/list for {profile!r} is {len(wire)} chars, budget {_WIRE_BUDGET[profile]}")
    for tool in asyncio.run(mcp.list_tools()):
        assert len(tool.description or "") <= _MAX_DESCRIPTION, tool.name
        schema = json.dumps(tool.inputSchema)
        # A string-valued "title" is pydantic's generated label; a parameter that
        # happens to be named title would render as `"title": {`, and is fine.
        assert '"title": "' not in schema, f"{tool.name}: schema titles are dead weight"


def test_the_hooks_tools_answer_a_call_but_are_not_listed(caplog):
    """Claude Code's hooks call them by name; the model has no use for them,
    and a session paid for them on every turn. A hook's call must not miss
    the SDK's cache either: that lists every tool again and logs a warning,
    once per file read."""
    import logging
    from mcp import types
    mgr = _Manager({"demo": _Backend()})
    mcp = _register_all(mgr, LynxServer)
    apply_tool_profile(mcp, "core")
    listed = {t.name for t in _listed(mcp)}
    assert "search" in listed and not listed & set(tp.HOOK_TOOLS)
    assert set(tp.HOOK_TOOLS) <= set(mcp._tool_manager._tools), "registered: a hook calls them by name"
    call = types.CallToolRequest(method="tools/call",
                                 params=types.CallToolRequestParams(name="read_guard", arguments={}))
    with caplog.at_level(logging.DEBUG, logger="mcp"):
        out = asyncio.run(mcp._mcp_server.request_handlers[types.CallToolRequest](call))
    assert not out.root.isError, out
    assert "not listed" not in caplog.text and "cache miss" not in caplog.text


def test_calling_a_hidden_tool_names_the_profile_and_the_fix():
    from mcp.server.fastmcp.exceptions import ToolError

    mgr = _Manager({"demo": _Backend()})
    mcp = LynxServer("t")
    _register_search_tools(mcp, mgr)
    _register_global_tools(mcp, mgr)
    _, dropped = apply_tool_profile(mcp, "core")
    assert "list_sources" in dropped
    mcp.hidden_tools = {n: hidden_tool_message(n, "core") for n in dropped}
    with pytest.raises(ToolError) as exc:
        asyncio.run(mcp.call_tool("list_sources", {}))
    msg = str(exc.value)
    assert "not loaded in tool profile 'core'" in msg
    assert "--profile full" in msg and "tools.include" in msg
    # a genuinely unknown name still fails the SDK way
    with pytest.raises(ToolError):
        asyncio.run(mcp.call_tool("no_such_tool", {}))


def test_server_reports_the_package_version_not_the_sdk_version():
    import importlib.metadata

    mcp = LynxServer("t")
    opts = mcp._mcp_server.create_initialization_options()
    assert opts.server_version == package_version()
    assert opts.server_version != importlib.metadata.version("mcp")


# ---------------------------------------------------------------------------
# the instructions an agent sees first
# ---------------------------------------------------------------------------

def test_the_instructions_lead_with_how_to_find_code():
    # On the Sketchbook bench (2026-11-21) Claude Code never called Lynx to fix
    # a bug while the instructions opened with "before writing new code": the
    # first thing they say is now how to find where something happens.
    mgr = _Manager({"demo": _Backend()})
    text = _build_instructions(mgr, list(tp.STANDARD_TOOLS), "standard")

    lead = text[:400]
    assert "find where something happens" in lead and "`search` instead of grep" in lead
    assert text.index("`search`") < text.index("`find_similar`") < text.index("Sources:")


def test_the_instructions_name_find_similar_only_where_it_is_loaded():
    mgr = _Manager({"demo": _Backend()})

    assert "find_similar` on your" not in _build_instructions(mgr, list(tp.CORE_TOOLS), "core")
    assert "find_similar` on your" in _build_instructions(mgr, list(tp.STANDARD_TOOLS), "standard")


def test_the_instructions_stay_short_for_one_source():
    # They ride in the context of every call. One source, standard profile:
    # 1,768 characters before the rewrite of 2026-11-21.
    mgr = _Manager({"demo": _Backend()})
    text = _build_instructions(mgr, list(tp.STANDARD_TOOLS), "standard")

    assert len(text) <= 1300
    assert "`source` can be left out" in text and "Per-source tools" not in text


def test_the_instructions_fit_what_claude_code_keeps(monkeypatch):
    # Claude Code cuts them at 2,048 characters. Thirty sources with long
    # paths would not fit; without the paths they do, and the advice at the
    # top survives either way.
    backends = {}
    for i in range(30):
        b = _Backend()
        b.source_config = {"path": f"C:/projects/client-{i:02d}/a-rather-long/source/tree",
                           "git_integration": {"enabled": True}}
        backends[f"src{i:02d}"] = b
    mgr = _Manager(backends)

    text = _build_instructions(mgr, list(tp.STANDARD_TOOLS), "standard")

    assert len(text) <= 2048
    assert "client-00" not in text and "src29" in text


def test_optional_arguments_are_advertised_without_the_null_branch():
    # `x: str | None = None` used to reach the client as anyOf [string, null]
    # with default null, on every optional argument of every tool.
    mgr = _Manager({"demo": _Backend()})
    mcp = _register_all(mgr)
    apply_tool_profile(mcp, "full")

    listed = {t.name: t.inputSchema for t in asyncio.run(mcp.list_tools())}
    assert '{"type": "null"}' not in json.dumps(listed)
    props = listed["search"]["properties"]
    assert props["top_k"]["type"] == "integer" and "default" not in props["top_k"]
    assert [b.get("type") for b in props["source"]["anyOf"]] == ["string", "array"]
    assert props["outline"]["default"] is False
    # What the server accepts is unchanged: the arguments are still optional.
    assert listed["search"]["required"] == ["query"]


def test_only_search_asks_to_be_loaded_up_front():
    # Claude Code defers MCP tools behind a tool search unless a tool's _meta
    # says otherwise; deferred, they lose to the always-loaded Grep and Glob.
    # `search` is the way in; each schema loaded up front rides in every call.
    mgr = _Manager({"demo": _Backend()})
    mcp = _register_all(mgr)
    apply_tool_profile(mcp, "standard")

    flagged = {t.name for t in asyncio.run(mcp.list_tools())
               if (t.meta or {}).get("anthropic/alwaysLoad") is True}

    assert flagged == {"search"}
    # On the wire the SDK serializes by alias: the key is `_meta`.
    entry = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "search")
    assert entry.model_dump(mode="json", by_alias=True, exclude_none=True)["_meta"] == {
        "anthropic/alwaysLoad": True}
