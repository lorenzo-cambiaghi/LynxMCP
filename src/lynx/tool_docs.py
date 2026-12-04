"""The text every MCP client reads for each tool: descriptions and parameter
descriptions, kept short on purpose.

Tool definitions are sent once per session and then sit in the model's
context for every turn, so each character here is paid for on every
request. The rule of thumb that shaped these strings: say what the tool
answers and the one thing a model tends to get wrong when calling it, and
nothing else. The catalog of sources, the escalation ladder and the score
scale live once in the handshake `instructions` (see `server.py`), and the
long playbook is the `lynx://guide` resource, fetched only when wanted.
Arguments are not re-listed in prose: the input schema already carries
them, with the descriptions below.

Measured against the previous descriptions on the same 17 tools: 32.5k
characters of `tools/list` down to about a third.
"""
from __future__ import annotations

TOOL_DESCRIPTIONS = {
    "search": (
        "Find where something happens in the indexed code and docs, by meaning "
        "and by name: describe it in plain words ('where the player picks a seat "
        "to enter'). Ranked file:line hits, the best with its code, the rest as "
        "signatures; a score near 0.03 is a strong match. Omit `source` to search "
        "every source. outline=true: signatures only."
    ),
    "prompt_hook": (
        "Hook only, do not call: Claude Code's UserPromptSubmit hook (mcp_tool) "
        "sends the prompt and gets the code map of the request as hook JSON."
    ),
    "read_guard": (
        "Hook only, do not call: Claude Code's PreToolUse hooks on Read and Bash call it."
    ),
    "file_context": (
        "Hook only, do not call: Claude Code's PostToolUse hook on Read and edits calls it."
    ),
    "deep_search": (
        "Escalation for when `search` came back weak or empty: runs 2-4 genuinely "
        "different phrasings of the same need and returns the first set that "
        "passes the quality threshold, or the strongest weak set with a warning. "
        "Slower than `search`; do not start here."
    ),
    "graph_query": (
        "The code knowledge graph (calls, inheritance, imports), for what "
        "find_usages, impact and describe_symbol do not cover. "
        "operation: callers | callees | subclasses | superclasses | "
        "imports | neighbors | shortest_path | overview | surprising_connections "
        "| status | audit (symbol = a C# package: SOLID findings with refactor "
        "fences) | cycles | flows | rules | matrix. `symbol` is matched as a "
        "case-insensitive substring; results carry file:line."
    ),
    "find_definition": (
        "Jump to where a symbol is defined, when you already know its name; the "
        "first match comes with its body, the others with their signature. "
        "AST-precise with the graph layer, BM25 otherwise; each hit says which. "
        "Use `search` when you can only describe the code, describe_symbol for "
        "the callers and tests too."
    ),
    "find_usages": (
        "Every use of a symbol: calls and subtypes (from the graph when on) plus "
        "textual references that contain the name as a word, with their lines; "
        "definition excluded. Answers 'who uses X' at one hop; `impact` walks "
        "the chain further and adds the tests."
    ),
    "find_tests_for": (
        "The tests of a symbol: those that reach it through the call graph ([dN] "
        "= N calls away, even if they never name it) and those that name it, "
        "under conventional test paths (tests/, spec/, __tests__/, test_*, *_test.*, "
        "*.spec.*, *Test.cs, *Tests.cs); test_path_pattern replaces them. "
        "describe_symbol and impact include the same tests."
    ),
    "find_similar": (
        "Code semantically similar to a snippet you already have, dense search "
        "only: use it before writing a function, to check whether something like "
        "it exists. `search` is the one to call when you can describe the need in "
        "words instead. Snippets are cut at 2000 chars."
    ),
    "describe_symbol": (
        "One call to understand a symbol before changing it: its code, callers, "
        "callees and tests; for a class, its bases, subtypes and member "
        "signatures instead of the body. No read_file needed after. Calls and "
        "types need the graph layer; definition and tests always work."
    ),
    "impact": (
        "Answer 'what breaks if I change this': everything that reaches a symbol "
        "transitively through the call graph, with hop distance, plus the tests "
        "to re-run. Use find_usages for the direct, one-hop answer; use this "
        "before a risky edit, when the indirect callers are the point. "
        "max_depth trades reach for noise: 2 stays close to the change, 6 on a "
        "hub symbol can return most of the codebase. Transitive callers need the "
        "graph layer."
    ),
    "module_summary": (
        "A file as a unit: each symbol it defines on one line (span, signature, "
        "doc line), its imports and the files depending on it (those two need the "
        "graph). Read it instead of opening an unknown file; describe_symbol "
        "covers one symbol in it."
    ),
    "repo_overview": (
        "Orientation for an unfamiliar codebase: languages by file count, "
        "frameworks, manifests, likely entry points, and build/test/run commands. "
        "Filesystem scan, no index needed. Call once per session."
    ),
    "export_graph": (
        "Write a self-contained offline HTML view of a symbol's blast radius "
        "(mode=symbol) or a file's imports and dependents (mode=module), for a "
        "human to open or attach to a PR. Returns the file path."
    ),
    "search_diff": (
        "Search only the files added or modified against a base branch "
        "(auto-detected main / master / develop). For code review: what else in my "
        "change uses this formula? Returns the base, the modified files and the hits."
    ),
    "history": (
        "Before changing a file or folder: how often it changes, who wrote it, the "
        "files that usually change with it, and its fix commits (from git). With "
        "`symptom`: the recent commits most likely to have caused it."
    ),
    "change_risk": (
        "After an edit, before you finish: the symbols you changed, the code outside "
        "your change that uses them, files that usually change with yours and are "
        "missing, and the tests that reach your change."
    ),
    "doc_drift": (
        "Docs that name what the code no longer has: links to missing files "
        "(certain), paths that match no file (likely), code names no code file "
        "writes (possible, with include_possible); calls to what a vendor's docs "
        "deprecate."
    ),
    "recipe": (
        "Before adding another tool, panel, command or exporter: what a complete addition "
        "touches here, from the commits that added its siblings: the files most changed, "
        "the lines listing them, the new files added."
    ),
    "why": (
        "Why the code is shaped this way: decisions the repository records (files like "
        "docs/decisions/0003-x.md, WHY: and DECISION: comments) governing a file, folder or "
        "symbol, or matching words. Empty: what is in force, needs review or is stale. "
        "Ask it before changing how something is designed; what a symbol does is "
        "describe_symbol, who changed it and when is history."
    ),
    "dead_code": (
        "Functions, methods and types nothing reaches: no call, type use or base in "
        "the graph, and the name written nowhere else in the source, docs and config "
        "included. Tiers: high (private), medium (public), low (a framework may call it)."
    ),
    "health": (
        "Where the code is hardest to change safely: files both complex (branches) "
        "and changing (commits), ranked, checked against its fix commits. "
        "view='queue': findings to fix first (long or nested code, empty catches, "
        "repeats, queries in loops, per-frame lookups), each with its first step "
        "and tests; view='plans': refactoring plans."
    ),
    "feedback": (
        "Report that the index could not answer you, before giving up. Appended to "
        "a local log (never uploaded) so the index owner can tune sources and "
        "filters."
    ),
    "list_sources": (
        "List which sources exist and what each one is: name, type, path, chunk "
        "count and drift flag. Read from config and metadata, no index opened. "
        "Call it first when you do not know the source names a `source` argument "
        "expects; for how fresh one index is, and whether to rebuild it, use "
        "get_rag_status instead."
    ),
    "get_rag_status": (
        "Index state for one or all sources: freshness, chunk count, last update, "
        "drift. Check it before considering a rebuild."
    ),
    "update_source_index": (
        "Re-check every file of a source and re-index what changed (a webdoc "
        "source is crawled again). Blocking; the watcher keeps codebase sources "
        "current, so use it after a big merge, edits made while Lynx was not "
        "running, or a drift warning."
    ),
}

# Parameter descriptions, keyed "tool.param". Shared parameters use the
# "*.param" key.
PARAM_DESCRIPTIONS = {
    "*.source": "Source name. Omit when only one source applies.",
    "*.sources": "Source name, list of names, or omit for all sources, fused.",
    "*.file_glob": "Restrict to paths matching this glob, e.g. `*.cs`.",
    "*.extensions": "Restrict to these extensions, e.g. ['.cs'].",
    "*.path_contains": "Restrict to paths containing this substring.",
    "*.top_k": "Max results; default from config.",
    "*.limit": "Max results.",

    "search.query": "What the code does, in plain words; a name works too.",
    "search.outline": "Signatures only, no code.",
    "search.identifiers": "Names you expect the code to use (guesses are fine), searched with the query.",

    "deep_search.queries": "2-4 genuinely different phrasings, tried in order.",
    "deep_search.mode": "dense | sparse | hybrid (single source only).",
    "deep_search.min_score": "Quality threshold override.",
    "deep_search.min_results": "Minimum results for a variant to count as strong.",
    "deep_search.return_all_variants": "Include per-variant diagnostics (single source only).",

    "update_source_index.source": "Source to rebuild.",
    "update_source_index.force": "Rebuild even without new git commits.",
    "get_rag_status.source": "Source to inspect; omit for all.",

    "prompt_hook.prompt": "The prompt.",
    "read_guard.file_path": "File.",
    "read_guard.offset": "Offset.",
    "read_guard.limit": "Limit.",
    "read_guard.command": "Bash command.",
    "file_context.file_path": "File.",
    "file_context.tool": "Tool.",
    "file_context.session": "Session.",
    "file_context.new_string": "Edit text.",

    "feedback.trying_to_do": "What you were trying to find or answer.",
    "feedback.tried": "Tools and queries you already tried.",
    "feedback.stuck": "Where exactly you got stuck.",

    "graph_query.operation": "One of the operations listed in the tool description.",
    "graph_query.symbol": "Symbol the operation acts on (none for overview / status / rules; a folder for "
                          "cycles / matrix; a function for flows: its call tree).",
    "graph_query.target": "Destination symbol for shortest_path.",
    "graph_query.relation_filter": "neighbors: calls | inherits | imports | imports_from | contains.",
    "graph_query.depth": "neighbors: hops (1-6); subclasses/superclasses: levels (1-10); flows: calls "
                         "(1-10); 0: default.",
    "graph_query.limit": "Max edges.",
    "graph_query.max_hops": "shortest_path: max path length.",
    "graph_query.top_n": "overview / surprising_connections: items to return.",
    "graph_query.min_community_size": "overview: minimum community size.",

    "find_definition.symbol": "Identifier, e.g. `MyClass` or `MyClass.handleClick`.",
    "find_usages.symbol": "Identifier to find the uses of.",
    "find_tests_for.symbol": "Identifier to find tests for.",
    "find_tests_for.test_path_pattern": "Regex for test file paths, replacing the defaults.",
    "find_similar.snippet": "Code block to match; cut at 2000 chars.",

    "describe_symbol.symbol": "Identifier, e.g. `MyClass` or `MyClass.handleClick`.",
    "describe_symbol.file": "Path fragment, to pick one of several definitions.",
    "describe_symbol.callers_limit": "Max callers.",
    "describe_symbol.callees_limit": "Max callees.",
    "describe_symbol.tests_limit": "Max tests.",

    "impact.symbol": "Identifier whose blast radius to compute.",
    "impact.max_depth": "Call-graph hops to walk (1-6).",
    "impact.tests_limit": "Max tests.",

    "module_summary.file": "File path or fragment, e.g. `VoxelWorld.cs`.",
    "module_summary.limit": "Max symbols to list.",

    "export_graph.target": "Symbol (mode=symbol) or file path / fragment (mode=module).",
    "export_graph.mode": "symbol | module.",
    "export_graph.depth": "Hops for symbol mode (1-6).",
    "export_graph.out": "Output path; default: the reports dir.",

    "search_diff.query": "What the code does, in plain words.",
    "search_diff.base": "Base branch; default auto-detected.",
    "search_diff.top_k": "Max hits.",

    "history.target": "File or folder; empty for the whole source.",
    "history.days": "Window for recent churn, in days.",
    "history.symptom": "An error, stack trace or failing test: which recent commit likely brought it.",

    "change_risk.base": "Branch the change left (whole branch); empty: uncommitted changes.",

    "doc_drift.target": "Folder of docs to check; empty for the whole source.",
    "doc_drift.include_possible": "Also list code names no code file writes.",
    "why.target": "File, folder, symbol or words; empty for all decisions.",
    "recipe.like": "An existing one like the new one: name or file path.",

    "dead_code.target": "Folder to search; empty for the whole source.",
    "dead_code.include_low": "Also list what a framework or a convention may call.",

    "health.target": "Folder to rank; empty for the whole source.",
    "health.days": "Window of commits, in days.",
    "health.view": "hotspots; queue: what to fix first; findings: all, with ids; plans: refactorings.",
    "health.mark": "Saves 'ID STATUS [note]': acknowledged, false_positive, resolved or open.",
}


def desc(tool: str) -> str:
    return TOOL_DESCRIPTIONS[tool]


def param(key: str) -> str:
    return PARAM_DESCRIPTIONS[key]
