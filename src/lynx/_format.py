"""Output formatting helpers for the MCP tools.

Pure presentation: each function turns a result/edge/summary dict into the plain
text the MCP tool returns. Extracted from `server.py` (which had grown to ~1.5k
lines) so the tool-registration logic and the rendering live apart. `server.py`
re-imports every name here, so `lynx.server._format_*` keeps resolving for
callers/tests that referenced them at their old home.
"""
from __future__ import annotations

from .fs_scan import to_rel_path
from .outline import doc_of, signature_for


# ----------------------------------------------------------------------
# Search / deep-search rendering
# ----------------------------------------------------------------------


# How much code one answer carries. Chunks are small as a rule (median 120
# to 280 characters on four real indexes, p99 about 4,000), but a search
# that met a few generated methods of 8,000 to 12,000 characters each used
# to hand the model 40,000 or more. A body is cut past RESULT_BODY_CHARS (1%
# of chunks are that long), and once a response holds RESPONSE_BODY_CHARS
# of bodies, the remaining hits come as outlines: still ranked and cited,
# one read away.
RESULT_BODY_CHARS = 4000
RESPONSE_BODY_CHARS = 16000
# What the MCP `search` answer carries: the best hit with its code (or the
# first few, when they are short), the rest as signatures. An agent that is
# about to edit reads the lines anyway, so bodies past the first were paid
# twice. Measured on the Sketchbook bench (2026-11-21): two default searches
# returned 4,000-6,400 characters each and Claude still opened the files;
# with signatures the same hits took about 1,000. The CLI keeps the full view.
SEARCH_BODY_CHARS = 2000


def _display_path(item: dict, root=None) -> str:
    """Where a result lives, as the model should read it: the path inside its
    source (`django/urls/resolvers.py`), not a bare file name that a large
    repository repeats in a hundred folders, and not the absolute path that
    repeats the same prefix on every line. `rel_path` when the result carries
    one; otherwise the absolute path made relative to `root`."""
    rel = item.get("rel_path")
    if rel:
        return rel
    path = item.get("file_path") or item.get("file") or ""
    if not path:
        return "?"
    return to_rel_path(path, root)


def _line_span(start, end) -> str:
    """`L12-30`, `L12`, or "" when the lines are unknown."""
    if start and end and start != end:
        return f"L{start}-{end}"
    return f"L{start}" if start else ""


def _loc(item: dict, root=None) -> str:
    """`path:L12-30` for a result, node or edge endpoint."""
    span = _line_span(item.get("start_line") or 0, item.get("end_line") or 0)
    path = _display_path(item, root)
    return f"{path}:{span}" if span else path


def _capped(content: str, limit: int) -> tuple:
    """(text, lines left out). Cut at a line break so no line is half shown."""
    if len(content) <= limit:
        return content, 0
    cut = content.rfind("\n", 0, limit)
    if cut < limit // 2:
        cut = limit
    shown = content[:cut]
    return shown, content.count("\n", cut) + (0 if content.endswith("\n") else 1)


def _result_header(i, res) -> str:
    score = res.get("score", 0.0)
    sym = res.get("symbol_name") or ""
    sym_suffix = f"  {sym}" if sym and not sym.startswith("<") else ""
    span = _line_span(res.get("start_line") or 0, res.get("end_line") or 0)
    loc = f"{_display_path(res)} {span}".rstrip()
    head = f"--- {i}. {loc}{sym_suffix} (Score: {score:.4f}) ---\n"
    if "source" in res:
        head += f"    source: {res['source']}\n"
    return head


def _format_one_result(i, res, limit: int = RESULT_BODY_CHARS):
    """Render one result block: header with symbol/line context + content body.

    The header surfaces the AST chunker metadata so the AI can cite the
    result precisely (e.g. "see MyClass.handleClick in Combat/Foo.cs L42-58")
    instead of just naming the file. A body longer than `limit` is cut, and
    the cut says which lines are left to read.
    """
    content = res.get("content", "") or ""
    shown, left = _capped(content, limit)
    body = shown.rstrip("\n")
    if left:
        end = res.get("end_line") or 0
        first = end - left + 1 if end else 0
        where = f"{_display_path(res)}:{_line_span(first, end)}" if first > 0 else _display_path(res)
        body += f"\n    [... {left} more lines, cut at {limit} chars: read {where}]"
    return _result_header(i, res) + body + "\n\n"


def _format_one_outline(i, res):
    """Compact, body-free render of one result for cheap triage: the same
    header/citation as the full view, but `signature` + a doc line instead of
    the body. The agent reads the real body on demand (find_definition or the
    cited file:line). Derivation shared with `/api/v1/search?view=outline`."""
    out = _result_header(i, res)
    content = res.get("content", "")
    out += f"    {signature_for(content, res.get('symbol_kind', ''), res.get('language', ''))}\n"
    doc = doc_of(content, res.get("language", ""))
    if doc:
        out += f"    ↳ {doc}\n"
    return out + "\n"


# Less room than this left in the budget: the next hit comes as an outline
# rather than as a few lines of its body.
_MIN_BODY_CHARS = 300


def _render_results(results, budget: int = RESPONSE_BODY_CHARS) -> str:
    """Bodies until the response holds `budget` characters of them, then
    outlines for the rest, with one line saying so. Each body is cut to the
    room left (and to RESULT_BODY_CHARS), so the budget is a ceiling."""
    out, used, switched = [], 0, False
    for i, res in enumerate(results, 1):
        room = min(RESULT_BODY_CHARS, budget - used)
        if room < _MIN_BODY_CHARS or switched:
            if not switched:
                out.append(f"(Output budget of {budget} chars of code reached: "
                           f"results {i}-{len(results)} as outlines; read a body by its "
                           f"file:line.)\n\n")
                switched = True
            out.append(_format_one_outline(i, res))
            continue
        out.append(_format_one_result(i, res, room))
        # What the answer holds, not the chunk: an 8,000-char chunk shows 4,000.
        used += len(_capped(res.get("content") or "", room)[0])
    return "".join(out)


def _format_outline_results(query, results, source_label, filter_suffix):
    if not results:
        return f"No results found for '{query}' in {source_label}{filter_suffix}."
    out = (
        f"Found {len(results)} results for '{query}' in {source_label}"
        f"{filter_suffix} — OUTLINE (signatures only; read a body you need with "
        f"find_definition, or by its file:line):\n\n"
    )
    for i, res in enumerate(results, 1):
        out += _format_one_outline(i, res)
    return out


def _format_search_results(query, results, source_label, filter_suffix,
                           budget: int = RESPONSE_BODY_CHARS):
    if not results:
        return f"No results found for '{query}' in {source_label}{filter_suffix}."
    out = f"Found {len(results)} results for '{query}' in {source_label}{filter_suffix}:\n\n"
    return out + _render_results(results, budget)


def _format_deep_response(response, queries, source_label, meta_suffix):
    results = response["results"]
    tried = response["variants_tried"]
    total = len(queries)
    winning = response["winning_variant_index"]
    all_weak = response["all_weak"]

    if all_weak:
        if not results:
            return (
                f"No results found across {tried} query variant(s) in "
                f"{source_label}{meta_suffix}. Consider relaxing filters or "
                f"rephrasing the question."
            )
        header = (
            f"WARNING: all {tried} query variants returned WEAK results "
            f"in {source_label}{meta_suffix} (no variant crossed the threshold). "
            f"Showing the strongest weak set below.\n\n"
        )
    else:
        header = (
            f"Found {len(results)} results in {source_label} "
            f"(variant {winning}/{total} won{meta_suffix}):\n\n"
        )

    out = header + _render_results(results)

    if "per_variant" in response:
        out += "\n--- Per-variant summary ---\n"
        for i, v in enumerate(response["per_variant"], 1):
            status_label = "PASSED" if v["passed_threshold"] else "weak"
            n = len(v["results"])
            ts = v.get("top_score")
            ts_str = f"{ts:.4f}" if isinstance(ts, (int, float)) else "n/a"
            out += (
                f"  variant {i}/{total} ({status_label}): "
                f"{n} result(s), top_score={ts_str}, query={v['query']!r}\n"
            )
    return out


def _build_filter_suffix(file_glob, extensions, path_contains):
    parts = []
    if file_glob:
        parts.append(f"file_glob={file_glob!r}")
    if extensions:
        parts.append(f"extensions={list(extensions)!r}")
    if path_contains:
        parts.append(f"path_contains={path_contains!r}")
    return f" (filters: {', '.join(parts)})" if parts else ""


# ----------------------------------------------------------------------
# Graph edge / node rendering
# ----------------------------------------------------------------------


def _format_history(source: str, d: dict) -> str:
    """Render a `history` answer: how much the target changes, who made it,
    what changes with it, and the commits that fixed bugs in it."""
    import datetime as _dt

    def day(ts):
        return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d") if ts else "?"

    what = "folder" if d.get("folder") else "file"
    head = f"history of {what} {d.get('target')!r} in {source!r}"
    if not d.get("commits"):
        return f"{head}: no commit touches it."
    lines = [
        f"{head}:",
        f"  {d['commits']} commits, {d['lines']} lines changed, from {day(d['first'])} to {day(d['last'])}; "
        f"in the last {d['days']} days {d['recent_commits']} commits, {d['recent_lines']} lines.",
    ]
    owners = ", ".join(f"{o['author']} {o['commits']}" for o in d.get("owners", []))
    lines.append(f"  Authors: {d['authors']} ({owners}); bus factor {d['bus_factor']} "
                 f"(fewest authors behind 80% of the commits).")
    if d.get("co_changes"):
        lines.append("  Changes together with (shared commits, share of this file's commits):")
        for c in d["co_changes"]:
            lines.append(f"    {c['path']}  {c['together']}  {round(c['share'] * 100)}%")
    if d.get("hotspots"):
        lines.append(f"  Most changed in the last {d['days']} days (commits, lines):")
        for h in d["hotspots"]:
            lines.append(f"    {h['path']}  {h['commits']}  {h['lines']}")
    if d.get("fix_commits"):
        lines.append(f"  Fix commits (by message): {d['fix_commits']}, the latest:")
        for f in d["fixes"]:
            lines.append(f"    {f['commit']} {day(f['date'])} {f['subject']}")
    return "\n".join(lines)


def _format_doc_drift(source: str, d: dict) -> str:
    """Render a `doc_drift` answer: the references in the docs to files or
    symbols the code no longer has, most certain first."""
    head = f"doc drift in {d.get('target')!r} of {source!r}"
    found = d.get("findings") or []
    if not found:
        return "\n".join([f"{head}: every checked reference in its {d.get('docs_read', '?')} docs points at "
                          "something that exists."] + _vendor_drift(d))
    tally = ", ".join(f"{n} {k}" for k, n in (d.get("counts") or {}).items())
    lines = [f"{head}: {d.get('total')} references ({tally}) in {d.get('docs_read', '?')} docs.",
             "  certain: a link to a missing file; likely: a path that matches no file; "
             "possible (with --all): a code name no code file writes."]
    for f in found:
        lines.append(f"  {f['level']:<8} {f['doc']}:{f['line']}  {f['ref']}  ({f['why']})")
    if len(found) < d.get("total", 0):
        lines.append(f"  and {d['total'] - len(found)} more")
    return "\n".join(lines + _vendor_drift(d))


def _vendor_drift(d: dict) -> list:
    uses = d.get("deprecated_uses") or []
    if not uses:
        return []
    out = [f"  Code that calls what its vendor's docs call deprecated ({len(uses)}, from "
           f"{d.get('vendor_pages', 0)} pages of docs sources):"]
    for u in uses[:40]:
        out.append(f"    {u['file']}:{u['line']}  {u['api']}" + (f" (x{u['uses']})" if u["uses"] > 1 else "")
                   + f"  {u['note']}" + (f" {u['url']}" if u["url"] else ""))
    return out


def _format_dead_code(source: str, d: dict) -> str:
    """Render a `dead_code` answer: the symbols and files nothing reaches,
    by tier, and what that means."""
    head = f"dead code in {d.get('target')!r} of {source!r}"
    syms = d.get("symbols") or []
    counts = d.get("counts") or {}
    if not syms:
        return (f"{head}: nothing found. Every function and type is reached in the graph or named "
                f"somewhere else in the source's {d.get('files_read', '?')} files.")
    tally = ", ".join(f"{n} {k}" for k, n in counts.items())
    lines = [f"{head}: {d.get('total')} symbols ({tally}). Nothing in the graph reaches them and their name is "
             f"written only in their declaration, across {d.get('files_read', '?')} files of code, docs and config.",
             "  high: private, safe to delete once read; medium: public, another project may use it; "
             "low (with --all): a framework or a naming convention may call it."]
    for s in syms:
        lines.append(f"  {s['tier']:<6} {s['kind']:<8} {s['label']}  {s['file']}:{s['line']}")
    if len(syms) < d.get("total", 0):
        lines.append(f"  and {d['total'] - len(syms)} more")
    for f in d.get("files") or []:
        lines.append(f"  file {f['path']}: all its {f['symbols']} symbols, and no file imports it ({f['tier']})")
    return "\n".join(lines)


def _rule_name(rule: str) -> str:
    from .findings import RULES
    return RULES[rule][0] if rule in RULES else rule.replace("_", " ")


def _findings_head(d: dict) -> str:
    f = d.get("findings") or {}
    s = f.get("scan") or {}
    marked = ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in sorted((f.get("marked") or {}).items()))
    return (f"{f.get('shown', 0)} findings, {f.get('in_changed', 0)} in code changed in {d.get('days')} days"
            + (f"; marked: {marked}" if marked else "")
            + f" ({s.get('files', 0)} files read, {s.get('parsed', 0)} parsed again, {s.get('ms', 0)} ms)")


def _format_rule_checks(d: dict) -> list:
    checks = d.get("rule_checks") or []
    if not checks:
        return ["  Rules not checked: too few files with a fix commit in the window to tell."]
    parts = []
    for c in checks:
        verdict = "better than size" if c["beats_size"] else "no better than size"
        parts.append(f"{_rule_name(c['rule'])} x{c['lift']} ({c['files']} files; the largest files x{c['size_lift']}: "
                     f"{verdict})")
    return ["  Each rule on this repository, files with a fix commit in the window against all files: "
            + "; ".join(parts) + ". Today's code against past fixes: a fix may have shaped what a rule sees now."]


def _format_finding(i, f: dict, indent: str = "  ") -> list:
    from .health import step_and_gain
    step, gain = step_and_gain(f)
    mark = {"acknowledged": ", acknowledged", "resolved": ", marked resolved but still found"}.get(f.get("status"), "")
    out = [f"{indent}{i}. [{f['severity']}] {_rule_name(f['rule'])}: {f['path']}:{f['line']}  {f['message']}{mark}",
           f"{indent}   First step: {step} Gain: {gain}."]
    tests = f.get("tests")
    if tests:
        out.append(f"{indent}   Tests to run: " + ", ".join(f"{t['label']} ({t['file']})" for t in tests) + ".")
    elif f.get("untested"):
        out.append(f"{indent}   No test reaches it: write one before the change.")
    if f.get("runtime_share"):
        out.append(f"{indent}   It takes {round(f['runtime_share'] * 100, 1)}% of the profiled time.")
    out.append(f"{indent}   {f.get('commits', 0)} commits and {f.get('fixes', 0)} fix commits in the window; "
               f"id {f['id']}")
    return out


def _format_health_queue(head: str, d: dict) -> list:
    q = d.get("queue") or {}
    lines = [f"{head}: what to fix first, of {_findings_head(d)}."]
    if q.get("now"):
        lines.append(" Now (high or medium, in code that changes):")
        for i, f in enumerate(q["now"], 1):
            lines += _format_finding(i, f)
    if q.get("next"):
        lines.append(f" Next ({q['next_total']}" + (f", the first {len(q['next'])}" if q["next_total"] > len(q["next"])
                                                   else "") + "):")
        for i, f in enumerate(q["next"], 1):
            lines += _format_finding(i, f)
    if q.get("later_total"):
        lines.append(f" Later ({q['later_total']}: code nobody changed in {d.get('days')} days, cheap to leave, "
                     "or acknowledged), e.g.:")
        for f in q["later"]:
            lines.append(f"  - [{f['severity']}] {_rule_name(f['rule'])}: {f['path']}:{f['line']}  {f['message']}"
                         f"  (id {f['id']})")
    if not (q.get("now") or q.get("next") or q.get("later_total")):
        lines.append("  Nothing to fix: no finding, or every one marked.")
    lines += _format_rule_checks(d)
    lines += _runtime_lines(d)
    lines.append("  Mark one: mark='ID STATUS [note]', STATUS acknowledged, false_positive, resolved or open.")
    return lines


_PLAN_KIND = {"god_class": "extract class", "large_file": "split file", "file_cycle": "break a circle",
              "long_function": "extract method", "move_method": "move method", "remove_dead_code": "remove dead code"}


def _format_plan(i: int, p: dict) -> list:
    out = [f"  {i}. {p['title']}  ({p['path']}:{p['line']}; {p.get('commits') or 0} commits in the window; "
           f"id {p['id']})"]
    for g in p.get("groups") or ():
        what = ", ".join(g["methods"][:8]) + (f" and {len(g['methods']) - 8} more" if len(g["methods"]) > 8 else "")
        out.append(f"     - {what}" + (f"  (fields: {', '.join(g['fields'][:6])})" if g.get("fields") else ""))
    if p.get("keep"):
        out.append(f"     stays: {', '.join(p['keep']['methods'][:6])}"
                   + (f" and {p['keep']['count'] - 6} more" if p["keep"]["count"] > 6 else "")
                   + (f"; set apart, they use most fields: {', '.join(p['apart'][:6])}" if p.get("apart") else ""))
    for part in p.get("parts") or ():
        used = (f"; used by {part['used_by_total']} files: {', '.join(part['used_by'][:4])}"
                if part.get("used_by_total") else "")
        out.append(f"     - {part['file']}: {', '.join(part['symbols'][:6])}"
                   + (f" and {part['count'] - 6} more" if part["count"] > 6 else "") + f" ({part['lines']} lines{used})")
    for r in (p.get("refs") or [])[:6]:
        out.append(f"     - line {r['line']}: {r['from']} -> {r['to']} ({r['relation']})")
    if p.get("refs_total", 0) > 6:
        out.append(f"     ... {p['refs_total']} references in all")
    for n, step in enumerate(p.get("steps") or (), 1):
        out.append(f"     {n}) {step}")
    c = p.get("callers") or {}
    if c.get("total"):
        out.append(f"     Callers to update ({c['total']}): "
                   + ", ".join(f"{x['label']} ({x['file']}:{x['line']})" for x in c["list"][:5])
                   + (" ..." if c["total"] > 5 else ""))
    tests = p.get("tests") or []
    if tests:
        out.append("     Tests to run: " + ", ".join(f"{t['label']} ({t['file']})" for t in tests) + ".")
    elif p.get("kind") != "remove_dead_code":
        out.append("     No test reaches it: write one before the change.")
    if p.get("check"):
        out.append(f"     Check: {p['check']}")
    return out


def _format_health_plans(head: str, d: dict) -> list:
    plans = d.get("plans") or []
    kinds = ", ".join(f"{n} {_PLAN_KIND.get(k, k)}" for k, n in (d.get("plans_kinds") or {}).items())
    lines = [f"{head}: refactoring plans, most needed first, {len(plans)} of {d.get('plans_total', 0)} candidates"
             + (f" ({kinds})" if kinds else "") + ":"]
    if not plans:
        lines.append("  No plan: no class, file, circle, long function, misplaced method or dead code calls for one.")
    for i, p in enumerate(plans, 1):
        lines += _format_plan(i, p)
    lines.append("  A plan is worked out from the graph and the syntax tree, with no model; mark='ID STATUS' on its "
                 "id holds for the finding too.")
    return lines


def _format_health_findings(head: str, d: dict) -> list:
    lines = [f"{head}: {_findings_head(d)}."]
    rule = None
    for f in d.get("list") or []:
        if f["rule"] != rule:
            rule = f["rule"]
            lines.append(f" {_rule_name(rule)} ({(d['findings'].get('by_rule') or {}).get(rule, 0)}):")
        mark = f", {f['status'].replace('_', ' ')}" if f.get("status") not in (None, "open") else ""
        lines.append(f"  [{f['severity']}] {f['path']}:{f['line']}  {f['message']}  (id {f['id']}{mark})")
    shown = len(d.get("list") or [])
    if shown < (d.get("findings") or {}).get("shown", 0):
        lines.append(f"  ... the first {shown}, by severity; a folder narrows it.")
    lines += _format_rule_checks(d)
    return lines


def _format_health(source: str, d: dict) -> str:
    """Render a `health` answer: the hotspots and how the ranking held up
    against the repository's own bug history; or the findings, as a queue
    of what to fix first or as a list."""
    head = f"health of {d.get('target')!r} in {source!r}"
    pre = []
    m = d.get("marked")
    if m:
        pre.append(f"Marked {m['id']} {m['status'].replace('_', ' ')}" + (f": {m['note']}" if m.get("note") else "")
                   + ".")
    view = d.get("view") or "hotspots"
    if view == "queue":
        return "\n".join(pre + _format_health_queue(head, d))
    if view == "plans":
        return "\n".join(pre + _format_health_plans(head, d))
    if view == "findings":
        return "\n".join(pre + _format_health_findings(head, d))
    rows = d.get("files") or []
    if not rows:
        return "\n".join(pre + [f"{head}: no code file changed in the last {d.get('days')} days."]
                         + _findings_summary(d))
    lines = pre + [f"{head}: hotspots, code both complex and changing "
             f"(score = commits in {d['days']} days x sqrt(1 + branches)), {d['files_scored']} files scored:"]
    for r in rows:
        worst = f"; most branched {r['max_function']} ({r['max_branches']})" if r.get("max_function") else ""
        reach = (f"; tests reach {r['tested']} of its {r['functions']} functions" if r.get("functions") else "")
        lines.append(f"  {r['score']:>7}  {r['path']}  {r['commits']} commits, {r['branches']} branches, "
                     f"{r['fixes']} fix commits ever{worst}{reach}")
    tf = d.get("tests_from") or {}
    if tf.get("from") == "coverage":
        how = (f"the coverage report {tf.get('report')} ({tf.get('format')}, {tf.get('files')} files"
               + (f", {tf['stale']} changed since and left out" if tf.get("stale") else "")
               + "), and the call graph for the files it does not cover")
    else:
        how = "the call graph, 4 calls deep: an inference, no test was run"
    if d.get("untested_hotspots"):
        lines.append("  No test reaches any function of: " + ", ".join(d["untested_hotspots"]) + f" (from {how}).")
    elif tf.get("from") == "coverage":
        lines.append(f"  Tests reached: from {how}.")
    c = d.get("check") or {}
    if c.get("ok"):
        lines.append(f"  Checked on this repository: scored with the history up to {c['after']} days ago, "
                     f"{c['hits']} of the top {c['top']} files had a fix commit since; of all {c['files']} files, "
                     f"{round(c['base_rate'] * 100)}% did (x{c['lift']}). The branches are today's: "
                     f"a fix since may have added some, which favours the ranking a little.")
    elif c:
        lines.append(f"  Not checked: {c.get('reason')} ({c.get('files')} files, {c.get('fixed')} with a fix "
                     f"commit in the last {c.get('after')} days).")
    return "\n".join(lines + _findings_summary(d))


def _runtime_lines(d: dict) -> list:
    r = d.get("runtime") or {}
    if not r.get("hot"):
        return []
    hot = ", ".join(f"{h['function']} {round(h['share'] * 100, 1)}%" for h in r["hot"][:5])
    untied = f"; {round(r['untied_share'] * 100)}% of it in code outside the source or not tied" \
        if r.get("untied_share") else ""
    return [f"  Runtime ({'/'.join(r.get('formats') or [])}): the most self time in {hot}{untied}."]


def _findings_summary(d: dict) -> list:
    f = d.get("findings")
    if not f or not f.get("shown"):
        return _runtime_lines(d)
    rules = ", ".join(f"{n} {_rule_name(r)}" for r, n in list((f.get("by_rule") or {}).items())[:6])
    return [f"  Findings: {f['shown']} ({f.get('in_changed', 0)} in code changed in {d.get('days')} days): {rules}. "
            "view='queue' says what to fix first."] + _runtime_lines(d)


def _format_change_risk(source: str, d: dict) -> str:
    """Render a `change_risk` answer: what changed, what leans on it from
    outside the change, what usually changes with it and is missing, the
    tests that reach it, the bug history of its files, and its size."""
    import datetime as _dt

    def day(ts):
        return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d") if ts else "?"

    files = d.get("files") or []
    head = f"change_risk in {source!r} ({d.get('what')})"
    if not files:
        return f"{head}: nothing changed."
    added = sum(f["added"] for f in files)
    deleted = sum(f["deleted"] for f in files)
    lines = [f"{head}: {len(files)} files, +{added} -{deleted} lines."]
    size = d.get("size")
    if size:
        lines.append(f"  Bigger than {size['above_lines']}% of the last {size['of']} commits by lines, "
                     f"{size['above_files']}% by files touched.")
    shown = [f"{f['path']} ({f['status']}{', from ' + f['from'] if f.get('from') else ''})" for f in files[:15]]
    lines.append("  Files: " + ", ".join(shown) + (f", and {len(files) - 15} more" if len(files) > 15 else ""))
    if not d.get("graph"):
        lines.append("  (no graph for this source: no symbols, dependents or tests)")
    else:
        syms = d.get("symbols") or []
        if syms:
            names = [f"{s['label']} ({s['file']}:{s['line']}{', new' if s['new'] else ''}"
                     f"{', deleted' if s.get('deleted') else ''})" for s in syms[:20]]
            lines.append("  Symbols changed: " + ", ".join(names) + (f", and {len(syms) - 20} more" if len(syms) > 20 else ""))
        if d.get("graph_behind"):
            lines.append("  The graph has not caught up with these files yet, so their symbols may be off: "
                         + ", ".join(d["graph_behind"]))
        if d.get("deleted_unknown"):
            lines.append("  Deleted, and already out of the graph (search for what they declared): "
                         + ", ".join(d["deleted_unknown"]))
        deps = d.get("dependents") or []
        if deps:
            lines.append(f"  Leaning on it from outside the change ({d.get('dependents_total', 0)}), check them:")
            for x in deps[:10]:
                by = ", ".join(f"{b['label']} ({b['file']}:{b['line']})" for b in x["by"][:6])
                more = f", and {x['count'] - 6} more" if x["count"] > 6 else ""
                lines.append(f"    {x['symbol']} <- {by}{more}")
        tests = d.get("tests") or []
        if tests:
            names = ", ".join(f"{t['label']} ({t['file']}, {t['depth']} calls away)" for t in tests[:10])
            more = f", and {d.get('tests_total', 0) - 10} more" if d.get("tests_total", 0) > 10 else ""
            lines.append(f"  Tests that reach the change: {names}{more}")
        elif syms:
            lines.append("  No test reaches the changed symbols through the call graph.")
    if d.get("tests_changed"):
        lines.append("  Tests edited by the change: " + ", ".join(d["tests_changed"][:10]))
    missing = d.get("missing_partners") or []
    if missing:
        lines.append("  Usually change together with files the change leaves out:")
        for m in missing:
            lines.append(f"    {m['file']} -> {m['partner']}  ({m['together']} commits together, "
                         f"{round(m['share'] * 100)}% of its commits)")
    secrets = d.get("secrets") or []
    if secrets:
        lines.append(f"  Secrets in the changed lines ({len(secrets)}; values masked; move them to the environment "
                     "or a secret store before committing): "
                     + "; ".join(f"{s['name']} at {s['path']}:{s['line']} ({s['masked']})" for s in secrets[:6]))
    cov = d.get("coverage")
    if cov:
        if cov.get("coverable"):
            lines.append(f"  Changed lines the tests run: {cov['covered']} of {cov['coverable']} "
                         f"({round(100 * cov['covered'] / cov['coverable'])}%), from {cov.get('report')}.")
        if cov.get("unknown"):
            lines.append("  No coverage for (not in the report, or changed after it): "
                         + ", ".join(cov["unknown"][:8]) + (" and more" if len(cov["unknown"]) > 8 else ""))
    bugs = d.get("bug_history") or []
    if bugs:
        lines.append("  Fix commits in the files changed (by message): "
                     + ", ".join(f"{b['file']} {b['fixes']} (latest {day(b['last'])})" for b in bugs))
    return "\n".join(lines)


def _format_search_diff(source: str, out: dict, root=None) -> str:
    """Render a `search_diff` response: base branch, the modified files, and
    the hits inside them. Lived inline in the MCP tool until `lynx
    search-diff` needed the same text."""
    modified = out.get("modified_files", [])
    lines = [
        f"search_diff in {source!r} vs base {out.get('base')!r}:",
        f"  Modified files ({len(modified)}): "
        + ", ".join(modified[:20])
        + ("..." if len(modified) > 20 else ""),
    ]
    if out.get("note"):
        lines.append(f"  Note: {out['note']}")
        return "\n".join(lines)
    hits = out.get("hits", [])
    if not hits:
        lines.append("  No matching chunks in the modified files.")
        return "\n".join(lines)
    lines.append(f"  Hits ({len(hits)}):")
    for h in hits:
        score = h.get("score")
        score_str = f"  score={score:.4f}" if isinstance(score, (int, float)) else ""
        sym = h.get("symbol_name") or ""
        sym_part = f"  {sym}" if sym and not sym.startswith("<") else ""
        lines.append(f"    • {_loc(h, root)}{sym_part}{score_str}")
    return "\n".join(lines)


def _format_node_brief(n: dict, root=None) -> str:
    """One-line summary of a graph node for tool text output."""
    return f"{n.get('label', '?')}  [{n.get('kind', '?')}] @ {_loc(n, root)}"


def _member_line(n: dict, extra: str = "") -> str:
    """`Label [kind] L12-30` plus an optional tail, for a node listed under
    its file's heading (the file is not repeated)."""
    span = _line_span(n.get("start_line") or 0, n.get("end_line") or 0)
    head = f"{n.get('label', '?')} [{n.get('kind', '?')}]"
    return " ".join(p for p in (head, span, extra) if p)


def _by_file(items, path_of) -> list:
    """[(path, [items])] in first-seen order: a list grouped under one heading
    per file instead of the same path on every line."""
    groups: dict = {}
    for it in items:
        groups.setdefault(path_of(it), []).append(it)
    return list(groups.items())


# How sure the graph is of an edge: `extracted` (both ends in one file) and
# `resolved` (one cross-file candidate) are the norm; only the rest is worth
# a word on every line.
_SURE_EDGES = frozenset({"resolved", "extracted"})


def _conf_tag(conf) -> str:
    """Only the exception is spelled out: an edge is certain unless it says so."""
    return f" ({conf})" if conf and conf not in _SURE_EDGES else ""


# Which end of an edge a one-directional operation is about: the callers of
# X are the sources of its `calls` in-edges, its callees the targets, and so on.
EDGE_FAR_END = {
    "callers": "source",
    "callees": "target",
    "subclasses": "source",
    "superclasses": "target",
    "imports": "target",
}


def _format_edge_lines(edges: list, header: str, root=None, far: str | None = None) -> str:
    """Render graph edges.

    With `far` ("source" or "target") the edges all hang off the queried
    symbol, so that end is said once and each edge is one line under the
    file of its other end. Without it (neighbors), one line per edge with
    both ends.
    """
    if not edges:
        return f"{header}\n  (no results)"
    out = [f"{header.rstrip(':')} ({len(edges)}):"]
    if far in ("source", "target"):
        near = "target" if far == "source" else "source"
        seeds = {(e.get(near) or {}).get("label") for e in edges}
        if len(seeds) == 1:
            seed = edges[0].get(near) or {}
            out[0] += f"  [{seed.get('label', '?')} @ {_loc(seed, root)}]"

        def other_path(e):
            node = e.get(far) or {}
            return _display_path(node, root) if (node.get("file") or node.get("rel_path")) else "(external)"

        for path, group in _by_file(edges, other_path):
            out.append(f"  {path}")
            for e in group:
                node = e.get(far) or {}
                bits = []
                if e.get("relation") == "inherits" and e.get("base_kind"):
                    bits.append(e["base_kind"])
                if (e.get("hop") or 1) > 1:
                    bits.append(f"level {e['hop']}")
                if e.get("relation") in ("imports", "imports_from") and e.get("module"):
                    bits.append(f"module {e['module']}")
                line = e.get("from_line")
                if line and e.get("relation") == "calls":
                    same = e.get("from_file") and e.get("from_file") == node.get("file")
                    site = e.get("from_rel_path") or to_rel_path(e.get("from_file"), root)
                    bits.append(f"call at L{line}" if same or not e.get("from_file")
                                else f"call at {site}:L{line}")
                if len(seeds) > 1:
                    bits.append(f"-> {(e.get(near) or {}).get('label', '?')}")
                tail = ", ".join(bits) + _conf_tag(e.get("confidence"))
                out.append(f"    • {_member_line(node, tail.strip())}")
        return "\n".join(out)
    for e in edges:
        src, tgt = e.get("source", {}), e.get("target", {})
        rel = e.get("relation", "?")
        kind_part = f"({e['base_kind']})" if rel == "inherits" and e.get("base_kind") else ""
        at = f" at L{e['from_line']}" if e.get("from_line") else ""
        out.append(f"  • {_format_node_brief(src, root)} --{rel}{kind_part}{at}-->"
                   f" {_format_node_brief(tgt, root)}{_conf_tag(e.get('confidence'))}")
    return "\n".join(out)


# ----------------------------------------------------------------------
# Combined-tool rendering (find_* / describe / impact / module / overview)
# ----------------------------------------------------------------------


def _code_block(text: str, indent: str = "    ") -> str:
    return "\n".join(indent + ln for ln in (text or "").rstrip("\n").splitlines())


def _definition_lines(r: dict, root=None, *, with_body: bool) -> list:
    """A definition: where it is, then its signature and doc, or its body."""
    lines = [f"  • {r.get('symbol') or '?'} [{r.get('kind', '?')}] @ {_loc(r, root)}"
             f"  ({r.get('source')})"]
    if with_body and r.get("body"):
        lines.append(_code_block(r["body"]))
        if r.get("body_cut"):
            lines.append(f"    [... {r['body_cut']} more lines: read {_loc(r, root)}]")
    else:
        if r.get("signature"):
            lines.append(f"      {r['signature']}")
        if r.get("doc"):
            lines.append(f"      ↳ {r['doc']}")
    return lines


def _format_definition_results(symbol: str, results: list, root=None) -> str:
    if not results:
        return f"No definition found for {symbol!r}."
    lines = [f"Definitions of {symbol!r} ({len(results)}):"]
    for i, r in enumerate(results):
        lines.extend(_definition_lines(r, root, with_body=(i == 0)))
    return "\n".join(lines)


def _usage_tail(r: dict) -> str:
    if r.get("edge_relation") == "calls":
        return "calls it"
    if r.get("edge_relation") == "inherits":
        return f"inherits ({r['base_kind']})" if r.get("base_kind") else "inherits"
    if r.get("edge_relation") == "attaches":
        return "attaches it"
    hits = r.get("match_lines") or []
    if hits:
        more = f" +{len(hits) - 3}" if len(hits) > 3 else ""
        return "mentions it at " + ", ".join(f"L{n}" for n in hits[:3]) + more
    return "mentions it"


def _format_usage_results(symbol: str, results: list, root=None) -> str:
    if not results:
        return f"No usages found for {symbol!r}."
    lines = [f"Usages of {symbol!r} ({len(results)}):"]
    for path, group in _by_file(results, lambda r: _display_path(r, root)):
        lines.append(f"  {path}")
        for r in group:
            node = {"label": r.get("symbol") or "?", "kind": r.get("kind") or "?",
                    "start_line": r.get("start_line"), "end_line": r.get("end_line")}
            lines.append(f"    • {_member_line(node, _usage_tail(r))}")
    return "\n".join(lines)


def _test_tail(r: dict) -> str:
    if r.get("depth"):
        return f"[d{r['depth']}]" + ("" if r["depth"] == 1 else " via the call graph")
    return "mentions it"


def _format_test_results(symbol: str, results: list, root=None) -> str:
    if not results:
        return f"No tests found for {symbol!r}."
    lines = [f"Tests for {symbol!r} ({len(results)}; [dN] = N calls away):"]
    for path, group in _by_file(results, lambda r: _display_path(r, root)):
        lines.append(f"  {path}")
        for r in group:
            node = {"label": r.get("symbol") or "?", "kind": r.get("kind") or "?",
                    "start_line": r.get("start_line"), "end_line": r.get("end_line")}
            lines.append(f"    • {_member_line(node, _test_tail(r))}")
    return "\n".join(lines)


def _describe_loc(node: dict, root=None) -> str:
    """`file:Lstart-end` for a node/result dict, tolerating missing lines."""
    return _loc(node, root)


def _edge_end_lines(edges: list, end: str, root=None) -> list:
    return [f"  • {(e.get(end) or {}).get('label', '?')}  @ {_loc(e.get(end) or {}, root)}"
            f"{_conf_tag(e.get('confidence'))}" for e in edges]


def _format_describe_symbol(symbol: str, d: dict, root=None) -> str:
    definition = d.get("definition") or []
    called_by = d.get("called_by") or []
    calls = d.get("calls") or []
    tests = d.get("tests") or []
    supers = d.get("superclasses") or []
    subs = d.get("subclasses") or []
    members = d.get("members") or []

    if not (definition or called_by or calls or tests):
        return f"No information found for {symbol!r} in this codebase."

    lines = [f"Symbol context for {symbol!r}:", ""]

    lines.append("DEFINITION:")
    if definition:
        for i, r in enumerate(definition):
            lines.extend(_definition_lines(r, root, with_body=(i == 0)))
    else:
        lines.append("  (not found)")
    more = d.get("other_definitions") or 0
    if more:
        where = ", ".join(d.get("other_definition_files") or [])
        tail = " and others" if more > len(d.get("other_definition_files") or []) else ""
        lines.append(f"  ... and {more} other definition(s) of this name: {where}{tail}. "
                     f"Pass `file` (a path fragment) to describe one of them.")

    if d.get("is_type"):
        lines.append("")
        lines.append(f"INHERITS FROM ({len(supers)}):" if supers else "INHERITS FROM: (none)")
        for e in supers:
            tgt = e.get("target") or {}
            kind = f" ({e['base_kind']})" if e.get("base_kind") else ""
            where = f"  @ {_loc(tgt, root)}" if tgt.get("file") else ""
            lines.append(f"  • {tgt.get('label', '?')}{kind}{where}")
        lines.append("")
        lines.append(f"SUBTYPES ({len(subs)}):" if subs else "SUBTYPES: (none)")
        for e in subs:
            lines.append(f"  • {(e.get('source') or {}).get('label', '?')}  "
                         f"@ {_loc(e.get('source') or {}, root)}")
        lines.append("")
        lines.append(f"MEMBERS ({len(members)}):" if members else "MEMBERS: (none)")
        for m in members:
            span = _line_span(m.get("start_line") or 0, m.get("end_line") or 0)
            sig = m.get("signature") or m.get("label", "?")
            lines.append(f"  • {sig}  {span}".rstrip())

    # called_by / calls are graph edge dicts (source/target node dicts).
    lines.append("")
    lines.append("CALLED BY:" if d.get("graph_enabled") else "CALLED BY: (enable the graph layer for call data)")
    lines.extend(_edge_end_lines(called_by, "source", root))
    if d.get("graph_enabled") and not called_by:
        lines.append("  (none)")

    lines.append("")
    lines.append("CALLS:" if d.get("graph_enabled") else "CALLS: (enable the graph layer for call data)")
    lines.extend(_edge_end_lines(calls, "target", root))
    if d.get("graph_enabled") and not calls:
        lines.append("  (none)")

    lines.append("")
    lines.append("TESTS:")
    if tests:
        for r in tests:
            lines.append(f"  • {r.get('symbol') or '?'}  @ {_loc(r, root)}"
                         + (f"  [d{r['depth']}]" if r.get("depth") else ""))
    else:
        lines.append("  (none found)")

    vendor = d.get("vendor_docs") or []
    if vendor:
        lines.append("")
        lines.append("OUTSIDE APIS IT CALLS, WITH THEIR DOCS:")
        for x in vendor[:10]:
            lines.append(f"  • {x['api']} (line {', '.join(str(n) for n in x['lines'][:3])})  "
                         f"{x['url'] or x['title']}"
                         + (f"  DEPRECATED: {x['note']}" if x["deprecated"] else "")
                         + ("  (matched by member name)" if x["how"] == "member" else ""))

    return "\n".join(lines)


def _format_impact(symbol: str, d: dict, root=None) -> str:
    callers = d.get("callers") or []
    tests = d.get("tests") or []
    if not callers and not tests:
        if not d.get("graph_enabled"):
            return (f"Impact of {symbol!r}: enable the graph layer for transitive "
                    f"callers. No tests found either.")
        return f"Impact of {symbol!r}: no callers and no tests found."

    lines = [f"Impact / blast radius of {symbol!r}:", ""]
    lines.append(
        f"REACHED BY ({len(callers)} transitive callers, [dN] = hops away):" if d.get("graph_enabled")
        else "REACHED BY: (enable the graph layer for call data)"
    )
    for c in callers:
        node = c.get("node") or {}
        lines.append(
            f"  [d{c.get('depth')}] {node.get('label', '?')}  "
            f"@ {_loc(node, root)}{_conf_tag(c.get('confidence'))}"
        )
    if d.get("graph_enabled") and not callers:
        lines.append("  (none — nothing calls it)")

    lines.append("")
    lines.append("TESTS to re-run:")
    if tests:
        for r in tests:
            lines.append(f"  • {r.get('symbol') or '?'}  @ {_loc(r, root)}"
                         + (f"  [d{r['depth']}]" if r.get("depth") else ""))
    else:
        lines.append("  (none found)")
    return "\n".join(lines)


# A visibility keyword repeated on every member says nothing the line needs.
_NOISE_PREFIXES = ("public ",)
# Past this many dependents a summary says how many more; `impact` lists them all.
_MAX_DEPENDENTS = 15


def _summary_line(s: dict, containers: set) -> str:
    """One symbol of a module summary on one line: its span, then the
    signature (the name is in it), then the doc line if any. A member listed
    under its own class drops the `Class.` prefix and is indented; a symbol
    without a signature falls back to `name [kind]`."""
    label = s.get("label", "?")
    parent, _, short = label.rpartition(".")
    nested = bool(parent) and parent in containers
    name = short if nested else label
    sig = s.get("signature") or ""
    for prefix in _NOISE_PREFIXES:
        if sig.startswith(prefix):
            sig = sig[len(prefix):]
    text = sig if sig and short in sig else (f"{name}: {sig}" if sig else f"{name} [{s.get('kind', '?')}]")
    doc = f"  ↳ {s['doc']}" if s.get("doc") else ""
    span = _line_span(s.get("start_line") or 0, s.get("end_line") or 0)
    return f"{'    ' if nested else '  '}{span:<10} {text}{doc}".rstrip()


def _format_module_summary(file: str, d: dict, root=None) -> str:
    """What a file defines, one line per symbol, then its imports and the
    files that depend on it. Kept to one line per symbol on purpose: the
    earlier layout (name and kind, then the signature that repeats the name,
    then `public` on every member) spent about 200 characters per symbol,
    9,700 for one 988-line TypeScript class, the size of reading half of it."""
    symbols = d.get("symbols") or []
    imports = d.get("imports") or []
    deps = d.get("dependent_files") or []
    if not (symbols or imports or deps):
        return f"No file matches {file!r} (or it defines nothing)."

    files = [f for f in (d.get("files") or []) if f != file]
    where = f" ({', '.join(files)})" if files else ""
    lines = [f"Module summary for {file!r}{where}:", ""]
    lines.append(f"DEFINES ({len(symbols)}):")
    containers = {s.get("label") for s in symbols}
    for s in symbols:
        lines.append(_summary_line(s, containers))
    if not symbols:
        lines.append("  (none)")

    lines.append("")
    if imports:
        names = [e.get("module") or (e.get("target") or {}).get("label") or "?" for e in imports]
        lines.append("IMPORTS: " + ", ".join(names))
    else:
        lines.append("IMPORTS: (none)" if d.get("graph_enabled") else
                     "IMPORTS: (see the file header; the graph layer lists resolved imports)")

    if d.get("graph_enabled"):
        shown = [to_rel_path(f, root) for f in deps[:_MAX_DEPENDENTS]]
        more = len(deps) - len(shown)
        listed = ", ".join(shown) + (f" and {more} more" if more > 0 else "")
        lines.append(f"DEPENDED ON BY ({len(deps)} file(s), imports and calls): "
                     f"{listed or '(none found)'}")
    else:
        lines.append("DEPENDED ON BY: (enable the graph layer for call data)")
    return "\n".join(lines)


def _format_repo_overview(d: dict) -> str:
    if d.get("error"):
        return f"repo_overview: {d['error']}"
    lines = [
        f"Repository overview — {d.get('root', '?')}  ({d.get('file_count', '?')} files):",
        "",
    ]
    langs = d.get("languages") or []
    lines.append("LANGUAGES: " + (
        ", ".join(f"{l['language']} ({l['files']})" for l in langs) or "(none detected)"
    ))
    lines.append("FRAMEWORKS: " + (", ".join(d.get("frameworks") or []) or "(none detected)"))
    lines.append("MANIFESTS: " + (", ".join(d.get("manifests") or []) or "(none)"))

    lines.append("")
    lines.append("ENTRY POINTS:")
    eps = d.get("entry_points") or []
    for e in eps:
        lines.append(f"  • {e['file']}  — {e['hint']}")
    if not eps:
        lines.append("  (none detected)")

    lines.append("")
    lines.append("COMMANDS:")
    cmds = d.get("commands") or {}
    any_cmd = False
    for label in ("build", "test", "run"):
        for c in cmds.get(label, []):
            lines.append(f"  {label}: {c}")
            any_cmd = True
    if not any_cmd:
        lines.append("  (none detected)")
    return "\n".join(lines)


def _format_similar_results(results: list, root=None) -> str:
    if not results:
        return "No similar code found."
    lines = [f"Found {len(results)} similar chunks:"]
    for r in results:
        loc = _loc(r, root)
        score = r.get('score')
        score_str = f"  score={score:.3f}" if isinstance(score, (int, float)) else ""
        lines.append(f"  • {r.get('symbol') or '?'}  @ {loc}{score_str}")
        content = r.get('content', '')
        if content:
            snippet = content[:200].replace("\n", " ")
            if len(content) > 200:
                snippet += "..."
            lines.append(f"      {snippet}")
    return "\n".join(lines)


def _format_recipe(source: str, d: dict) -> str:
    """Render a `recipe` answer: what the additions of the target's siblings
    changed, the lines that list them, the new files they added."""
    import datetime as _dt

    def day(ts):
        return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).strftime("%Y-%m-%d") if ts else "?"

    head = f"a new one like {d.get('target')!r} in {source!r}"
    if not d.get("family"):
        return (f"{head}: no siblings to learn from. Lynx looks for the names listed with it, the types sharing "
                f"its base, the symbols of its kind and name shape near it, or, for a file, the files of its "
                f"folder and name pattern, and for two or more of them added one or two at a time.")
    if not d.get("siblings"):
        return f"{head}: its siblings ({d['family']}) were not added one at a time, so they teach nothing."
    n = len(d["siblings"])
    lines = [f"{head}: learned from the {n} commits that added its siblings ({d['family']})."]
    if d.get("files"):
        lines.append("Files those additions changed (share of the additions; lines that name a sibling):")
        for f in d["files"]:
            at = f" lines {', '.join(str(x) for x in f['lines'])}" if f.get("lines") else ""
            lines.append(f"  {f['path']}  {round(f['share'] * 100)}%{at}")
    if d.get("new_files"):
        lines.append("New files they added:")
        for f in d["new_files"]:
            lines.append(f"  {f['pattern']}  {round(f['share'] * 100)}%  e.g. {f['example']}")
    lines.append("The additions:")
    for s in d["siblings"]:
        lines.append(f"  {s['commit']} {day(s['date'])} {s['name']}: {s['subject'][:120]}")
    return "\n".join(lines)


def _decision_line(d: dict) -> str:
    where = d["id"] if d.get("kind") == "file" else f"{d['path']}:{d['line']}"
    bits = [d.get("status") or "?"]
    if d.get("date"):
        bits.append(d["date"])
    if d.get("pinned"):
        bits.append("pinned")
    if d.get("state") and d["state"] != "in force":
        extra = ""
        if d["state"] == "needs review":
            extra = f": {d.get('commits_since')} commits to its code since"
        elif d["state"] == "stale":
            extra = ": " + ", ".join(d.get("missing") or []) + " gone"
        elif d["state"] == "background" and not d.get("committed", True):
            extra = ": not committed yet"
        bits.append(d["state"] + extra)
    line = f"  {where}  {d.get('title')}  ({', '.join(bits)})"
    if d.get("kind") == "file":
        line += f"\n      {d['path']}"
    text = d.get("text") or ""
    if text and text != d.get("title"):
        line += f"\n      {text[:220]}{'...' if len(text) > 220 else ''}"
    return line


def _format_why(source: str, d: dict) -> str:
    """Render a `why` answer: the decisions the repository records about a
    target, or the state of them all."""
    counts = d.get("counts") or {}
    if d.get("mode") == "overview":
        if not d.get("total"):
            where = ", ".join(d.get("folders") or []) or "docs/decisions (none yet)"
            return (f"decisions of {source!r}: none recorded. Lynx reads decision files (NNNN-title.md in {where}) "
                    f"and WHY: / DECISION: comments; `lynx decisions --add` writes one.")
        tally = ", ".join(f"{n} {k}" for k, n in sorted(counts.items(), key=lambda kv: -kv[1]))
        lines = [f"decisions of {source!r}: {d['total']} ({tally})."]
        for key, label in (("in_force", "In force, pinned first:"),
                           ("needs_review", "Need review: their code changed in many commits since:"),
                           ("stale", "Stale: a path they govern is gone:")):
            if d.get(key):
                lines.append(label)
                lines += [_decision_line(x) for x in d[key]]
        return "\n".join(lines)
    what = {"path": "governing", "symbol": "about", "words": "matching"}.get(d.get("mode"), "about")
    found = d.get("decisions") or []
    head = f"decisions {what} {d.get('target')!r} in {source!r}"
    if d.get("places"):
        head += f" (defined at {', '.join(d['places'][:3])})"
    if not found and not d.get("retired"):
        return f"{head}: none."
    lines = [f"{head}:"] + [_decision_line(x) for x in found]
    if d.get("retired"):
        lines.append("Retired (superseded, deprecated or rejected):")
        lines += [_decision_line(x) for x in d["retired"]]
    return "\n".join(lines)
