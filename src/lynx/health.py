"""Where the code is hardest to change safely: the hotspots, files that are
both complex and changing.

Complexity comes from the graph: each function's branches (where its path
forks, counted from the syntax tree, graph/extractor.py), summed per file,
with the most branched function and the longest one. Change comes from git:
commits in a window of days and fix commits (lynx/history.py). A file's
score is

    commits in the window x sqrt(1 + its branches)

complex code that nobody touches costs little, and simple code that changes
often is cheap to change; the product finds the code where both meet, as
Adam Tornhill's hotspots do. Tests, docs and data are left out.

The ranking is then checked on the repository itself: scored again with
only the history before a cut-off date, how many of its top files had a fix
commit after that date, against the share of all files that had one. The
answer says how much the ranking is worth on this code, instead of claiming
it. (The complexity used for the check is today's: a small leak, said so.)

The findings (lynx/findings.py) come as a queue of what to fix first, each
with its first step, its gain and the tests that reach it, and each rule is
checked the same way: the share of its files with a fix commit, against all
files and against as many of the largest files, so a rule that does no
better than size says so.
"""
from __future__ import annotations

import math
import os
import time
from collections import Counter

from .file_kinds import SECONDARY_SUFFIXES, is_test_path

CHECK_DAYS = 90
CHECK_TOP = 20


def file_metrics(G, root: str, reached: set | None = None) -> dict:
    """Per code file of the graph (path relative to `root`): functions, the
    sum of their branches, the most branched one, the longest one, lines,
    and, given the functions tests reach (lynx/test_reach.py), how many of
    its own they reach."""
    root = os.path.normpath(os.path.abspath(str(root)))
    out: dict = {}
    for nid, d in G.nodes(data=True):
        f = d.get("file")
        if not f or d.get("kind") not in ("function", "file"):
            continue
        try:
            rel = os.path.relpath(f, root).replace("\\", "/")
        except ValueError:
            continue
        if rel.startswith("..") or is_test_path(rel) or rel.lower().endswith(SECONDARY_SUFFIXES):
            continue
        m = out.setdefault(rel, {"functions": 0, "branches": 0, "max_branches": 0, "max_function": None,
                                 "longest": 0, "longest_function": None, "lines": 0, "tested": 0})
        if d.get("kind") == "file":
            m["lines"] = int(d.get("end_line") or 0)
            continue
        b = int(d.get("branches") or 0)
        n = (d.get("end_line") or 0) - (d.get("start_line") or 0) + 1
        m["functions"] += 1
        m["branches"] += b
        if reached is not None and nid in reached:
            m["tested"] += 1
        if b > m["max_branches"]:
            m["max_branches"], m["max_function"] = b, d.get("label")
        if n > m["longest"]:
            m["longest"], m["longest_function"] = n, d.get("label")
    return out


def _score(commits: int, branches: int) -> float:
    return commits * math.sqrt(1 + branches)


def hotspots(G, root: str, history, *, target: str = "", days: int = 180, limit: int = 20,
             now: float | None = None, reached: set | None = None, tests_from: dict | None = None,
             index: dict | None = None) -> dict:
    """The files of `target` (a folder of the source, '' for all) ranked by
    score, and the check of the ranking against the bug history."""
    from .test_reach import reached_by_tests
    now = now or time.time()
    metrics = file_metrics(G, root, reached if reached is not None else reached_by_tests(G, root))
    t = (target or "").replace("\\", "/").strip("/")
    if t and t != ".":
        metrics = {p: m for p, m in metrics.items() if p == t or p.startswith(t + "/")}
    index = index if index is not None else history.commit_index(days=days, now=now)
    commits = index["commits"]
    since = now - days * 86400
    rows = []
    for p, m in metrics.items():
        ids = index["files"].get(p, ())
        recent = sum(1 for c in ids if commits[c][0] >= since)
        fixes = sum(1 for c in ids if commits[c][2])
        if not recent:
            continue
        rows.append({"path": p, "score": round(_score(recent, m["branches"]), 1), "commits": recent,
                     "fixes": fixes, **m})
    rows.sort(key=lambda r: (-r["score"], r["path"]))
    for r in rows:
        r["untested"] = bool(r["functions"]) and not r["tested"]
    return {"target": t or ".", "days": days, "files_scored": len(rows), "files": rows[:limit],
            "untested_hotspots": [r["path"] for r in rows[:limit] if r["untested"]],
            "tests_from": tests_from or {"from": "graph"},
            "check": check(metrics, index, days=days, now=now)}


def check(metrics: dict, index: dict, *, days: int = 180, now: float | None = None,
          after: int = CHECK_DAYS, top: int = CHECK_TOP) -> dict:
    """Score the files with the history up to `after` days ago, then count
    how many of the `top` had a fix commit since, against all files."""
    now = now or time.time()
    cut = now - after * 86400
    start = cut - days * 86400
    commits = index["commits"]
    scored, fixed = [], {}
    for p, m in metrics.items():
        ids = index["files"].get(p, ())
        before = sum(1 for c in ids if start <= commits[c][0] < cut)
        existed = any(commits[c][0] < cut for c in ids)
        if not existed:
            continue  # a file born after the cut-off had no score to earn
        fixed[p] = any(commits[c][2] and commits[c][0] >= cut for c in ids)
        if before:
            scored.append((_score(before, m["branches"]), p))
    files = len(fixed)
    with_fix = sum(fixed.values())
    if files < 30 or with_fix < 5 or len(scored) < top:
        return {"ok": False, "after": after, "files": files, "fixed": with_fix,
                "reason": "not enough history to check the ranking"}
    scored.sort(key=lambda s: (-s[0], s[1]))
    hits = sum(1 for _, p in scored[:top] if fixed[p])
    base = with_fix / files
    return {"ok": True, "after": after, "top": top, "hits": hits, "files": files, "fixed": with_fix,
            "hit_rate": round(hits / top, 2), "base_rate": round(base, 2),
            "lift": round((hits / top) / base, 1) if base else None}


# ----------------------------------------------------------------------
# findings (lynx/findings.py): what to fix first, and what each rule is worth
# ----------------------------------------------------------------------

VIEWS = ("hotspots", "queue", "findings", "plans")
QUEUE_NOW, QUEUE_NEXT, QUEUE_LATER = 10, 15, 5
CHECK_MIN_FILES = 5


def _recent(index: dict, days: int, now: float) -> dict:
    """path -> (commits in the window, fix commits in the window)."""
    since = now - days * 86400
    commits = index["commits"]
    out = {}
    for p, ids in index["files"].items():
        recent = [c for c in ids if commits[c][0] >= since]
        out[p] = (len(recent), sum(1 for c in recent if commits[c][2]))
    return out


def _ranked(f: dict, status: str, recent: dict, reached: set) -> dict:
    """A finding with what ranks it: the commits and fix commits of its
    file in the window, whether a test reaches it, and its priority,
    severity x sqrt(1 + commits), half again when no test reaches it."""
    from .findings import SEVERITY
    commits, fixes = recent.get(f["path"], (0, 0))
    untested = f.get("node") is not None and f["node"] not in reached
    return {**f, "status": status, "commits": commits, "fixes": fixes, "untested": untested,
            "priority": round(SEVERITY[f["severity"]] * math.sqrt(1 + commits) * (1.5 if untested else 1), 2)}


def fix_first(found: list, recent: dict, reached: set, marks: dict, runtime: dict | None = None) -> dict:
    """The findings as a queue. Now: high or medium in code that changed in
    the window; next: the rest of the code that changed; later: code nobody
    touched (cheap to leave), and what a person acknowledged. A finding
    marked false positive is left out; one marked resolved that is still
    found comes back. Within a bucket, by severity x sqrt(1 + commits),
    half again when no test reaches it."""
    from .findings import SEVERITY
    now_, next_, later = [], [], []
    for f in found:
        status = (marks.get(f["id"]) or {}).get("status", "open")
        if status == "false_positive":
            continue
        item = _ranked(f, status, recent, reached)
        if runtime:
            # A finding in code that takes time at runtime (an imported profile,
            # lynx/runtime.py) comes before the same finding in code that never runs.
            from .runtime import share_of
            share = share_of(runtime, f["path"], f.get("symbol") or "")
            if share:
                item["runtime_share"] = round(share, 3)
                item["priority"] = round(item["priority"] * (1 + 4 * share), 2)
        commits = item["commits"]
        if status == "acknowledged" or not commits:
            later.append(item)
        elif SEVERITY[f["severity"]] >= 2:
            now_.append(item)
        else:
            next_.append(item)
    for bucket in (now_, next_, later):
        bucket.sort(key=lambda i: (-i["priority"], i["path"], i["line"]))
    # what does not fit in now waits in next
    next_ = sorted(now_[QUEUE_NOW:] + next_, key=lambda i: (-i["priority"], i["path"], i["line"]))
    return {"now": now_[:QUEUE_NOW], "next": next_[:QUEUE_NEXT], "next_total": len(next_),
            "later": later[:QUEUE_LATER], "later_total": len(later)}


def rule_checks(found: list, sizes: dict, recent: dict, days: int) -> list:
    """Each rule on this repository: the share of its files with a fix
    commit in the window, against all files and against the same number of
    the largest files. Today's code against past fixes: a leak, said so."""
    files = list(sizes)
    if not files:
        return []
    fixed = {p: recent.get(p, (0, 0))[1] > 0 for p in files}
    total_fixed = sum(fixed.values())
    if total_fixed < CHECK_MIN_FILES:
        return []
    base = total_fixed / len(files)
    by_size = sorted(files, key=lambda p: (-sizes[p], p))
    by_rule: dict = {}
    for f in found:
        by_rule.setdefault(f["rule"], set()).add(f["path"])
    out = []
    for rule, paths in sorted(by_rule.items()):
        n = len(paths)
        if n < CHECK_MIN_FILES:
            continue
        rate = sum(fixed.get(p, False) for p in paths) / n
        size_rate = sum(fixed[p] for p in by_size[:n]) / n
        out.append({"rule": rule, "files": n, "lift": round(rate / base, 1), "size_lift": round(size_rate / base, 1),
                    "beats_size": rate > size_rate})
    return out


def _dead(dead_code, target):
    """The dead code a plan removes, read with the graph not held: it reads
    every file of the source (tens of seconds on a large one), and holds the
    graph itself only for the part that reads it."""
    if dead_code is None:
        return None
    try:
        return dead_code("" if target == "." else target)
    except Exception:  # no word on dead code is no reason to give no plan
        return None


def _other_plans(G, root, gv, ctx, dead) -> list:
    """The plans no finding brings: methods that belong to another class,
    and dead code."""
    from . import refactor_plans as rp
    return rp.move_methods(G, root, gv, ctx) + rp.remove_dead(dead)


def _plans(hold, root, gv, found, marks, recent, reached, dead_code, target, limit) -> dict:
    """The refactoring plans (lynx/refactor_plans.py) of the findings that
    call for a change of structure, the methods that belong to another
    class and the dead code, most needed first. A finding marked false
    positive has no plan; one acknowledged comes last."""
    from . import refactor_plans as rp
    dead = _dead(dead_code, target)
    with hold() as G:
        ctx = rp.context(G, root, gv)
        candidates = [f for f in found if f["rule"] in rp.PLAN_RULES] + _other_plans(G, root, gv, ctx, dead)
        ranked = []
        for f in candidates:
            status = (marks.get(f["id"]) or {}).get("status", "open")
            if status == "false_positive":
                continue
            item = _ranked(f, status, recent, reached)
            if status == "acknowledged":
                item["priority"] = round(item["priority"] / 4, 2)
            ranked.append(item)
        ranked.sort(key=lambda f: (-f["priority"], f["path"], f["line"]))
        plans = rp.build(G, root, gv, ranked, limit=max(1, limit // 2), ctx=ctx)
    return {"plans": plans, "plans_total": len(ranked),
            "plans_kinds": dict(Counter(f.get("kind") or f["rule"] for f in ranked).most_common())}


def report(hold, root: str, history, store, *, target: str = "", days: int = 180, limit: int = 20,
           view: str = "hotspots", mark: str | None = None, tested=None, now: float | None = None,
           dead_code=None, runtime: dict | None = None) -> dict:
    """health with its findings. `hold()` gives a context that yields the
    graph held still (the server's lock, or the graph itself); `tested(G)`
    gives (functions the tests reach, where that comes from);
    `dead_code(target)` the dead code a plan removes (view 'plans')."""
    from . import findings as fd
    from .test_reach import reached_by_tests, tests_reaching
    if view not in VIEWS:
        raise ValueError(f"view must be one of {', '.join(VIEWS)}")
    now = now or time.time()
    index = history.commit_index(days=days, now=now)
    with hold() as G:
        reached, how = tested(G) if tested else (reached_by_tests(G, root), {"from": "graph"})
        out = hotspots(G, root, history, target=target, days=days, limit=limit, now=now, reached=reached,
                       tests_from=how, index=index)
        gv = fd.graph_view(G, root, target)
    facts, scanned = fd.scan(gv, store)
    found = fd.detect(gv, facts)
    marks = store.marks()
    if mark:
        fid, status, note = fd.parse_mark(mark)
        hit = next((f for f in found if f["id"] == fid), None)
        if hit is None and fid not in marks:
            from . import refactor_plans as rp
            with hold() as G:
                hit = next((f for f in rp.move_methods(G, root, gv, rp.context(G, root, gv)) if f["id"] == fid), None)
            if hit is None:  # the dead code last: it reads every file
                hit = next((f for f in rp.remove_dead(_dead(dead_code, out["target"])) if f["id"] == fid), None)
            if hit is None:
                raise ValueError(f"no finding or plan {fid} in {out['target']!r}: health(view='findings') and "
                                 "view='plans' list their ids")
        store.mark(fid, status, note, hit)
        marks = store.marks()
        out["marked"] = {"id": fid, "status": status, "note": note}
    recent = _recent(index, days, now)
    hidden = Counter((marks.get(f["id"]) or {}).get("status") for f in found)
    shown = [f for f in found if (marks.get(f["id"]) or {}).get("status") != "false_positive"]
    out["view"] = view
    if runtime:
        from .runtime import summary as runtime_summary
        out["runtime"] = runtime_summary(runtime, limit=5)
    out["findings"] = {"total": len(found), "shown": len(shown), "scan": scanned,
                       "by_rule": dict(Counter(f["rule"] for f in shown).most_common()),
                       "in_changed": sum(1 for f in shown if recent.get(f["path"], (0, 0))[0]),
                       "marked": {k: v for k, v in hidden.items() if k}}
    if view == "queue":
        q = fix_first(found, recent, reached, marks, runtime)
        with hold() as G:
            for item in q["now"] + q["next"] + q["later"]:
                if item.get("node") is not None:
                    item["tests"] = tests_reaching(G, [item["node"]], root)
        out["queue"] = q
    elif view == "findings":
        order = sorted(shown, key=lambda f: (-fd.SEVERITY[f["severity"]], f["rule"], f["path"], f["line"]))
        out["list"] = [{**f, "status": (marks.get(f["id"]) or {}).get("status", "open")}
                       for f in order[:max(limit, 50)]]
    elif view == "plans":
        out.update(_plans(hold, root, gv, found, marks, recent, reached, dead_code, out["target"], limit))
    if view in ("queue", "findings"):
        out["rule_checks"] = rule_checks(shown, {p: fx.get("lines") or 0 for p, fx in facts.items()}, recent, days)
    return out


def step_and_gain(f: dict) -> tuple:
    """The first step and the gain of a finding, in words."""
    from .findings import RULES, alternative
    _name, step, gain = RULES[f["rule"]]
    return step.format(sym=f.get("symbol") or f["path"], alt=alternative(f.get("token") or "")), gain
