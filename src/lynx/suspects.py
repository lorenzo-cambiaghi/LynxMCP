"""Suspects: given a symptom (an error message, a stack trace, a failing
test, a function name), which recent commit most likely brought it.

Each recent commit is ranked by several signals, and the ranks are fused
(reciprocal rank fusion), so no one signal has to be right:

- the trace: the commit changed a file a stack trace names, nearer the
  line it names the better;
- the names: the commit changed a function the symptom names (git's hunk
  headers say which function a change sits in), or wrote its name;
- the words: BM25 of the symptom's words over the commit's message, paths
  and changed lines, identifiers split (`PoolTimeout` is pool and timeout);
- the graph, when there is one: how few calls separate what the commit
  changed from the functions the symptom names;
- how recent it is.

The answer says, for each suspect, which signals put it there.

`check` measures this on the repository itself, the way the SZZ studies
do: for a sample of fix commits, `git blame` on the lines a fix removed
names the commit that wrote them, the fix's message stands for the
symptom, and the rank that commit gets among the commits before the fix is
compared with the rank by recency alone.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from typing import Optional

RRF_K = 60
WINDOW_DAYS = 30
MAX_COMMITS = 300
MAX_LINES_PER_COMMIT = 3000   # a big commit is the likeliest culprit: keep its text
_DOC_ONLY = (".md", ".txt", ".rst", ".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".csv", ".lock")
CHECK_WINDOW_DAYS = 60
_STOP = {"the", "and", "for", "with", "from", "that", "this", "not", "none", "true", "false", "self", "return",
         "error", "line", "file", "traceback", "most", "recent", "call", "last", "exception", "raise", "def",
         "class", "new", "var", "let", "const", "public", "private", "static", "void", "int", "string", "null",
         "import", "fix", "fixed", "fixes", "bug", "when", "after", "before", "into", "was", "are", "has", "have"}
# The frame shapes of a stack trace, the most specific first: a line takes
# the first that fits it (a Java frame would fit the .NET one too).
_FRAMES = [
    re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+)(?:, in (?P<func>[\w<>.]+))?'),            # Python
    re.compile(r"at (?P<func>[\w.$]+)\((?P<file>\w+\.(?:java|kt|scala)):(?P<line>\d+)\)"),              # JVM
    re.compile(r"at (?P<func>[\w.<>`$]+)\([^)]*\)(?: in (?P<file>.+?):line (?P<line>\d+))?"),               # .NET
    re.compile(r"at (?:async )?(?:(?P<func>[\w.$<>]+) )?\(?(?:file://)?(?P<file>[^\s()]+\.\w+):(?P<line>\d+)"
               r"(?::\d+)?\)?"),                                                                        # JS
    re.compile(r"(?P<file>[\w./\\-]+\.(?:go|rs|py|cs|ts|js|gd|cpp|c|h)):(?P<line>\d+)"),                 # path:line
]
# A name: letters, digits and underscores, not starting with a digit, in any
# alphabet, so an Italian symptom or commit keeps "visibilità" and "più".
_NAME = re.compile(r"[^\W\d]\w*")


def _pieces(token: str) -> list:
    """`parseHTTPResponse_v2` -> parse, HTTP, Response, v, 2: a new piece at
    an underscore, between letters and digits, where lower case turns upper,
    and before the last capital of a run of capitals that a lower case letter
    follows (HTTPResponse)."""
    if token.isalpha() and (token.islower() or token.isupper() or token.istitle()):
        return [token]  # most words: one piece, no walk
    out, cur = [], ""
    for i, ch in enumerate(token):
        if ch == "_":
            out.append(cur)
            cur = ""
            continue
        if cur:
            prev, nxt = cur[-1], token[i + 1:i + 2]
            if (ch.isdigit() != prev.isdigit() or prev.islower() and ch.isupper()
                    or prev.isupper() and ch.isupper() and nxt.islower()):
                out.append(cur)
                cur = ""
        cur += ch
    out.append(cur)
    return [p for p in out if p]


def words(text: str) -> list:
    """Lower-case words of three letters or more, identifiers cut into their
    pieces, without the words every trace and commit has."""
    out = []
    for token in _NAME.findall(text or ""):
        for piece in _pieces(token):
            w = piece.lower()
            if len(w) >= 3 and not w.isdigit() and w not in _STOP:
                out.append(w)
    return out


def parse_symptom(text: str) -> dict:
    """The files, lines and functions a stack trace names, and the names a
    symptom writes (a test, a function, a type)."""
    frames = []
    for row in (text or "").splitlines():
        rx = next((r for r in _FRAMES if r.search(row)), None)
        for m in (rx.finditer(row) if rx is not None else ()):
            d = m.groupdict()
            f = (d.get("file") or "").replace("\\", "/")
            func = (d.get("func") or "").split("(")[0]
            if f or func:
                frames.append({"file": f, "line": int(d["line"]) if d.get("line") else None,
                               "func": func.rsplit(".", 1)[-1] if func else ""})
    names = {f["func"] for f in frames if f["func"] and f["func"] not in ("<module>", "<lambda>")}
    for ident in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\b", text or ""):
        tail = ident.rsplit(".", 1)[-1]
        if re.search(r"[a-z][A-Z]|_", tail) and len(tail) >= 4:  # an identifier, not an English word
            names.add(tail)
    return {"frames": frames, "names": names, "words": words(text)}


# ----------------------------------------------------------------------
# the recent commits, from one `git log -p`
# ----------------------------------------------------------------------

def load_commits(root: str, *, since: Optional[float] = None, until: Optional[str] = None,
                 max_commits: int = MAX_COMMITS) -> list:
    """Commits (newest first), each with its files, changed lines on the new
    side, hunk contexts and the text of what it changed."""
    from .history import DIFF_PREFIXES, diff_header_path
    args = ["git", "-C", root, "-c", "core.quotepath=off", "log", "--no-merges", "-p", "-U0", "--no-color",
            "--no-ext-diff", "-M", *DIFF_PREFIXES, f"-n{max_commits}", "--format=%x00%H%x00%at%x00%an%x00%s"]
    if since:
        args.append(f"--since={int(since)}")
    if until:
        args.append(until)
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    out, cur, path = [], None, None
    try:
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("\0"):
                _, h, ts, author, subject = (line.split("\0") + [""] * 5)[:5]
                if cur is not None:
                    _finish(cur)
                cur = {"hash": h, "ts": int(ts or 0), "author": author, "subject": subject, "files": {},
                       "contexts": [], "text": [], "lines": 0}
                out.append(cur)
                path = None
                continue
            if cur is None:
                continue
            if line.startswith("+++ "):
                path = diff_header_path(line[4:], "b")
                if path:
                    cur["files"].setdefault(path, [])
                continue
            if line.startswith("--- "):
                old = diff_header_path(line[4:], "a")
                if old and path is None:
                    cur["files"].setdefault(old, [])
                continue
            if line.startswith("@@"):
                m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@ ?(.*)", line)
                if m and path:
                    start, n = int(m.group(1)), int(m.group(2) or 1)
                    cur["files"][path].append((start, start + max(n, 1) - 1))
                    if m.group(3):
                        cur["contexts"].append(m.group(3))
                continue
            if line[:1] in "+-" and cur["lines"] < MAX_LINES_PER_COMMIT:
                cur["text"].append(line[1:])
                cur["lines"] += 1
    finally:
        proc.stdout.close()
        proc.wait()
    if cur is not None:
        _finish(cur)
    return out


def _finish(c: dict) -> None:
    """A commit read whole: its changed lines kept as what ranking reads of
    them, the identifiers they write and their words with how often each
    comes (up to 3, as BM25 barely tells more apart), not as text: thousands
    of commits of thousands of lines would not fit in memory."""
    body = "\n".join(c.pop("text"))
    c["idents"] = frozenset(sys.intern(x) for x in _NAME.findall(body) if len(x) >= 3)
    got = Counter(words(c["subject"] + " " + " ".join(c["files"]) + " " + " ".join(c["contexts"]) + " " + body))
    c["words"] = {sys.intern(w): min(n, 3) for w, n in got.items()}


# ----------------------------------------------------------------------
# signals and their fusion
# ----------------------------------------------------------------------

def _tail_match(trace_file: str, paths) -> list:
    """The repository paths a trace's file names: the same path, or the
    longest tail that names one path."""
    t = trace_file.lower().lstrip("./")
    bits = t.split("/")
    for k in range(len(bits), 0, -1):
        tail = "/".join(bits[-k:])
        hits = [p for p in paths if p.lower() == tail or p.lower().endswith("/" + tail)]
        if hits:
            return hits
    return []


def _trace_score(commit: dict, frames: list) -> float:
    best = 0.0
    for fr in frames:
        if not fr["file"]:
            continue
        for p in _tail_match(fr["file"], commit["files"]):
            score = 1.0
            if fr["line"]:
                gap = min((0 if a <= fr["line"] <= b else min(abs(fr["line"] - a), abs(fr["line"] - b)))
                          for a, b in commit["files"][p]) if commit["files"][p] else 999
                score += 2.0 / (1 + gap / 10)
            best = max(best, score)
    return best


def _name_score(commit: dict, names: set) -> float:
    if not names:
        return 0.0
    ctx = " ".join(commit["contexts"])
    score = 0.0
    for n in names:
        if re.search(rf"\b{re.escape(n)}\b", ctx):
            score += 2.0
        elif n in commit["idents"]:
            score += 1.0
    return score


def _ranks(scores: dict) -> dict:
    """1-based ranks of the commits with a positive score, best first."""
    order = sorted((h for h, s in scores.items() if s > 0), key=lambda h: -scores[h])
    return {h: i + 1 for i, h in enumerate(order)}


def rank(commits: list, symptom: str, *, G=None, root: Optional[str] = None, limit: int = 10) -> dict:
    """The commits most likely to have brought the symptom, with the signals
    behind each."""
    from rank_bm25 import BM25Okapi
    s = parse_symptom(symptom)
    if not commits:
        return {"symptom": s, "suspects": [], "commits": 0}
    signals: dict = {"trace": {}, "names": {}, "words": {}, "recency": {}}
    docs = [[w for w, n in c["words"].items() for _ in range(n)] for c in commits]
    bm = BM25Okapi([d or ["_"] for d in docs]) if s["words"] else None
    word_scores = bm.get_scores(s["words"]) if bm is not None else [0.0] * len(commits)
    for i, c in enumerate(commits):
        h = c["hash"]
        signals["trace"][h] = _trace_score(c, s["frames"])
        signals["names"][h] = _name_score(c, s["names"])
        # A commit of docs and data alone brought no failure in the code, however
        # many of its words it shares.
        docs_only = bool(c["files"]) and all(p.lower().endswith(_DOC_ONLY) for p in c["files"])
        signals["words"][h] = 0.0 if docs_only else float(word_scores[i])
        signals["recency"][h] = c["ts"] or 1
    if G is not None and root and s["names"]:
        signals["graph"] = _graph_scores(G, root, commits, s["names"])
    fused = defaultdict(float)
    ranks = {k: _ranks(v) for k, v in signals.items()}
    for k, r in ranks.items():
        for h, pos in r.items():
            fused[h] += 1.0 / (RRF_K + pos)
    by_hash = {c["hash"]: c for c in commits}
    order = sorted(fused, key=lambda h: (-fused[h], -by_hash[h]["ts"]))
    shared = set(s["words"])
    out = []
    for h in order[:limit]:
        c = by_hash[h]
        why = []
        if signals["trace"][h] > 0:
            hit = [p for fr in s["frames"] if fr["file"] for p in _tail_match(fr["file"], c["files"])]
            why.append("changed " + ", ".join(sorted(set(hit))[:3]) + " in the trace")
        if signals["names"][h] > 0:
            why.append("touched " + ", ".join(sorted(n for n in s["names"]
                                                      if n in c["idents"] or re.search(rf"\b{re.escape(n)}\b",
                                                                                       " ".join(c["contexts"])))[:4]))
        if signals["words"][h] > 0:
            common = [w for w, _ in Counter(w for w in docs[commits.index(c)] if w in shared).most_common(5)]
            if common:
                why.append("shares the words " + ", ".join(common))
        if signals.get("graph", {}).get(h):
            why.append(f"{int(round(1 / signals['graph'][h])) - 1} calls from a function the symptom names")
        out.append({"commit": h[:10], "date": c["ts"], "author": c["author"], "subject": c["subject"],
                    "files": len(c["files"]), "score": round(fused[h], 4), "why": why or ["recent"]})
    return {"symptom": {"frames": s["frames"][:10], "names": sorted(s["names"])[:20], "words": s["words"][:30]},
            "suspects": out, "commits": len(commits), "signals": sorted(k for k in signals if signals[k])}


def _graph_scores(G, root: str, commits: list, names: set) -> dict:
    """1 / (1 + calls between) from the functions the symptom names to the
    functions each commit changed, within 3 calls either way."""
    root = os.path.normpath(os.path.abspath(root))
    by_file = defaultdict(list)
    starts = set()
    for n, d in G.nodes(data=True):
        if d.get("kind") != "function" or not d.get("file"):
            continue
        try:
            rel = os.path.relpath(d["file"], root).replace("\\", "/")
        except ValueError:
            continue
        by_file[rel].append((d.get("start_line") or 0, d.get("end_line") or 0, n))
        if (d.get("label") or "").rsplit(".", 1)[-1] in names:
            starts.add(n)
    if not starts:
        return {}
    dist = {n: 0 for n in starts}
    frontier = list(starts)
    for step in range(1, 4):
        nxt = []
        for n in frontier:
            for m in list(G.successors(n)) + list(G.predecessors(n)):
                if m not in dist:
                    dist[m] = step
                    nxt.append(m)
        frontier = nxt
    out = {}
    for c in commits:
        best = None
        for p, ranges in c["files"].items():
            for s, e, n in by_file.get(p, ()):
                if n in dist and any(a <= e and s <= b for a, b in ranges):
                    best = dist[n] if best is None else min(best, dist[n])
        if best is not None:
            out[c["hash"]] = 1.0 / (1 + best)
    return out


def suspects(root: str, symptom: str, *, days: int = WINDOW_DAYS, G=None, limit: int = 10) -> dict:
    commits = load_commits(root, since=time.time() - days * 86400)
    out = rank(commits, symptom, G=G, root=root, limit=limit)
    out["days"] = days
    return out


# ----------------------------------------------------------------------
# the check: known regressions of this repository
# ----------------------------------------------------------------------

def _blamed(root: str, fix: dict) -> Optional[str]:
    """The commit that wrote most of the lines a fix removed (SZZ)."""
    from .history import DIFF_PREFIXES, diff_header_path
    got = subprocess.run(["git", "-C", root, "-c", "core.quotepath=off", "show", "--no-color", "--no-ext-diff", "-U0",
                          *DIFF_PREFIXES, "--format=", fix["hash"]],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    old, path = [], None
    for line in got.stdout.splitlines():
        if line.startswith("--- "):
            path = diff_header_path(line[4:], "a")
        elif line.startswith("@@") and path:
            m = re.match(r"@@ -(\d+)(?:,(\d+))?", line)
            if m and (m.group(2) or "1") != "0":
                a, n = int(m.group(1)), int(m.group(2) or 1)
                old.append((path, a, a + n - 1))
    votes: Counter = Counter()
    for path, a, b in old[:20]:
        got = subprocess.run(["git", "-C", root, "blame", "-l", "-s", "-L", f"{a},{b}", f"{fix['hash']}^", "--",
                              path], capture_output=True, text=True, errors="replace")
        for line in got.stdout.splitlines():
            h = line.split(" ", 1)[0].lstrip("^")
            if len(h) >= 40:
                votes[h] += 1
    return votes.most_common(1)[0][0] if votes else None


def check(root: str, *, sample: int = 30, window_days: int = CHECK_WINDOW_DAYS, max_commits: int = 3000,
          commit_language: str = "en") -> dict:
    """Rank the commit that wrote the lines each sampled fix removed, among
    the commits of the window before the fix, by the fused signals and by
    recency alone. The graph is today's, so it is left out."""
    from .history import fix_pattern
    fix_rule = fix_pattern(commit_language)
    every = load_commits(root, max_commits=max_commits)
    by_hash = {c["hash"]: i for i, c in enumerate(every)}
    fixes = [c for c in every if fix_rule.search(c["subject"])]
    cases = []
    for fix in fixes:
        if len(cases) >= sample:
            break
        culprit = _blamed(root, fix)
        if not culprit or culprit not in by_hash:
            continue
        i = by_hash[fix["hash"]]
        before = [c for c in every[i + 1:] if fix["ts"] - c["ts"] <= window_days * 86400]
        if culprit not in {c["hash"] for c in before} or len(before) < 3:
            continue
        symptom = fix_rule.sub(" ", fix["subject"])
        ranked = rank(before, symptom, limit=len(before))["suspects"]
        pos = next((k + 1 for k, s in enumerate(ranked) if culprit.startswith(s["commit"])), len(before))
        recency = next(k + 1 for k, c in enumerate(before) if c["hash"] == culprit)
        cases.append({"fix": fix["hash"][:10], "culprit": culprit[:10], "candidates": len(before), "rank": pos,
                      "recency_rank": recency})
    if not cases:
        return {"ok": False, "reason": "no fix commit whose removed lines blame a commit of the window before it",
                "fixes_seen": len(fixes)}

    def stats(key):
        r = [c[key] for c in cases]
        return {"hit1": round(sum(x <= 1 for x in r) / len(r), 2), "hit5": round(sum(x <= 5 for x in r) / len(r), 2),
                "mrr": round(sum(1 / x for x in r) / len(r), 2)}

    return {"ok": True, "cases": len(cases), "fixes_seen": len(fixes), "window_days": window_days,
            "median_candidates": sorted(c["candidates"] for c in cases)[len(cases) // 2],
            "fused": stats("rank"), "recency": stats("recency_rank"), "examples": cases[:8]}


def render(d: dict) -> str:
    import datetime as _dt
    s = d["symptom"]
    lines = [f"Suspects among the {d['commits']} commits of the last {d.get('days', WINDOW_DAYS)} days, by "
             + ", ".join(d.get("signals") or ["recency"]) + " (ranks fused):"]
    if s["frames"]:
        lines.append("  trace: " + "; ".join(f"{f['file'] or '?'}:{f['line'] or '?'}"
                                             + (f" {f['func']}" if f["func"] else "") for f in s["frames"][:5]))
    for i, x in enumerate(d["suspects"], 1):
        day = _dt.datetime.fromtimestamp(x["date"], _dt.timezone.utc).strftime("%Y-%m-%d")
        lines.append(f"  {i}. {x['commit']} {day} {x['author']}: {x['subject'][:90]}")
        lines.append(f"     {'; '.join(x['why'])}")
    if not d["suspects"]:
        lines.append("  No commit in the window.")
    return "\n".join(lines)


def render_check(c: dict) -> str:
    if not c.get("ok"):
        return f"Not checked: {c.get('reason')} ({c.get('fixes_seen', 0)} fix commits seen)."
    f, r = c["fused"], c["recency"]
    verdict = "better than" if f["mrr"] > r["mrr"] else "no better than"
    return (f"Checked on {c['cases']} fix commits of this repository (of {c['fixes_seen']}): the commit that wrote the "
            f"lines each fix removed (git blame), among a median of {c['median_candidates']} commits of the "
            f"{c['window_days']} days before the fix, with the fix's message as the symptom. Fused signals: first "
            f"{round(f['hit1'] * 100)}% of the time, top 5 {round(f['hit5'] * 100)}%, MRR {f['mrr']}. By recency "
            f"alone: first {round(r['hit1'] * 100)}%, top 5 {round(r['hit5'] * 100)}%, MRR {r['mrr']}. The ranking "
            f"is {verdict} recency here.")
