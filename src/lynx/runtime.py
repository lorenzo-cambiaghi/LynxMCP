"""Runtime evidence: where the time goes when the code runs, imported from
the profiles and timings a team already produces, tied to the functions
of the graph.

Profiles: speedscope JSON (what `dotnet-trace convert --format Speedscope`
and many profilers write), collapsed stacks (`a;b;c 42`, the flame graph
format of perf, py-spy and others), V8's `.cpuprofile` (Chrome, Node) and
Python's `pstats` (cProfile). Each gives, per function, its self time (in
the function itself) and its total time (with what it calls). Timings:
JUnit XML (most test runners: a test's seconds) and BenchmarkDotNet's
reports (a benchmark's mean).

A profile's function is tied to a function of the graph by its file and
line when the profile has them (the function whose lines hold that line),
else by its name when one function of the source has it. What cannot be
tied is counted and named, not guessed.

The evidence is kept beside the index (`runtime.json`); health then lists
the functions with the most self time, and a finding in a function that
takes time ranks higher in the queue and says how much.
"""
from __future__ import annotations

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Optional

FORMATS = ("speedscope", "collapsed", "cpuprofile", "pstats", "junit", "benchmarkdotnet")


def store_for(storage_dir) -> Path:
    return Path(storage_dir) / "runtime.json"


# ----------------------------------------------------------------------
# reading: frames are (name, file or None, line or None)
# ----------------------------------------------------------------------

def _is_pstats(path: Path) -> bool:
    """cProfile's dump: a marshalled dict of (file, line, function) tuples."""
    import marshal
    try:
        data = marshal.loads(path.read_bytes())
    except (ValueError, EOFError, TypeError, OSError):
        return False
    return isinstance(data, dict) and all(isinstance(k, tuple) and len(k) == 3 for k in list(data)[:5])


def detect(path: str) -> Optional[str]:
    p = Path(path)
    if p.suffix.lower() in (".prof", ".pstats", ".cprof") and _is_pstats(p):
        return "pstats"
    data = p.read_bytes()[:200000]
    if b"\x00" in data[:4096]:  # binary: cProfile's dump, or nothing Lynx reads
        return "pstats" if _is_pstats(p) else None
    text = data.decode("utf-8", "replace").replace("\r\n", "\n")  # a file written on Windows too
    head = text.lstrip()[:4000]
    if head.startswith("{") or head.startswith("["):
        if "speedscope" in head or '"shared"' in text and '"profiles"' in text:
            return "speedscope"
        if '"nodes"' in text and '"callFrame"' in text:
            return "cpuprofile"
        if '"Benchmarks"' in text:
            return "benchmarkdotnet"
        return "pstats" if _is_pstats(p) else None
    if head.startswith("<") and re.search(r"<testsuites?\b|<testcase\b", head):
        return "junit"
    if p.suffix.lower() == ".csv" and re.search(r"^.*\bMethod\b.*\bMean\b", head, re.M):
        return "benchmarkdotnet"
    # Collapsed stacks: every line frames and a count, and stacks deeper than
    # one frame among them (a log line ending in a number has no `;`).
    lines = [ln for ln in head.splitlines() if ln.strip()][:20]
    if lines and all(_COLLAPSED_LINE.match(ln) for ln in lines) \
            and any(";" in ln.rsplit(" ", 1)[0] for ln in lines):
        return "collapsed"
    return None


_COLLAPSED_LINE = re.compile(r"^\S.* \d+(?:\.\d+)?$")


_NAME_AT = re.compile(r"^(?P<name>.+?)\s*\((?P<file>[^()]+?):(?P<line>\d+)(?::\d+)?\)$")


def _frame(name: str, file: Optional[str] = None, line: Optional[int] = None) -> tuple:
    if file is None:
        m = _NAME_AT.match(name.strip())
        if m:
            return m.group("name").strip(), m.group("file"), int(m.group("line"))
    return name.strip(), file or None, line


def read_collapsed(text: str) -> dict:
    """Self and total weight per frame from `a;b;c 42` lines."""
    out = defaultdict(lambda: [0.0, 0.0])
    for line in text.splitlines():
        stack, _, n = line.rstrip().rpartition(" ")
        try:
            w = float(n)
        except ValueError:
            continue
        frames = [_frame(f) for f in stack.split(";") if f]
        if not frames:
            continue
        out[frames[-1]][0] += w
        for f in set(frames):
            out[f][1] += w
    return {"unit": "samples", "frames": dict(out)}


def read_speedscope(text: str) -> dict:
    d = json.loads(text)
    frames = [_frame(f.get("name") or "?", f.get("file"), f.get("line")) for f in d["shared"]["frames"]]
    out = defaultdict(lambda: [0.0, 0.0])
    unit = "samples"
    for prof in d.get("profiles") or ():
        unit = prof.get("unit") or unit
        if prof.get("type") == "sampled":
            for stack, w in zip(prof.get("samples") or (), prof.get("weights") or ()):
                if not stack:
                    continue
                out[frames[stack[-1]]][0] += w
                for i in set(stack):
                    out[frames[i]][1] += w
        elif prof.get("type") == "evented":
            open_at, stack, last = {}, [], None
            for ev in prof.get("events") or ():
                at, fr = ev["at"], ev["frame"]
                if stack and last is not None:
                    out[frames[stack[-1]]][0] += at - last
                last = at
                if ev["type"] == "O":
                    stack.append(fr)
                    open_at.setdefault(fr, []).append(at)
                elif ev["type"] == "C" and stack:
                    stack.pop()
                    starts = open_at.get(fr)
                    start = starts.pop() if starts else at  # a close without its open: no time
                    if fr not in stack:  # a recursion counts once
                        out[frames[fr]][1] += at - start
    return {"unit": unit, "frames": dict(out)}


def read_cpuprofile(text: str) -> dict:
    d = json.loads(text)
    nodes = {n["id"]: n for n in d["nodes"]}
    parent = {}
    for n in d["nodes"]:
        for c in n.get("children") or ():
            parent[c] = n["id"]

    def frame(nid):
        cf = nodes[nid]["callFrame"]
        url = cf.get("url") or None
        return _frame(cf.get("functionName") or "(anonymous)", url, (cf.get("lineNumber", -1) + 1) or None)

    out = defaultdict(lambda: [0.0, 0.0])
    samples, deltas = d.get("samples") or [], d.get("timeDeltas") or []
    if samples:
        # A sample owns the time until the next one; the last, until the
        # profile's end. A negative delta (clock jitter) is no time.
        last = None
        if d.get("endTime") is not None and d.get("startTime") is not None and len(deltas) >= len(samples):
            last = d["endTime"] - (d["startTime"] + sum(deltas[:len(samples)]))
        for i, nid in enumerate(samples):
            w = max(0.0, (deltas[i + 1] if i + 1 < len(deltas) else (last or 0))) / 1000.0
            out[frame(nid)][0] += w
            seen, k = set(), nid
            while k is not None:
                f = frame(k)
                if f not in seen:
                    out[f][1] += w
                    seen.add(f)
                k = parent.get(k)
        return {"unit": "milliseconds", "frames": dict(out)}
    for nid, n in nodes.items():
        out[frame(nid)][0] += n.get("hitCount", 0)
    return {"unit": "samples", "frames": dict(out)}


def read_pstats(path: str) -> dict:
    import pstats
    out = {}
    for (file, line, func), (_cc, _nc, tt, ct, _callers) in pstats.Stats(path).stats.items():
        if file in ("~", "") or func.startswith("<"):
            continue
        out[(func, file, line)] = [tt * 1000.0, ct * 1000.0]
    return {"unit": "milliseconds", "frames": out}


def read_junit(text: str) -> dict:
    root = ET.fromstring(text)
    tests = {}
    for tc in root.iter("testcase"):
        try:
            t = float(tc.get("time") or 0)
        except ValueError:
            continue
        name = tc.get("name") or ""
        cls = tc.get("classname") or ""
        tests[f"{cls}.{name}" if cls else name] = tests.get(f"{cls}.{name}" if cls else name, 0.0) + t
    return {"unit": "seconds", "tests": tests}


_UNITS = {"ns": 1.0, "us": 1e3, "μs": 1e3, "µs": 1e3, "ms": 1e6, "s": 1e9}


def _ns(value) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    m = re.match(r"\s*([\d.,]+)\s*(ns|us|μs|µs|ms|s)\s*$", str(value))
    if not m:
        return None
    return float(m.group(1).replace(",", "")) * _UNITS[m.group(2)]


def read_benchmarkdotnet(path: str, text: str) -> dict:
    benches = {}
    if text.lstrip().startswith("{"):
        for b in json.loads(text).get("Benchmarks") or ():
            mean = _ns((b.get("Statistics") or {}).get("Mean"))
            if mean is not None:
                benches[f"{b.get('Type', '')}.{b.get('Method', '')}".strip(".")] = mean
    else:
        import csv
        import io
        for row in csv.DictReader(io.StringIO(text)):
            mean = _ns(row.get("Mean"))
            if mean is not None and row.get("Method"):
                key = f"{row.get('Type', '')}.{row['Method']}".strip(".")
                benches[key] = mean
    return {"unit": "nanoseconds", "benchmarks": benches}


def read(path: str) -> tuple:
    fmt = detect(path)
    if fmt is None:
        raise ValueError(f"{path}: not a profile or timing report Lynx reads ({', '.join(FORMATS)})")
    if fmt == "pstats":
        return fmt, read_pstats(path)
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    if fmt == "benchmarkdotnet":
        return fmt, read_benchmarkdotnet(path, text)
    return fmt, {"speedscope": read_speedscope, "collapsed": read_collapsed, "cpuprofile": read_cpuprofile,
                 "junit": read_junit}[fmt](text)


# ----------------------------------------------------------------------
# tying frames to the graph's functions
# ----------------------------------------------------------------------

class Functions:
    """The graph's functions, by file and by name."""

    def __init__(self, G, root: str):
        root = os.path.normpath(os.path.abspath(str(root)))
        self.root = root
        self.by_file = defaultdict(list)
        self.by_name = defaultdict(list)
        self.rels = set()
        self.paths: dict = {}
        for n, d in G.nodes(data=True):
            if d.get("kind") != "function" or not d.get("file"):
                continue
            try:
                rel = os.path.relpath(d["file"], root).replace("\\", "/")
            except ValueError:
                continue
            if rel.startswith(".."):
                continue
            label = d.get("label") or ""
            item = (d.get("start_line") or 0, d.get("end_line") or 0, label, rel)
            self.by_file[rel].append(item)
            self.rels.add(rel)
            parts = label.split(".")
            for k in range(1, len(parts) + 1):
                self.by_name[".".join(parts[-k:])].append(item)

    def map_files(self, files: Iterable[str]) -> None:
        """The source path of every file the frames name, in one pass (the
        tail index is built once, not per frame); None for a file outside."""
        from .coverage import map_paths
        files = sorted({f for f in files if f} - set(self.paths))
        got = map_paths(files, self.root, sorted(self.rels)) if files else {}
        self.paths.update({f: got.get(f) for f in files})

    def tie(self, name: str, file: Optional[str], line: Optional[int]) -> Optional[tuple]:
        if file:
            if file not in self.paths:
                self.map_files([file])
            rel = self.paths.get(file)
            if rel and line:
                inside = [x for x in self.by_file.get(rel, ()) if x[0] <= line <= x[1]]
                if inside:
                    return min(inside, key=lambda x: x[1] - x[0])
        clean = frame_name(name)
        for k in range(len(clean.split(".")), 0, -1):
            hits = self.by_name.get(".".join(clean.split(".")[-k:])) or []
            if len(hits) == 1:
                return hits[0]
            if len(hits) > 1:
                return None  # several functions have that name: no guess
        return None


def frame_name(name: str) -> str:
    """A profiler's frame as a dotted name to look up: no arguments, no
    module before `!`, no generic arguments or arity (`Pool<Item>.Rent()`
    and ``Pool`1.Rent`` -> Pool.Rent), `::` and `/` as dots."""
    raw = (name or "").split("(", 1)[0].split("!", 1)[-1].replace("::", ".").replace("/", ".")
    # .NET's generated types carry the method they come from: an async
    # method's state machine `Loader+<LoadAsync>d__4.MoveNext` and a
    # lambda's `Loader+<>c.<Run>b__3_0` are Loader.LoadAsync and Loader.Run.
    raw = re.sub(r"\+<(\w+)>d__\w+\.MoveNext$", r".\1", raw)
    raw = re.sub(r"\+<>c(?:__DisplayClass\w*)?\.<(\w+)>b__\w+$", r".\1", raw)
    raw = raw.replace("+", ".")  # a nested type
    prev = None
    while prev != raw:
        prev, raw = raw, re.sub(r"<[^<>]*>", "", raw)
    return re.sub(r"`\d+", "", raw).strip(". ")


def import_reports(paths: Iterable[str], G, root: str, store: Path) -> dict:
    """Read profiles and timings, tie them to the graph's functions, keep
    them in `store` (replacing what was there). Returns a summary."""
    fns = Functions(G, root)
    functions = defaultdict(lambda: {"self": 0.0, "total": 0.0})
    tests, benches, units, untied, total_self, kinds = {}, {}, set(), defaultdict(float), 0.0, []
    for path in paths:
        fmt, got = read(path)
        kinds.append(fmt)
        if "frames" in got:
            units.add(got["unit"])
            fns.map_files(f for _n, f, _l in got["frames"])
            for (name, file, line), (s, t) in got["frames"].items():
                total_self += s
                hit = fns.tie(name, file, line)
                if hit is None:
                    untied[name] += s
                    continue
                key = f"{hit[3]}::{hit[2]}"
                functions[key]["self"] += s
                functions[key]["total"] = max(functions[key]["total"], t)
        for name, secs in (got.get("tests") or {}).items():
            hit = fns.tie(name, None, None)
            tests[f"{hit[3]}::{hit[2]}" if hit else name] = secs
        for name, ns in (got.get("benchmarks") or {}).items():
            hit = fns.tie(name, None, None)
            benches[f"{hit[3]}::{hit[2]}" if hit else name] = ns
    data = {"imported_at": time.time(), "reports": [os.path.abspath(p) for p in paths], "formats": kinds,
            "unit": "/".join(sorted(units)) or None, "total_self": total_self,
            "functions": {k: v for k, v in sorted(functions.items(), key=lambda kv: -kv[1]["self"])},
            "tests": tests, "benchmarks": benches,
            "untied": dict(sorted(untied.items(), key=lambda kv: -kv[1])[:50]),
            "untied_share": round(sum(untied.values()) / total_self, 3) if total_self else 0.0}
    store.parent.mkdir(parents=True, exist_ok=True)
    tmp = store.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, store)
    return summary(data)


def load(store: Path) -> Optional[dict]:
    try:
        return json.loads(Path(store).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def summary(data: Optional[dict], limit: int = 10) -> dict:
    if not data:
        return {}
    total = data.get("total_self") or 0.0
    hot = [{"function": k.split("::", 1)[1], "file": k.split("::", 1)[0], "self": round(v["self"], 2),
            "total": round(v["total"], 2), "share": round(v["self"] / total, 3) if total else 0.0}
           for k, v in list((data.get("functions") or {}).items())[:limit]]
    slow = sorted((data.get("tests") or {}).items(), key=lambda kv: -kv[1])[:limit]
    return {"formats": data.get("formats"), "unit": data.get("unit"), "functions": len(data.get("functions") or {}),
            "hot": hot, "untied_share": data.get("untied_share", 0.0),
            "slow_tests": [{"test": k.split("::", 1)[-1], "seconds": round(v, 3)} for k, v in slow],
            "benchmarks": [{"benchmark": k.split("::", 1)[-1], "mean_ns": v}
                           for k, v in sorted((data.get("benchmarks") or {}).items(), key=lambda kv: -kv[1])[:limit]],
            "imported_at": data.get("imported_at")}


def share_of(data: Optional[dict], rel: str, label: str) -> float:
    """The share of the profiled self time a function takes (0 without)."""
    if not data or not data.get("total_self"):
        return 0.0
    got = (data.get("functions") or {}).get(f"{rel}::{label}")
    return got["self"] / data["total_self"] if got else 0.0
