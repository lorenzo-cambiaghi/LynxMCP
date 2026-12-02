"""Measured test coverage, imported from the report a test run wrote.

Lynx infers which code the tests reach from the call graph (test_reach.py),
and says so. When the project produces a coverage report, the measured
lines are better: this module reads one, keeps it next to the source's
index with the hash of each file as the report saw it, and answers per file
and per function. A file changed since the report is left out, not
guessed.

Formats, told apart by their content: OpenCover (Unity's Code Coverage
package, coverlet, OpenCover itself), Cobertura (coverlet, coverage.py's
`coverage xml`, many others), LCOV (`lcov.info`: c8, nyc, Jest, cargo
llvm-cov, gcov), JaCoCo XML, and coverage.py's JSON report.

Paths in a report are made relative to the source: an absolute path under
it, else the longest tail of the path that names exactly one of the
source's files (a report written on a CI machine, under another root).

Several reports merge, a line counting as run when any of them ran it:
Unity writes one for the EditMode tests and one for the PlayMode tests.
A file written after a report is left out of that report: its lines may
no longer be the ones the report measured.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Optional

FORMATS = ("opencover", "cobertura", "lcov", "jacoco", "coveragepy")
# Where reports usually land, for `lynx coverage import` with no file.
DISCOVER = ("CodeCoverage/**/*.xml", "**/coverage.opencover.xml", "**/coverage.cobertura.xml", "coverage.xml",
            "**/lcov.info", "**/jacoco.xml", "coverage.json")


def code_ranges(files: dict) -> dict:
    """The changed line ranges of the code files of a diff (change_risk.py
    `read_diff`): a doc, a data file or the report itself has no coverage."""
    from .chunking import grammar_extensions
    from .file_kinds import SECONDARY_SUFFIXES
    code = tuple(grammar_extensions())
    return {p: f["ranges"] for p, f in files.items()
            if not f.get("binary") and p.lower().endswith(code) and not p.lower().endswith(SECONDARY_SUFFIXES)}


def store_for(source_storage_dir) -> Path:
    return Path(source_storage_dir) / "coverage.json"


def _sha(path: str) -> Optional[str]:
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


# ----------------------------------------------------------------------
# reading a report: path -> {line: hits}
# ----------------------------------------------------------------------

def detect(text: str) -> Optional[str]:
    head = text[:4000]
    if "<CoverageSession" in head:
        return "opencover"
    if re.search(r"<coverage\b", head) and ("<packages" in text[:200000] or "line-rate" in head):
        return "cobertura"
    if "<report" in head and ("jacoco" in head.lower() or "<sourcefile" in text[:200000]):
        return "jacoco"
    if re.search(r"^SF:", head, re.M):
        return "lcov"
    if head.lstrip().startswith("{") and '"files"' in text[:200000]:
        return "coveragepy"
    return None


def _add(out: dict, path: str, line: int, hits: int) -> None:
    lines = out.setdefault(path, {})
    lines[line] = max(lines.get(line, 0), hits)


def read_opencover(text: str) -> dict:
    root = ET.fromstring(text)
    out: dict = {}
    for module in root.iter("Module"):
        files = {f.get("uid"): f.get("fullPath") for f in module.iter("File")}
        for sp in module.iter("SequencePoint"):
            path = files.get(sp.get("fileid"))
            if not path:
                continue
            try:
                sl, el, vc = int(sp.get("sl", 0)), int(sp.get("el", sp.get("sl", 0))), int(sp.get("vc", 0))
            except ValueError:
                continue
            for line in range(sl, max(sl, el) + 1):
                _add(out, path, line, vc)
    return out


def read_cobertura(text: str) -> dict:
    root = ET.fromstring(text)
    sources = [s.text.strip() for s in root.iter("source") if s.text and s.text.strip()]
    out: dict = {}
    for cls in root.iter("class"):
        name = cls.get("filename") or ""
        if not name:
            continue
        path = name
        if not os.path.isabs(name):
            for src in sources:
                if os.path.exists(os.path.join(src, name)):
                    path = os.path.join(src, name)
                    break
            else:
                if len(sources) == 1:
                    # A report from another machine: its one folder still tells
                    # `pkg_a/utils.py` from `pkg_b/utils.py`.
                    path = sources[0].rstrip("/\\") + "/" + name.replace("\\", "/")
        for line in cls.iter("line"):
            try:
                _add(out, path, int(line.get("number", 0)), int(line.get("hits", 0)))
            except ValueError:
                continue
    return out


def read_lcov(text: str) -> dict:
    out: dict = {}
    path = None
    for raw in text.splitlines():
        if raw.startswith("SF:"):
            path = raw[3:].strip()
        elif raw.startswith("DA:") and path:
            parts = raw[3:].split(",")
            try:
                _add(out, path, int(parts[0]), int(float(parts[1])))
            except (ValueError, IndexError):
                continue
        elif raw.startswith("end_of_record"):
            path = None
    return out


def read_jacoco(text: str) -> dict:
    # A DOCTYPE pointing at report.dtd is common: ElementTree does not fetch it.
    root = ET.fromstring(re.sub(r"<!DOCTYPE[^>]*>", "", text, count=1))
    out: dict = {}
    for pkg in root.iter("package"):
        base = pkg.get("name") or ""
        for sf in pkg.iter("sourcefile"):
            path = f"{base}/{sf.get('name')}" if base else sf.get("name") or ""
            for line in sf.iter("line"):
                try:
                    _add(out, path, int(line.get("nr", 0)), int(line.get("ci", 0)))
                except ValueError:
                    continue
    return out


def read_coveragepy(text: str) -> dict:
    data = json.loads(text)
    out: dict = {}
    for path, f in (data.get("files") or {}).items():
        for line in f.get("executed_lines") or ():
            _add(out, path, int(line), 1)
        for line in f.get("missing_lines") or ():
            _add(out, path, int(line), 0)
    return out


READERS = {"opencover": read_opencover, "cobertura": read_cobertura, "lcov": read_lcov,
           "jacoco": read_jacoco, "coveragepy": read_coveragepy}


def _sniff(path) -> Optional[str]:
    """The format of a file, from its first 200 KB; None when it is no
    report (Unity's Report folder, a project file)."""
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as fh:
            return detect(fh.read(200000))
    except OSError:
        return None


def read_report(path: str) -> tuple:
    """(format, {path as the report writes it: {line: hits}})."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        text = fh.read()
    fmt = detect(text)
    if fmt is None:
        raise ValueError(f"{path}: not a coverage report Lynx reads ({', '.join(FORMATS)})")
    return fmt, READERS[fmt](text)


# ----------------------------------------------------------------------
# the report's paths as the source's
# ----------------------------------------------------------------------

def map_paths(report_paths: Iterable[str], root: str, source_files: Iterable[str]) -> dict:
    """report path -> source-relative path, for the paths that name a file
    of the source: the file under the root, or the one named by the longest
    tail that names one source file and only one. A tail of a path with
    folders has two parts at least: `.nuget/.../SomeLib/Utils.cs` is not the
    source's `src/app/Utils.cs`. A file at the source's top matches by name
    only in the folder the other matches put the source in (the CI's
    checkout); in a source with all its files at the top, the one folder
    two files of the report or more share."""
    root = os.path.normcase(os.path.normpath(os.path.abspath(root)))
    by_tail: dict = {}
    for rel in source_files:
        parts = rel.replace("\\", "/").lower().split("/")
        for k in range(1, len(parts) + 1):
            by_tail.setdefault("/".join(parts[-k:]), []).append(rel)
    out = {}
    roots: Counter = Counter()  # the folders the matched files put the source in
    at_top: list = []
    for rp in report_paths:
        norm = rp.replace("\\", "/")
        if os.path.isabs(rp) or re.match(r"^[A-Za-z]:/", norm):
            full = os.path.normcase(os.path.normpath(rp))
            if full.startswith(root + os.sep):
                # Under the root: that file when the source has it (a file
                # of an ignored folder is not the source's), and no guess.
                rel = os.path.relpath(full, root).replace("\\", "/").lower()
                exact = [h for h in by_tail.get(rel) or () if h.replace("\\", "/").lower() == rel]
                if exact:
                    out[rp] = exact[0]
                continue
        parts = norm.lower().strip("/").split("/")
        for k in range(len(parts), 0 if len(parts) == 1 else 1, -1):
            hits = by_tail.get("/".join(parts[-k:]))
            if hits and len(hits) == 1:
                out[rp] = hits[0]
                roots[tuple(parts[:-k])] += 1
                break
        else:
            if len(parts) > 1:
                at_top.append((rp, parts))
    tops: dict = defaultdict(list)  # folder -> (report path, the source's file at the top)
    for rp, parts in at_top:
        hits = [h for h in by_tail.get(parts[-1]) or () if "/" not in h.replace("\\", "/")]
        if len(hits) == 1:
            tops[tuple(parts[:-1])].append((rp, hits[0]))
    if not roots:
        shared = [folder for folder, got in tops.items() if len(got) >= 2]
        if len(shared) == 1:
            roots[shared[0]] = 1
    for folder, got in tops.items():
        if roots.get(folder):
            out.update(got)
    return out


def same_as_at(root: str, rels: Iterable[str], when: float) -> set:
    """The files whose content is the one the repository's HEAD held at
    `when`: a checkout after a test run touches a file without changing it.
    HEAD then is read from the reflog; when the reflog starts later (a
    fresh clone in CI, an expired reflog), it is the latest commit of HEAD's
    line made by then. A deleted file is never the same. Out of git, none."""
    import subprocess
    root = os.path.abspath(root)
    rels = sorted(r for r in rels if os.path.isfile(os.path.join(root, r)))
    if not rels:
        return set()
    try:
        log = subprocess.run(["git", "-C", root, "reflog", "--date=unix", "--format=%H %gd"], capture_output=True,
                             text=True, timeout=30)
        head = None
        for line in log.stdout.splitlines():
            sha, _, ref = line.partition(" ")
            m = re.search(r"@\{(\d+)\}", ref)
            if m and int(m.group(1)) <= when:
                head = sha
                break
        if head is None:
            got = subprocess.run(["git", "-C", root, "rev-list", "-1", "--first-parent", f"--before=@{int(when)}",
                                  "HEAD"], capture_output=True, text=True, timeout=30)
            head = got.stdout.strip() if got.returncode == 0 else None
        if not head:
            return set()
        # From a folder of the repository, ls-tree names the files under it
        # from there, as `rels` does; hash-object reads paths from the top,
        # so it gets them whole.
        tree = subprocess.run(["git", "-C", root, "-c", "core.quotepath=off", "ls-tree", "-r", head],
                              capture_output=True, text=True, timeout=60)
        then = {}
        for line in tree.stdout.splitlines():
            meta, _, path = line.partition("\t")
            then[path] = meta.split()[-1]
        now = subprocess.run(["git", "-C", root, "hash-object", "--stdin-paths"],
                             input="\n".join(os.path.join(root, r) for r in rels),
                             capture_output=True, text=True, timeout=60).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return set()
    return {rel for rel, blob in zip(rels, now) if then.get(rel) == blob}


def import_report(reports, root: str, source_files: Iterable[str], store: Path) -> dict:
    """Read one report or several, keep what names the source's files with
    each file's hash as it is now, and write it to `store`. A file written
    after a report is left out of it. Returns the summary."""
    reports = [reports] if isinstance(reports, (str, os.PathLike)) else list(reports)
    if not reports:
        raise ValueError("no coverage report given")
    files = list(source_files)
    kept: dict = {}
    fmts: list = []
    in_reports: set = set()
    unmatched: set = set()
    after: set = set()
    for report in reports:
        fmt, raw = read_report(str(report))
        if fmt not in fmts:
            fmts.append(fmt)
        written = os.path.getmtime(report)
        mapping = map_paths(raw.keys(), root, files)
        in_reports.update(raw)
        unmatched.update(set(raw) - set(mapping))
        touched = set()
        for rp, rel in mapping.items():
            try:
                if os.path.getmtime(os.path.join(root, rel)) > written + 2:
                    touched.add(rel)
            except OSError:
                touched.add(rel)
        same = same_as_at(root, touched, written) if touched else set()
        for rp, rel in mapping.items():
            if rel in touched and rel not in same:
                after.add(rel)
                continue
            lines = kept.setdefault(rel, {"sha256": _sha(os.path.join(root, rel)), "lines": {}})["lines"]
            for line, hits in raw[rp].items():
                lines[str(line)] = max(lines.get(str(line), 0), hits)
    paths = [os.path.abspath(r) for r in reports]
    try:
        label = paths[0] if len(paths) == 1 else f"{os.path.commonpath(paths)} ({len(paths)} reports)"
    except ValueError:  # reports on two drives
        label = f"{len(paths)} reports"
    data = {"report": label, "reports": paths, "format": "+".join(fmts), "imported_at": time.time(),
            "report_time": max(os.path.getmtime(r) for r in reports), "files": kept}
    store.parent.mkdir(parents=True, exist_ok=True)
    tmp = store.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, store)
    return {"format": data["format"], "reports": len(paths), "files_in_report": len(in_reports),
            "files_matched": len(kept), "unmatched": sorted(unmatched)[:10],
            "written_after": sorted(after - set(kept))[:10], **summary(data)}


# ----------------------------------------------------------------------
# answers
# ----------------------------------------------------------------------

class Coverage:
    """The imported coverage of a source; a file whose content changed since
    the import has none (stale)."""

    def __init__(self, store: Path, root: str):
        self.root = root
        try:
            self.data = json.loads(Path(store).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = None
        # rel -> ((mtime, size) of the file, its {line: hits} or None when
        # it changed since the import). A long-lived server holds this
        # object: the stamp tells when to hash a file again.
        self._fresh: dict = {}

    def __bool__(self) -> bool:
        return bool(self.data and self.data.get("files"))

    def lines(self, rel: str) -> Optional[dict]:
        """{line: hits} of a file (shared: read only), None when the report
        has no word on it or the file changed since."""
        if not self:
            return None
        f = self.data["files"].get(rel)
        if f is None:
            return None
        try:
            st = os.stat(os.path.join(self.root, rel))
        except OSError:
            return None
        stamp = (st.st_mtime_ns, st.st_size)
        held = self._fresh.get(rel)
        if held is None or held[0] != stamp:
            same = _sha(os.path.join(self.root, rel)) == f.get("sha256")
            held = self._fresh[rel] = (stamp, {int(k): v for k, v in f["lines"].items()} if same else None)
        return held[1]

    def stale_files(self) -> list:
        return [rel for rel in (self.data or {}).get("files", {}) if self.lines(rel) is None]

    def span(self, rel: str, start: int, end: int) -> Optional[tuple]:
        """(covered lines, coverable lines) between two lines of a file."""
        lines = self.lines(rel)
        if lines is None:
            return None
        inside = [h for ln, h in lines.items() if start <= ln <= end]
        return sum(1 for h in inside if h > 0), len(inside)

    def tested_functions(self, G, root: str) -> set:
        """The graph's function nodes with at least one covered line, among
        the files the report covers and that have not changed."""
        out = set()
        by_file: dict = {}
        for n, d in G.nodes(data=True):
            if d.get("kind") != "function" or not d.get("file"):
                continue
            f = d["file"]
            if f not in by_file:
                try:
                    rel = os.path.relpath(f, root).replace("\\", "/")
                except ValueError:
                    rel = None
                by_file[f] = self.lines(rel) if rel else None
            lines = by_file[f]
            if not lines:
                continue
            a, b = d.get("start_line") or 0, d.get("end_line") or 0
            if any(lines.get(ln, 0) > 0 for ln in range(a, b + 1)):
                out.add(n)
        return out

    def covers(self, rel: str) -> bool:
        return self.lines(rel) is not None

    def changed_lines(self, ranges_by_file: dict) -> dict:
        """For changed line ranges per file: covered, coverable and the
        files the report has nothing on (or that changed after it)."""
        covered = coverable = 0
        unknown = []
        for rel, ranges in ranges_by_file.items():
            lines = self.lines(rel)
            if lines is None:
                unknown.append(rel)
                continue
            for a, b in ranges:
                for ln in range(a, b + 1):
                    if ln in lines:
                        coverable += 1
                        covered += lines[ln] > 0
        return {"covered": covered, "coverable": coverable, "unknown": unknown}


def summary(data: dict) -> dict:
    total = hit = 0
    for f in (data or {}).get("files", {}).values():
        total += len(f["lines"])
        hit += sum(1 for v in f["lines"].values() if v > 0)
    return {"lines": total, "covered": hit, "percent": round(100 * hit / total, 1) if total else 0.0}


def tested(G, root: str, coverage: Optional["Coverage"] = None) -> tuple:
    """(function nodes the tests reach, where that comes from): measured
    lines for the files the report covers and that have not changed since,
    the call graph (test_reach.py) for the rest."""
    from .test_reach import reached_by_tests
    graph = reached_by_tests(G, root)
    if not coverage:
        return graph, {"from": "graph"}
    measured = coverage.tested_functions(G, root)
    covered: dict = {}
    out = set(measured)
    for n in graph:
        f = G.nodes[n].get("file") or ""
        if f not in covered:
            try:
                covered[f] = coverage.covers(os.path.relpath(f, root).replace("\\", "/"))
            except ValueError:
                covered[f] = False
        if not covered[f]:
            out.add(n)
    d = coverage.data
    return out, {"from": "coverage", "report": os.path.basename(d.get("report") or ""), "format": d.get("format"),
                 "files": len(d.get("files") or {}), "stale": len(coverage.stale_files()),
                 "report_time": d.get("report_time")}


def discover(root: str) -> list:
    """The coverage reports under the usual paths of a source: every report
    under Unity's CodeCoverage folder (one per test platform, as Unity's own
    report merges them), else the newest elsewhere."""
    skip = ("node_modules", "Library", ".git", ".venv", "venv")

    def found(patterns) -> list:
        out = []
        for pattern in patterns:
            for p in Path(root).glob(pattern):
                if p.is_file() and p.suffix.lower() in (".xml", ".info", ".json") \
                        and not any(part in skip for part in p.relative_to(root).parts) and _sniff(p):
                    out.append(p)
        return sorted(set(out))

    unity = found(DISCOVER[:1])
    if unity:
        # Unity keeps every run (TestCoverageResults_0000.xml, _0001, ...): the
        # newest of each folder (EditMode, PlayMode), not the old runs too.
        newest: dict = {}
        for p in unity:
            if p.parent not in newest or p.stat().st_mtime > newest[p.parent].stat().st_mtime:
                newest[p.parent] = p
        return sorted(str(p) for p in newest.values())
    rest = found(DISCOVER[1:])
    return [str(max(rest, key=lambda p: p.stat().st_mtime))] if rest else []


def check(store: Path, root: str, base: Optional[str] = None) -> dict:
    """The changed lines (uncommitted, or since `base`) the imported report
    says the tests run."""
    from .change_risk import read_diff
    cov = Coverage(store, root)
    if not cov:
        raise ValueError("no coverage imported for this source: run `lynx coverage import` after the tests")
    diff = read_diff(root, base)
    out = cov.changed_lines(code_ranges(diff["files"]))
    out["what"] = diff["what"]
    out["percent"] = round(100 * out["covered"] / out["coverable"], 1) if out["coverable"] else None
    return out
