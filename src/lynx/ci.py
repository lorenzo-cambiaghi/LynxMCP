"""`lynx ci`: what a change brings, checked in a CI job with no index, no
model and no configuration.

It builds the code graph and reads the git history into a folder of its
own (a temporary one, or one the job caches between runs), then gathers:
the findings of `health` in the lines the change touches, the secrets in
the tree and in the change, what `change_risk` says (the code outside that
leans on the change, the files that usually change with it and are
missing, the tests that reach it), the share of the changed lines the
tests run when a coverage report is given, the dead code and the docs that
name what the code no longer has.

Gates decide the exit code: `secrets` (a secret outside the baseline),
`findings` (a high or medium finding the change brings: one the changed
files did not have at the base, read from their content there with the
same rules), `coverage` (the changed lines under the minimum). Only the
gates asked for fail the job; the rest is reported. A finding that was
already there is listed as touched when the change edits its lines, and
fails nothing.

Outputs: SARIF 2.1.0 for GitHub code scanning, a Code Quality report for
GitLab merge requests, and a Markdown summary for the pull request.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Optional

GATES = ("secrets", "findings", "coverage", "rules")
_FILE_WIDE = ("large_file",)
_NEVER_NEW = ("file_cycle",)
_HEX = re.compile(r"[0-9a-fA-F]{4,64}")


def _has_commit(root: str, sha: Optional[str]) -> bool:
    """Whether `sha` names a commit this clone has; all zeros (the "before" of
    a new branch) names none, and neither does what is not a hash."""
    if not isinstance(sha, str) or not _HEX.fullmatch(sha) or not sha.strip("0"):
        return False
    got = subprocess.run(["git", "-C", root, "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True)
    return got.returncode == 0


def _github_event() -> dict:
    """The payload of the event that started a GitHub Actions job, {} outside one."""
    path = os.environ.get("GITHUB_EVENT_PATH")
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except (TypeError, OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def auto_base(root: str = ".") -> Optional[str]:
    """What a change starts from, read from the CI's own variables (GitHub
    Actions, GitLab CI). A pull or merge request: the base commit the CI
    names, by its hash, when the clone has it, else the branch it goes into
    as a remote ref. A push: the commit the branch was at, none for a new
    branch. Nothing is fetched."""
    if os.environ.get("GITHUB_ACTIONS") or os.environ.get("GITHUB_EVENT_NAME"):
        event = _github_event()
        if os.environ.get("GITHUB_EVENT_NAME") == "push":
            before = event.get("before")
            return before if _has_commit(root, before) else None
        sha = ((event.get("pull_request") or {}).get("base") or {}).get("sha")
        if _has_commit(root, sha):
            return sha
        ref = os.environ.get("GITHUB_BASE_REF")
        return f"origin/{ref}" if ref else None
    if os.environ.get("CI_PIPELINE_SOURCE") == "push":
        before = os.environ.get("CI_COMMIT_BEFORE_SHA")
        return before if _has_commit(root, before) else None
    sha = os.environ.get("CI_MERGE_REQUEST_DIFF_BASE_SHA")
    if _has_commit(root, sha):
        return sha
    ref = os.environ.get("CI_MERGE_REQUEST_TARGET_BRANCH_NAME")
    return f"origin/{ref}" if ref else None


def _span(f: dict, G) -> tuple:
    if f["rule"] in _FILE_WIDE:
        return 1, 10 ** 9
    end = f["line"]
    node = f.get("node")
    if node is not None and node in G:
        end = G.nodes[node].get("end_line") or end
    if f.get("lines"):
        end = max(end, f["line"] + f["lines"] - 1)
    return f["line"], end


def in_change(f: dict, ranges: dict, G) -> bool:
    """Whether a finding sits in the lines a change touches."""
    if f["rule"] in _NEVER_NEW or f["path"] not in ranges:
        return False
    a, b = _span(f, G)
    return any(x <= b and a <= y for x, y in ranges[f["path"]])


def health_view(G, root: str) -> dict:
    from .findings import graph_view
    return graph_view(G, root)


def _key(f: dict) -> tuple:
    """A finding as the base and the change can both name it: rule, file,
    the last part of its symbol (the graph qualifies names, a parse alone
    does not)."""
    return f["rule"], f["path"], (f.get("symbol") or "").rsplit(".", 1)[-1]


def base_keys(root: str, point: str, files: dict, view: dict) -> Counter:
    """How many findings of each key each changed file had at `point` (the
    commit the change left), from its content there, parsed with the same
    rules: a count, since two methods of one file can share a key. A file
    new in the change had none."""
    from .chunking import sfc_mask
    from .findings import detect, file_facts
    keys: Counter = Counter()
    for rel, f in files.items():
        lang = (view["files"].get(rel) or {}).get("lang")
        if not lang or f.get("status") == "A":
            continue
        old = f.get("from") or rel
        got = subprocess.run(["git", "-C", root, "show", f"{point}:{old}"], capture_output=True)
        if got.returncode != 0:
            continue
        try:
            fx = file_facts(sfc_mask(old, got.stdout), lang)  # a component: its script
        except Exception:  # a grammar this build lacks: no base word on the file
            continue
        bview = {"files": {rel: {"abs": "", "lang": lang, "classes": [(c["s"], c["e"], c["name"], f"base:{c['name']}")
                                                                      for c in fx["classes"]],
                                 "functions": [(x["s"], x["e"], x["name"], f"base:{x['name']}")
                                               for x in fx["functions"]]}},
                 "imports": set(), "weight": {}}
        keys.update(_key(x) for x in detect(bview, {rel: fx}) if x["rule"] not in _NEVER_NEW)
    return keys


def split_new(findings: list, live: dict, ranges: dict, before: Counter, G) -> tuple:
    """(new, touched): a finding of a changed file is new when its file had
    fewer of its key at the base, the ones in the changed lines first; else
    touched when the change touches its lines. A block repeated in another
    file is new only in the lines the change wrote: the base is read one
    file at a time, so it never holds the other place."""
    new, touched, mine = [], [], {}
    for f in findings:
        if f["path"] in live and f["rule"] not in _NEVER_NEW:
            mine.setdefault(_key(f), []).append(f)
    for key, group in mine.items():
        if key[0] == "duplicated_block" and not before[key]:
            new += [f for f in group if in_change(f, ranges, G)]
            continue
        group = sorted(group, key=lambda f: not in_change(f, ranges, G))
        surplus = max(0, len(group) - before[key])
        new += group[:surplus]
        touched += [f for f in group[surplus:] if in_change(f, ranges, G)]
    order = {id(f): i for i, f in enumerate(findings)}
    return sorted(new, key=lambda f: order[id(f)]), sorted(touched, key=lambda f: order[id(f)])


def run(root: str, *, storage: Optional[str] = None, **kw) -> dict:
    """The checks of a change, in `storage` or in a folder of its own that
    goes when they are done."""
    if storage:
        return _run(root, Path(storage), **kw)
    where = Path(tempfile.mkdtemp(prefix="lynx-ci-"))
    try:
        return _run(root, where, **kw)
    finally:
        shutil.rmtree(where, ignore_errors=True)


def _run(root: str, where: Path, *, base: Optional[str] = None, days: int = 180,
         coverage_report: Optional[str] = None, min_coverage: Optional[float] = None,
         fail_on: tuple = ("secrets",), dead: bool = True, drift: bool = True, commit_language: str = "en") -> dict:
    from . import health, secret_scan
    from .change_risk import assess, read_diff
    from .config import scan_codebase
    from .coverage import Coverage, code_ranges, import_report, store_for
    from .findings import Store
    from .graph import GraphLayer
    from .history import GitHistory

    root = os.path.normpath(os.path.abspath(root))
    scan = scan_codebase(root)
    exts, ignored = scan["extensions"], scan["ignored_path_fragments"]
    layer = GraphLayer(storage_dir=where / "graph", codebase_path=Path(root), supported_extensions=exts,
                       ignored_path_fragments=ignored)
    layer.rebuild(force=False)
    G = layer.graph
    history = GitHistory(root, where / "history.sqlite", commit_language=commit_language)
    cfg = {"path": root, "supported_extensions": exts, "ignored_path_fragments": ignored}
    hold = lambda: contextlib.nullcontext(G)  # noqa: E731
    rep = health.report(hold, root, history, Store(where), view="findings", limit=10 ** 6, days=days)
    out = {"root": root, "base": base, "extensions": exts, "findings_total": rep["findings"]["shown"],
           "findings": rep["list"], "rule_checks": rep.get("rule_checks") or []}
    cov = None
    if coverage_report:
        from .fs_scan import list_candidate_files
        files = list_candidate_files(root, exts, ignored, ())
        rels = [os.path.relpath(f, root).replace("\\", "/") for f in files]
        out["coverage_import"] = import_report([coverage_report], root, rels, store_for(where))
        cov = Coverage(store_for(where), root)
    out["new"], out["touched"] = [], []
    live: dict = {}
    point = ""
    if base:
        point = subprocess.run(["git", "-C", root, "merge-base", base, "HEAD"], capture_output=True,
                               text=True).stdout.strip()
        if not point:
            # No common commit (a shallow clone, a base not fetched): every
            # finding would look new, so the change stays unjudged and the
            # answer says why.
            out["base_error"] = (f"no commit in common with {base}: the clone is shallow or the base was not "
                                 "fetched (fetch the full history)")
    if point:
        diff = read_diff(root, base)
        live = {p: f for p, f in diff["files"].items() if f["status"] != "D"}
        ranges = {p: f["ranges"] for p, f in live.items() if f.get("ranges")}
        out["change"] = assess(root, G, history, base, coverage=cov or None)
        if cov:
            got = cov.changed_lines(code_ranges(diff["files"]))
            got["percent"] = round(100 * got["covered"] / got["coverable"], 1) if got["coverable"] else None
            out["coverage"] = got
        before = base_keys(root, point, live, health_view(G, root))
        out["new"], out["touched"] = split_new(out["findings"], live, ranges, before, G)
    out["secrets"] = secret_scan.scan_tree(root, ignored=ignored, risky=True,
                                           baseline=secret_scan.load_baseline(root))
    if dead:
        from .dead_code import dead_code_of
        out["dead_code"] = dead_code_of(G, cfg, limit=500)
    if drift:
        from .doc_drift import doc_drift_of
        out["doc_drift"] = doc_drift_of(cfg, limit=500)
    from .graph.structure import check_rules, load_rules
    rules = load_rules(root)
    out["rules"] = check_rules(G, root, rules, limit=10 ** 6) if rules else {"rules": 0, "violations": [], "total": 0}
    # With a base, the gate is the change's: the rules broken from the files
    # it changed. Without one, every violation counts.
    changed_files = set(live) if point else None
    broken = [v for v in out["rules"]["violations"] if changed_files is None or v["file"] in changed_files]
    gates = {"rules": {"failed": bool(broken), "broken": len(broken), "total": out["rules"]["total"],
                       "checked": bool(rules)}}
    gates["secrets"] = {"failed": out["secrets"]["new"] > 0, "new": out["secrets"]["new"],
                        "known": sum(1 for s in out["secrets"]["secrets"] if s.get("known"))}
    serious = [f for f in out["new"] if f["severity"] in ("high", "medium")]
    gates["findings"] = {"failed": bool(serious), "new": len(out["new"]), "serious": len(serious),
                         "checked": base is not None and "base_error" not in out}
    pct = (out.get("coverage") or {}).get("percent")
    gates["coverage"] = {"failed": min_coverage is not None and pct is not None and pct < min_coverage,
                         "percent": pct, "min": min_coverage, "checked": pct is not None}
    for g in gates:
        gates[g]["gate"] = g in fail_on
    out["gates"] = gates
    out["failed"] = [g for g in fail_on if gates.get(g, {}).get("failed")]
    return out


# ----------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------

_LEVEL = {"high": "warning", "medium": "warning", "low": "note"}
_CQ_SEVERITY = {"high": "major", "medium": "minor", "low": "info"}


def sarif(r: dict) -> dict:
    from .findings import RULES
    from .secret_scan import sarif as secret_sarif
    doc = secret_sarif(r["secrets"])
    run = doc["runs"][0]
    rules = {x["id"]: x for x in run["tool"]["driver"]["rules"]}
    new_ids = {f["id"] for f in r.get("new") or ()}

    def rule(rid, name, level):
        rules.setdefault(rid, {"id": rid, "name": name, "shortDescription": {"text": name},
                               "defaultConfiguration": {"level": level}})

    for f in r.get("findings") or ():
        rid = f"health/{f['rule']}"
        rule(rid, RULES.get(f["rule"], (f["rule"],))[0], _LEVEL[f["severity"]])
        run["results"].append({
            "ruleId": rid, "level": _LEVEL[f["severity"]],
            "message": {"text": f["message"] + (" (new in this change)" if f["id"] in new_ids else "")},
            "locations": [{"physicalLocation": {"artifactLocation": {"uri": f["path"]},
                                                "region": {"startLine": max(1, f["line"])}}}],
            "partialFingerprints": {"lynxFinding/v1": f["id"]}})
    for s in (r.get("dead_code") or {}).get("symbols") or ():
        rid = f"dead-code/{s['tier']}"
        rule(rid, f"dead code ({s['tier']})", "note")
        run["results"].append({"ruleId": rid, "level": "note", "message": {"text": f"{s['label']}: {s['evidence']}"},
                               "locations": [{"physicalLocation": {"artifactLocation": {"uri": s["file"]},
                                                                   "region": {"startLine": max(1, s["line"])}}}]})
    for d in (r.get("doc_drift") or {}).get("findings") or ():
        rid = f"doc-drift/{d['kind']}"
        rule(rid, f"doc names a {d['kind']} the code does not have", "note")
        run["results"].append({"ruleId": rid, "level": "note", "message": {"text": f"`{d['ref']}`: {d['why']}"},
                               "locations": [{"physicalLocation": {"artifactLocation": {"uri": d["doc"]},
                                                                   "region": {"startLine": max(1, d["line"])}}}]})
    for v in (r.get("rules") or {}).get("violations") or ():
        rid = "rules/" + re.sub(r"[^A-Za-z0-9_.-]+", "-", v["rule"]).strip("-").lower()
        rule(rid, f"breaks the rule: {v['rule']}", "error")
        run["results"].append({"ruleId": rid, "level": "error",
                               "message": {"text": f"{v['from']} -> {v['to']} breaks the rule {v['rule']!r}"},
                               "locations": [{"physicalLocation": {"artifactLocation": {"uri": v["file"]},
                                                                   "region": {"startLine": max(1, v["line"] or 1)}}}]})
    run["tool"]["driver"]["name"] = "lynx"
    run["tool"]["driver"]["rules"] = sorted(rules.values(), key=lambda x: x["id"])
    return doc


def _cq(check: str, description: str, severity: str, path: str, line: int, key: str) -> dict:
    return {"description": description, "check_name": check, "severity": severity,
            "fingerprint": hashlib.sha1(f"{check}|{path}|{key}".encode("utf-8")).hexdigest(),
            "location": {"path": path, "lines": {"begin": max(1, line)}}}


def codequality(r: dict) -> list:
    """GitLab's Code Quality report: one entry per issue."""
    out = []
    for s in r["secrets"].get("secrets") or ():
        out.append(_cq(f"secret/{s['rule']}", f"{s['name']}: {s['masked']}",
                       "info" if s.get("known") else "blocker", s["path"], s["line"], s["fingerprint"]))
    for x in r["secrets"].get("risky") or ():
        out.append(_cq(f"risky/{x['rule']}", x["name"], "minor", x["path"], x["line"], f"{x['line']}|{x['code']}"))
    for f in r.get("findings") or ():
        out.append(_cq(f"health/{f['rule']}", f["message"], _CQ_SEVERITY[f["severity"]], f["path"], f["line"],
                       f["id"]))
    for s in (r.get("dead_code") or {}).get("symbols") or ():
        out.append(_cq("dead-code", f"{s['label']}: {s['evidence']}", "info", s["file"], s["line"], s["label"]))
    for d in (r.get("doc_drift") or {}).get("findings") or ():
        out.append(_cq("doc-drift", f"`{d['ref']}`: {d['why']}", "info", d["doc"], d["line"], d["ref"]))
    for v in (r.get("rules") or {}).get("violations") or ():
        out.append(_cq("rules", f"{v['from']} -> {v['to']} breaks the rule {v['rule']!r}", "major", v["file"],
                       v["line"] or 1, f"{v['rule']}|{v['from']}|{v['to']}"))
    return out


def summary(r: dict) -> str:
    """The Markdown summary a pull request gets."""
    from .health import step_and_gain
    g = r["gates"]

    def mark(name):
        x = g[name]
        if not x.get("checked", True):
            return "not checked"
        if x["failed"]:
            return "fails the gate" if x["gate"] else "would fail (not a gate)"
        return "passes"

    verdict = "checks failed: " + ", ".join(r["failed"]) if r["failed"] else "checks passed"
    # The marker the action finds its own comment by, to edit it on the next run.
    lines = ["<!-- lynx-ci -->", f"### Lynx: {verdict}", "", "| Check | Result | |", "|---|---|---|"]
    lines.append(f"| Secrets | {g['secrets']['new']} new, {g['secrets']['known']} in the baseline | "
                 f"{mark('secrets')} |")
    if r.get("base_error"):
        lines.append(f"| Findings this change brings | {r['base_error']} | not checked |")
    elif r.get("base"):
        lines.append(f"| Findings this change brings | {g['findings']['new']} ({g['findings']['serious']} high or "
                     f"medium); {len(r.get('touched') or ())} already there in lines it touches | "
                     f"{mark('findings')} |")
    else:
        lines.append("| Findings this change brings | no base branch to compare with | not checked |")
    if g["coverage"]["checked"]:
        lines.append(f"| Changed lines the tests run | {g['coverage']['percent']}%"
                     + (f" (minimum {g['coverage']['min']}%)" if g["coverage"]["min"] is not None else "")
                     + f" | {mark('coverage')} |")
    if g["rules"]["checked"]:
        lines.append(f"| Dependency rules | {g['rules']['broken']} references "
                     + ("from the changed files " if r.get("base") and not r.get("base_error") else "")
                     + f"break them ({g['rules']['total']} in the whole source) | {mark('rules')} |")
    ch = r.get("change") or {}
    if ch.get("files"):
        lines.append(f"| Change | {len(ch['files'])} files, {ch.get('dependents_total', 0)} references from code "
                     f"outside it, {ch.get('tests_total', 0)} tests reach it | |")
    secrets = [s for s in r["secrets"].get("secrets") or () if not s.get("known")]
    if secrets:
        lines += ["", "**Secrets** (values masked; rotate them, removing them from the file is not enough once "
                      "pushed):"]
        lines += [f"- {s['name']} at `{s['path']}:{s['line']}` ({s['masked']})" for s in secrets[:10]]
    if r.get("new"):
        lines += ["", "**Findings this change brings** (its files at the base did not have them):"]
        order = {"high": 0, "medium": 1, "low": 2}
        for f in sorted(r["new"], key=lambda f: (order[f["severity"]], f["path"], f["line"]))[:10]:
            step, _gain = step_and_gain(f)
            lines.append(f"- {f['severity']}: `{f['path']}:{f['line']}` {f['message']}. {step}")
        if len(r["new"]) > 10:
            lines.append(f"- and {len(r['new']) - 10} more in the SARIF or Code Quality report")
    missing = ch.get("missing_partners") or []
    if missing:
        lines += ["", "**Files that usually change with these and did not:**"]
        lines += [f"- `{m['file']}` -> `{m['partner']}` ({m['together']} commits together)" for m in missing[:6]]
    tests = ch.get("tests") or []
    if tests:
        lines += ["", "**Tests that reach the change:** " + ", ".join(f"`{t['label']}`" for t in tests[:8])
                  + (f" and {ch.get('tests_total', 0) - 8} more" if ch.get("tests_total", 0) > 8 else "")]
    lines += ["", "<sub>lynx ci: built from the code and its git history on this runner, with no model; "
                  "nothing left the runner.</sub>"]
    return "\n".join(lines) + "\n"


def write_outputs(r: dict, *, sarif_path=None, codequality_path=None, summary_path=None) -> None:
    if sarif_path:
        Path(sarif_path).write_text(json.dumps(sarif(r), indent=2), encoding="utf-8")
    if codequality_path:
        Path(codequality_path).write_text(json.dumps(codequality(r), indent=2), encoding="utf-8")
    if summary_path:
        Path(summary_path).write_text(summary(r), encoding="utf-8")
