"""`lynx ci` (lynx/ci.py): what counts as a finding a change brings, the
gates and the exit code, the three outputs, and the GitHub action and
GitLab template calling flags the command has. Thresholds come from the
modules, so tuning them breaks nothing here."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from lynx import findings as fd

REPO = Path(__file__).resolve().parents[1]
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
SLACK = "xo" + "xb-" + "1234567890-abcdefghij"


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


def _deep(name, depth, pad=""):
    body, ind = "", "    "
    for i in range(depth):
        body += f"{ind}if a{i}:\n"
        ind += "    "
    return f"def {name}(a0, a1, a2, a3, a4, a5, a6, a7):\n{body}{ind}return 1\n"


@needs_git
def test_a_change_is_judged_by_what_it_brings_and_the_gates_set_the_exit_code(tmp_path, capsys):
    from lynx import cli
    root = tmp_path / "repo"
    (root / "app").mkdir(parents=True)
    old = _deep("old", fd.DEEP_NESTING[0]) + "\n\ndef small():\n    return 1\n"
    (root / "app" / "m.py").write_text(old, encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    _git(root, "checkout", "-q", "-b", "feature")
    # The old deep function is edited (touched, not new); a new deep one comes in.
    (root / "app" / "m.py").write_text(old.replace("return 1\n", "return 2\n", 1) + "\n\n"
                                       + _deep("fresh", fd.DEEP_NESTING[0]), encoding="utf-8")
    (root / "app" / "conf.py").write_text(f"slack = '{SLACK}'\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "feature")
    out = tmp_path / "out"
    out.mkdir()
    args = ["ci", str(root), "--base", "main", "--storage", str(tmp_path / "store"), "--no-dead-code",
            "--no-doc-drift", "--sarif", str(out / "r.sarif"), "--codequality", str(out / "cq.json"),
            "--summary", str(out / "s.md")]
    assert cli.main(args + ["--fail-on", "", "--json"]) == 0, "no gate asked for: the job passes"
    res = json.loads(capsys.readouterr().out)
    new = {(f["rule"], f["symbol"]) for f in res["new"]}
    assert ("deep_nesting", "fresh") in new and ("deep_nesting", "old") not in new, \
        "a finding the file had at the base is not the change's"
    assert res["gates"]["secrets"]["failed"] and res["gates"]["findings"]["failed"]
    assert cli.main(args + ["--fail-on", "secrets"]) == 1
    assert cli.main(args + ["--fail-on", "nope"]) == 2
    capsys.readouterr()
    sarif = json.loads((out / "r.sarif").read_text(encoding="utf-8"))
    ids = {r["ruleId"] for r in sarif["runs"][0]["results"]}
    assert {"secret/slack_token", "health/deep_nesting"} <= ids and sarif["version"] == "2.1.0"
    assert SLACK not in (out / "r.sarif").read_text(encoding="utf-8")
    cq = json.loads((out / "cq.json").read_text(encoding="utf-8"))
    assert all({"description", "check_name", "fingerprint", "severity", "location"} <= set(x) for x in cq)
    assert {x["severity"] for x in cq if x["check_name"] == "secret/slack_token"} == {"blocker"}
    md = (out / "s.md").read_text(encoding="utf-8")
    assert "Findings this change brings" in md and "fresh" in md and SLACK not in md


def _commands(text: str) -> list:
    """The `lynx ...` command lines a CI file runs, with its variables and
    expressions replaced by plain words."""
    text = re.sub(r"\$\{\{[^}]*\}\}", "X", text)
    out = []
    for line in text.splitlines():
        line = line.strip().lstrip("- ")
        if line.startswith(("args=(ci ", "set -- ci ")):
            body = line.split("(", 1)[1].rstrip(")") if line.startswith("args=(") else line[len("set -- "):]
            out.append(shlex.split(body.replace('"$', '"X').replace("$", "X")))
    return out


def test_the_github_action_and_the_gitlab_template_call_flags_the_command_has():
    from lynx.cli_parser import _build_parser
    parser = _build_parser()
    action = (REPO / "action.yml").read_text(encoding="utf-8")
    gitlab = (REPO / "ci" / "gitlab" / "lynx.gitlab-ci.yml").read_text(encoding="utf-8")
    spec = yaml.safe_load(action)
    assert spec["runs"]["using"] == "composite" and {"fail-on", "coverage-report", "min-coverage"} <= set(spec["inputs"])
    assert yaml.safe_load(gitlab)["lynx"]["artifacts"]["reports"]["codequality"] == "gl-code-quality-report.json"
    cmds = _commands(action) + _commands(gitlab)
    assert len(cmds) == 2
    for argv in cmds:
        parser.parse_args(argv + ["--coverage", "c.xml", "--min-coverage", "80"])
    for flag in ("--sarif", "--summary", "--fail-on"):
        assert flag in action
    assert "--codequality" in gitlab


def _params(name, n):
    return f"    def {name}(self, " + ", ".join(f"p{i}" for i in range(n)) + "):\n        return 1\n"


@needs_git
def test_what_the_base_had_stays_the_base_s_across_files_languages_and_shared_names(tmp_path, monkeypatch):
    from lynx import ci
    root = tmp_path / "repo"
    root.mkdir()
    block = "".join(f"    total_{i} = items[{i}] * {i + 3} + offset\n" for i in range(fd.DUP_MIN_LINES + 2))
    for name in ("a", "b"):
        (root / f"{name}.py").write_text(f"def dup_{name}(items, offset):\n{block}    return 0\n", encoding="utf-8")
    (root / "mod.cpp").write_text("void f() {\n  try { g(); } catch (...) { }\n}\n", encoding="utf-8")
    n = fd.MANY_PARAMETERS[0]
    (root / "dual.py").write_text("class A:\n" + _params("process", n) + "\n\nclass B:\n" + _params("process", 1),
                                  encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    _git(root, "checkout", "-q", "-b", "feature")
    (root / "a.py").write_text("# a comment\n" + (root / "a.py").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "mod.cpp").write_text("// a comment\n" + (root / "mod.cpp").read_text(encoding="utf-8"), encoding="utf-8")
    (root / "dual.py").write_text("class A:\n" + _params("process", n) + "\n\nclass B:\n" + _params("process", n),
                                  encoding="utf-8")
    _git(root, "commit", "-qam", "feature")
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    r = ci.run(str(root), base="main", fail_on=("findings",), dead=False, drift=False)
    new = {(f["rule"], f["path"], f["line"]) for f in r["new"]}
    assert new == {("many_parameters", "dual.py", 7)}, "B.process grew; A.process, the copy and the catch were there"
    assert list((tmp_path / "tmp").iterdir()) == [], "the run's own folder goes with it"


@needs_git
def test_without_a_common_commit_the_findings_stay_unjudged_and_the_comment_is_found_by_its_marker(tmp_path):
    from lynx import ci
    root = tmp_path / "repo"
    root.mkdir()
    (root / "m.py").write_text(_deep("old", fd.DEEP_NESTING[0]), encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    _git(root, "checkout", "-q", "--orphan", "other")
    _git(root, "commit", "-q", "-m", "unrelated")
    _git(root, "checkout", "-q", "main")
    r = ci.run(str(root), base="other", storage=str(tmp_path / "s"), fail_on=("findings",), dead=False, drift=False)
    assert r["new"] == [] and not r["gates"]["findings"]["checked"] and "shallow" in r["base_error"]
    text = ci.summary(r)
    marker = text.splitlines()[0]
    assert marker.startswith("<!--") and "shallow" in text
    action = (REPO / "action.yml").read_text(encoding="utf-8")
    assert f'startswith("{marker}")' in action, "the action edits the comment the summary marks, no other"
