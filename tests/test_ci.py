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


def _bash():
    """A bash to check scripts with: on Windows Git's, not WSL's launcher."""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    for up in Path(git).parents if git else ():
        if (up / "bin" / "bash.exe").exists():
            return str(up / "bin" / "bash.exe")
    return None


@pytest.mark.skipif(_bash() is None, reason="needs bash")
def test_the_action_s_scripts_parse_take_inputs_through_env_and_write_outside_the_checkout():
    spec = yaml.safe_load((REPO / "action.yml").read_text(encoding="utf-8"))
    scripts = [s["run"] for s in spec["runs"]["steps"] if "run" in s]
    assert len(scripts) == 4
    for script in scripts:
        assert "${{" not in script, "an input or an output reaches the shell as a variable, never as text"
        r = subprocess.run([_bash(), "-n"], input=script, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    run = next(s for s in scripts if "args=(ci " in s)
    assert re.findall(r'"\$out/[\w.-]+"', run) and not re.search(r"> lynx|--sarif lynx", run)


def _run_action_checks(work: Path, tmp: Path, env: dict) -> list:
    """The action's "Run the checks" script in `work`, with a `lynx` that only
    records its arguments: the arguments it got."""
    spec = yaml.safe_load((REPO / "action.yml").read_text(encoding="utf-8"))
    script = next(s["run"] for s in spec["runs"]["steps"] if s.get("id") == "lynx")
    # A shell function, not a file on PATH: a function comes before any
    # `lynx` installed on the machine, and needs no executable bit (on Linux
    # bash skipped a stub file without one and ran the real Lynx).
    stub = 'lynx() { printf "%s\\n" "$@" > "$RUNNER_TEMP/lynx-args"; echo "{}"; }\n'
    runner = tmp / "runner"
    runner.mkdir(exist_ok=True)
    (runner / "lynx-args").unlink(missing_ok=True)
    full = {**os.environ, "GITHUB_EVENT_NAME": "", "LYNX_PR_BASE": "", "LYNX_BEFORE": "", "LYNX_FAIL_ON": "",
            "LYNX_COVERAGE": "", "LYNX_MIN_COVERAGE": "", "RUNNER_TEMP": str(runner),
            "GITHUB_OUTPUT": str(tmp / "out.txt"), "GITHUB_STEP_SUMMARY": str(tmp / "summary.md"), **env}
    r = subprocess.run([_bash(), "--noprofile", "--norc", "-eo", "pipefail"], input=stub + script, cwd=work,
                       env=full, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return (runner / "lynx-args").read_text(encoding="utf-8").split()


@needs_git
@pytest.mark.skipif(_bash() is None, reason="needs bash")
def test_the_action_finds_its_base_by_hash_in_a_shallow_checkout(tmp_path):
    def git(where, *args):
        return subprocess.run(["git", "-C", str(where), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    origin = tmp_path / "origin"
    origin.mkdir()
    git(origin, "init", "-q", "-b", "main")
    git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    (origin / "a.py").write_text("x = 1\n", encoding="utf-8")
    git(origin, "add", ".")
    git(origin, "commit", "-q", "-m", "one")
    first = git(origin, "rev-parse", "HEAD")
    git(origin, "checkout", "-q", "-b", "feature")
    (origin / "b.py").write_text("y = 2\n", encoding="utf-8")
    git(origin, "add", ".")
    git(origin, "commit", "-q", "-m", "two")
    git(origin, "checkout", "-q", "main")
    (origin / "c.py").write_text("z = 3\n", encoding="utf-8")
    git(origin, "add", ".")
    git(origin, "commit", "-q", "-m", "three")
    base = git(origin, "rev-parse", "HEAD")
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", "feature", origin.as_uri(), str(work)],
                   check=True, capture_output=True)
    assert (work / ".git" / "shallow").exists()

    args = _run_action_checks(work, tmp_path, {"GITHUB_EVENT_NAME": "pull_request", "LYNX_PR_BASE": base})
    assert args[args.index("--base") + 1] == base, "the base commit the event names"
    assert not (work / ".git" / "shallow").exists(), "the history in full"
    git(work, "cat-file", "-e", base + "^{commit}")  # on a branch the checkout had not fetched
    args = _run_action_checks(work, tmp_path, {"GITHUB_EVENT_NAME": "push", "LYNX_BEFORE": "0" * 40})
    assert "--base" not in args, "a new branch has nothing before it"
    args = _run_action_checks(work, tmp_path, {"GITHUB_EVENT_NAME": "push", "LYNX_BEFORE": first})
    assert args[args.index("--base") + 1] == first


_CI_VARS = ("GITHUB_ACTIONS", "GITHUB_EVENT_NAME", "GITHUB_EVENT_PATH", "GITHUB_BASE_REF", "CI_PIPELINE_SOURCE",
            "CI_MERGE_REQUEST_DIFF_BASE_SHA", "CI_MERGE_REQUEST_TARGET_BRANCH_NAME", "CI_COMMIT_BEFORE_SHA")


@needs_git
def test_lynx_ci_takes_the_base_commit_its_ci_names_when_the_clone_has_it(tmp_path, monkeypatch):
    from lynx import ci
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a],  # noqa: E731
                                    check=True, capture_output=True, text=True).stdout.strip()
    run("init", "-q")
    for n in (1, 2):
        (repo / "a.py").write_text(f"x = {n}\n", encoding="utf-8")
        run("add", ".")
        run("commit", "-q", "-m", f"c{n}")
    first, gone, zeros = run("rev-parse", "HEAD~1"), "ab" * 20, "0" * 40
    event = tmp_path / "event.json"

    def base(env: dict, payload: dict = None):
        for var in _CI_VARS:
            monkeypatch.delenv(var, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        if payload is not None:
            event.write_text(json.dumps(payload), encoding="utf-8")
            monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
        return ci.auto_base(str(repo))

    gh = {"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "pull_request", "GITHUB_BASE_REF": "main"}
    assert base(gh, {"pull_request": {"base": {"sha": first}}}) == first, "the event's base, by hash"
    assert base(gh, {"pull_request": {"base": {"sha": gone}}}) == "origin/main", "a commit the clone lacks"
    push = {"GITHUB_ACTIONS": "true", "GITHUB_EVENT_NAME": "push"}
    assert base(push, {"before": first}) == first
    assert base(push, {"before": zeros}) is None, "a new branch"
    assert base(push, {"before": 123}) is None, "an event that does not hold a hash"
    assert base(gh, {"pull_request": {"base": {"sha": "HEAD"}}}) == "origin/main", "a name, not a hash"
    gl = {"CI_PIPELINE_SOURCE": "merge_request_event", "CI_MERGE_REQUEST_TARGET_BRANCH_NAME": "main"}
    assert base({**gl, "CI_MERGE_REQUEST_DIFF_BASE_SHA": first}) == first
    assert base({**gl, "CI_MERGE_REQUEST_DIFF_BASE_SHA": gone}) == "origin/main"
    assert base({"CI_PIPELINE_SOURCE": "push", "CI_COMMIT_BEFORE_SHA": first}) == first
    assert base({"CI_PIPELINE_SOURCE": "push", "CI_COMMIT_BEFORE_SHA": zeros}) is None
    assert base({}) is None, "outside a CI"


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
    assert f'((.body // "") | startswith("{marker}"))' in action, \
        "the action edits the comment the summary marks, no other, and a comment with no body stops nothing"
    assert 'select(.user.login == "github-actions[bot]" and ((.body' in action, \
        "a comment a user wrote with the marker is not the action's to edit"
