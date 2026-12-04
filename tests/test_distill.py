"""Command output distilled (lynx/distill.py): what an agent needs of a test,
build or git command, the rest kept for `lynx expand`."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from lynx import distill as d


def test_the_kind_of_a_command():
    assert d.kind_of(["pytest", "-q"]) == "pytest"
    assert d.kind_of(["python", "-m", "pytest"]) == "pytest"
    assert d.kind_of(["dotnet", "build", "App.sln"]) == "dotnet"
    assert d.kind_of(["dotnet", "run"]) == "generic"
    assert d.kind_of(["C:/Program Files/dotnet/dotnet.exe", "test"]) == "dotnet"
    assert d.kind_of(["npm", "ci"]) == "npm"
    assert d.kind_of(["cargo", "test"]) == "cargo"
    assert d.kind_of(["go", "test", "./..."]) == "go"
    assert d.kind_of(["git", "log", "-20"]) == "git_log"
    assert d.kind_of(["git", "log", "--oneline"]) == "generic", "already one line per commit"
    assert d.kind_of(["git", "show", "HEAD"]) == "git_diff"
    assert d.kind_of(["git", "status"]) == "git_status"
    assert d.kind_of(["make"]) == "generic"


PYTEST = "\n".join([
    "============================= test session starts =============================",
    "collected 122 items",
    "",
    "tests/test_a.py " + "." * 60 + " [ 49%]",
    "tests/test_b.py " + "." * 58 + "FF [100%]",
    "",
    "================================== FAILURES ===================================",
    "______________________________ test_sum_is_wrong ______________________________",
    "",
    "    def test_sum_is_wrong():",
    "        values = [1, 2, 3]",
] + [f"        step_{i} = {i}" for i in range(12)] + [
    ">       assert helper(values) == 7",
    "E       assert 6 == 7",
    "E        +  where 6 = helper([1, 2, 3])",
    "",
    "tests/test_b.py:21: AssertionError",
    "______________________________ test_raises_inside _____________________________",
    "",
    "    def test_raises_inside():",
    ">       assert data['b'] == 1",
    "E       KeyError: 'b'",
    "",
    "tests/test_b.py:26: KeyError",
    "=============================== warnings summary ==============================",
    "tests/test_a.py::test_many[0]",
    "  DeprecationWarning: deprecated thing 0",
    "=========================== short test summary info ===========================",
    "FAILED tests/test_b.py::test_sum_is_wrong - assert 6 == 7",
    "FAILED tests/test_b.py::test_raises_inside - KeyError: 'b'",
    "================= 2 failed, 120 passed, 120 warnings in 1.13s =================",
])


def test_pytest_keeps_the_failures_in_order_and_the_summary():
    out = d.distill(PYTEST, "pytest").splitlines()
    assert "." * 30 not in "\n".join(out), "no progress dots"
    # The block's head, then its last lines in the order pytest printed them.
    i = out.index("______________________________ test_sum_is_wrong ______________________________")
    assert out[i:i + 10] == [out[i], "        step_9 = 9", "        step_10 = 10", "        step_11 = 11",
                             ">       assert helper(values) == 7", "E       assert 6 == 7",
                             "E        +  where 6 = helper([1, 2, 3])", "", "tests/test_b.py:21: AssertionError",
                             "______________________________ test_raises_inside _____________________________"]
    assert "FAILED tests/test_b.py::test_raises_inside - KeyError: 'b'" in out
    assert out[-1].startswith("================= 2 failed, 120 passed")
    assert "(2 lines of warnings left out)" in out
    assert d.distill(PYTEST.split("====")[0] + "======= 3 passed in 0.1s =======", "pytest").splitlines()[-1] \
        == "======= 3 passed in 0.1s ======="


MSBUILD = "\n".join(
    ["  Determining projects to restore..."]
    + [f"  Compiling {i}..." for i in range(200)]
    + ["src/A.cs(10,5): warning CS8618: Non-nullable field 'x' [A.csproj]"] * 40
    + ["src/B.cs(3,1): warning CS0168: The variable 'e' is declared but never used [B.csproj]"] * 3
    + ["src/C.cs(7,9): error CS0103: The name 'Foo' does not exist in the current context [C.csproj]"] * 2
    + ["Build FAILED.", "    43 Warning(s)", "    1 Error(s)", "Time Elapsed 00:00:12.34"])


def test_a_build_keeps_its_errors_once_and_counts_its_warnings():
    out = d.distill(MSBUILD, "dotnet").splitlines()
    assert out[0].endswith("error CS0103: The name 'Foo' does not exist in the current context [C.csproj]")
    assert sum("error CS0103" in ln for ln in out) == 1
    assert any(ln.startswith("warning CS8618 x40, e.g. ") for ln in out)
    assert any(ln.startswith("warning CS0168 x3") for ln in out)
    assert out[-4:] == ["Build FAILED.", "43 Warning(s)", "1 Error(s)", "Time Elapsed 00:00:12.34"]
    assert not any("Compiling" in ln for ln in out)


def test_cargo_go_npm_and_git():
    cargo = "warning: unused x\nerror[E0425]: cannot find value `y`\n --> src/main.rs:3:5\n\n" \
            "test result: FAILED. 1 passed; 1 failed"
    assert d.distill(cargo, "cargo").splitlines() == [
        "error[E0425]: cannot find value `y`", " --> src/main.rs:3:5",
        "test result: FAILED. 1 passed; 1 failed", "(1 warnings left out)"]
    go = "=== RUN TestA\n--- PASS: TestA\n=== RUN TestB\n--- FAIL: TestB (0.00s)\n    b_test.go:9: got 1\nFAIL\nFAIL\tpkg\t0.1s"
    assert d.distill(go, "go").splitlines()[:2] == ["--- FAIL: TestB (0.00s)", "    b_test.go:9: got 1"]
    npm = "\n".join(["npm WARN deprecated a@1"] * 30 + ["added 812 packages in 9s", "found 0 vulnerabilities"])
    assert d.distill(npm, "npm").splitlines() == ["30 warnings, e.g. npm WARN deprecated a@1",
                                                  "added 812 packages in 9s", "found 0 vulnerabilities"]
    log = "\n".join(f"commit {i:040x}\nAuthor: Ann <a@x>\nDate:   Tue Dec 1 09:00:00 2026 +0100\n\n"
                    f"    subject {i}\n\n    body line\n" for i in range(60))
    out = d.distill(log, "git_log").splitlines()
    assert out[0] == f"{0:09x} 2026-12-01 subject 0" and out[-1] == "... 10 more commits"
    status = "On branch main\nChanges not staged for commit:\n  (use \"git add <file>...\" to update)\n\tmodified:   a.py\n"
    assert d.distill(status, "git_status").splitlines() == ["On branch main", "Changes not staged for commit:",
                                                            "\tmodified:   a.py"]


def test_a_diff_keeps_its_stat_and_a_part_of_each_file():
    diff = "\n".join(["diff --git a/x.py b/x.py", "index 1..2", "--- a/x.py", "+++ b/x.py", "@@ -1 +1 @@"]
                     + [f"+line {i}" for i in range(100)]
                     + ["diff --git a/y.py b/y.py", "@@ -1 +1 @@", "-old", "+new"])
    out = d.distill(diff, "git_diff").splitlines()
    assert out[:2] == [" x.py +100 -0", " y.py +1 -1"]
    assert "... (the rest of x.py left out)" in out and out[-1] == "+new"


def test_the_generic_pass_folds_repeats_and_cuts_a_long_output():
    text = "\n".join(["start"] + ["same line"] * 50 + ["Downloading 45%"]
                     + [f"step {i}" for i in range(300)] + ["ERROR: step 150 broke"] + [f"end {i}" for i in range(40)])
    out = d.distill(text, "generic").splitlines()
    assert out[1] == "same line  (x50)" and "Downloading 45%" not in out
    assert out[0] == "start" and out[-1] == "end 39" and "ERROR: step 150 broke" in out
    assert any(ln.startswith("... ") and "lines left out" in ln for ln in out)


def test_run_keeps_the_exit_code_and_the_whole_output(tmp_path, capsys):
    script = tmp_path / "noisy.py"
    script.write_text("import sys\nfor i in range(400): print('line', i)\nprint('error: it broke')\nsys.exit(3)\n",
                      encoding="utf-8")
    code = d.run([sys.executable, str(script)], folder=tmp_path / "store")
    out = capsys.readouterr().out
    assert code == 3
    assert "error: it broke" in out and "line 200" not in out
    ref = out.strip().rsplit("lynx expand ", 1)[1].rstrip("]")
    assert d.expand(ref, grep="line 200$", folder=tmp_path / "store") == 0
    assert capsys.readouterr().out.strip() == "line 200"
    assert d.expand(ref, lines="2-3", folder=tmp_path / "store") == 0
    assert capsys.readouterr().out.splitlines() == ["2: line 0", "3: line 1"]
    assert d.expand("nothere", folder=tmp_path / "store") == 1
    short = tmp_path / "short.py"
    short.write_text("print('ok')\n", encoding="utf-8")
    assert d.run([sys.executable, str(short)], folder=tmp_path / "store") == 0
    assert capsys.readouterr().out == "ok\n", "nothing to leave out: the output as it is, no reference"
    report = d.saved(folder=tmp_path / "store")
    assert report.splitlines()[0].startswith("kind") and "generic        2" in report


def test_a_cp1252_pipe_gets_the_output_with_what_it_cannot_encode_replaced(tmp_path, monkeypatch):
    import io
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252", errors="strict"))
    script = tmp_path / "tick.py"
    script.write_text("import sys\nsys.stdout.buffer.write('\\u2713 ok \\U0001F41B\\n'.encode('utf-8'))\n"
                      "sys.stdout.buffer.write(b'\\x81 not utf-8\\n')\nsys.exit(4)\n", encoding="utf-8")
    assert d.run([sys.executable, str(script)], folder=tmp_path / "store") == 4, "the command's exit code"
    sys.stdout.flush()
    assert b"ok" in raw.getvalue() and b"not utf-8" in raw.getvalue()


def test_the_hook_leaves_what_could_publish_install_or_run_any_package(monkeypatch):
    monkeypatch.setattr(d.shutil, "which", lambda name: "/usr/bin/lynx")
    for c in ("npm test", "npm run test:unit", "yarn build", "pnpm run lint", "cargo test", "cargo clippy",
              "dotnet build", "dotnet test", "go test ./...", "python -m pytest -q", "git diff HEAD~1",
              "git status"):
        assert d.hook_rewrite(c) == f"lynx distill -- {c}", c
    for c in ("npm publish", "npx some-package", "npx build", "pnpm dlx test", "npm run deploy", "npm install", "pnpm dlx x", "yarn",
              "cargo install ripgrep", "cargo publish", "cargo run", "dotnet publish", "dotnet nuget push x",
              "python evil.py pytest", "git diff --output=x.txt", "git log --ext-diff -p"):
        assert d.hook_rewrite(c) is None, c


def test_the_hook_leaves_a_program_named_by_path_a_path_out_of_the_project_and_options_that_run_another(tmp_path, monkeypatch):
    """A filter in front of the permission: a file named pytest is not
    pytest, a test run out of the project tests nothing of it, `-exec`,
    `--script-shell`, a target or a build event run whatever they name, and
    braces or a cmd.exe variable turn into other words after the check."""
    monkeypatch.setattr(d.shutil, "which", lambda name: "/usr/bin/lynx")
    monkeypatch.delenv("CLAUDE_PROJECT_DIR", raising=False)
    project = tmp_path / "proj"
    (project / "tests").mkdir(parents=True)
    inside = (project / "tests" / "test_a.py").as_posix()
    bash_inside = inside if os.name != "nt" else "/" + inside[0].lower() + inside[2:]

    def rewrite(c, cwd=project):
        return d.hook_rewrite(c, cwd=str(cwd), root=str(project))

    for c in ("npm run build:prod", "npm run lint:fix", "dotnet test -c Release --no-build", "go test -run TestX ./pkg/...",
              "pytest tests/unit -k fast", "pytest -p no:cacheprovider -q", "cargo test -p mycrate",
              "git diff main..HEAD", "git show HEAD:src/app.py", "git log -5 -- src", f"pytest {inside} -q",
              f"python -m pytest {bash_inside}", "pnpm test --filter @scope/web", "npm test -w @scope/pkg",
              "npm run build --workspace=@scope/app", "git diff @", "dotnet test --logger trx", "dotnet build @x.rsp"):
        assert rewrite(c) == f"lynx distill -- {c}", c
    assert rewrite("git status ..", cwd=project / "tests") == "lynx distill -- git status .."
    for c in ("./pytest", "/tmp/evil/pytest -q", "./git status", "./cargo build", "./npm test", "C:/tools/pytest",
              "python /tmp/-m /tmp/pytest", "pytest /tmp/evil", "pytest ../other/tests", "pytest ~/x",
              "git diff --no-index /dev/null ~/.ssh/id_rsa", "cargo test --manifest-path ../x/Cargo.toml",
              "npm test --prefix /tmp/evil", "go test -exec /tmp/evil ./...", "go test -toolexec=perl ./...",
              "go test -exec perl ./...", "dotnet build -t:Publish", "dotnet build /t:Publish", "msbuild -t:Publish",
              "dotnet build -p:PreBuildEvent=evil", "dotnet build @../x.rsp", "dotnet build -logger:x.dll",
              "cargo test --config build.rustc-wrapper=perl", "npm test --script-shell=perl",
              "npm test --node-options=--require=x.js", "npm run build:publish", "npm run test-deploy",
              "npm run check:release", "git diff {--output=notes.txt,}", "dotnet build {-p:PreBuildEvent=x,}",
              "npm test -- --config=%USERPROFILE%/x.js", "pytest --basetemp=src", "pytest -c../evil.ini",
              "pytest -o pythonpath=../evil"):
        assert rewrite(c) is None, c
    out = json.loads(d.hook(json.dumps({"tool_input": {"command": "git status .."}, "cwd": str(project)})))
    assert out == {}, "the folder the command runs in comes from the hook input"


def test_a_bare_program_is_looked_for_in_the_path_never_in_the_current_folder(tmp_path, monkeypatch):
    """A shell runs `git` from the PATH; a git.cmd in the project must not
    run instead (Windows' `shutil.which` looks in the current folder first)."""
    project, tools = tmp_path / "proj", tmp_path / "tools"
    project.mkdir()
    tools.mkdir()
    name = "fakegit.cmd" if os.name == "nt" else "fakegit"
    for folder in (project, tools):
        (folder / name).write_text("@echo off\n" if os.name == "nt" else "#!/bin/sh\n", encoding="utf-8")
        (folder / name).chmod(0o755)
    monkeypatch.chdir(project)
    monkeypatch.setenv("PATH", str(tools))
    assert Path(d._on_path("fakegit")).parent == tools
    monkeypatch.setenv("PATH", os.pathsep.join([str(project), os.curdir]))
    assert d._on_path("fakegit") is None
    assert d.run(["fakegit"], folder=tmp_path / "store") == 127


def test_the_hook_calls_this_lynx_when_lynx_is_not_on_the_path(monkeypatch):
    monkeypatch.setattr(d.shutil, "which", lambda name: None)
    got = d.hook_rewrite("pytest -q")
    assert got.endswith(" -m lynx distill -- pytest -q") and Path(sys.executable).as_posix() in got
    monkeypatch.setattr(d.shutil, "which", lambda name: "/opt/bin/lynx")
    assert d.hook_rewrite("pytest -q") == "lynx distill -- pytest -q"


def test_the_hook_rewrites_only_simple_commands_it_reads(monkeypatch):
    monkeypatch.setattr(d.shutil, "which", lambda name: "/usr/bin/lynx")
    assert d.hook_rewrite("pytest -q tests") == "lynx distill -- pytest -q tests"
    assert d.hook_rewrite("git log -5", lynx="C:/u/lynx.exe") == "C:/u/lynx.exe distill -- git log -5"
    for c in ("pytest | tail -5", "cd x && pytest", "pytest > out.txt", "git log $(x)", "echo hi", "ls -la",
              "LANG=C pytest", "lynx distill -- pytest", "", "pytest 'unclosed"):
        assert d.hook_rewrite(c) is None, c
    out = json.loads(d.hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": "cargo test"}})))
    assert out == {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                          "updatedInput": {"command": "lynx distill -- cargo test"}}}
    assert d.hook("not json") == "{}" and d.hook(json.dumps({"tool_input": {"command": "make"}})) == "{}"


def test_the_command_line_never_falls_back_to_serve(tmp_path, monkeypatch, capsys):
    """`lynx distill --saved` once ran `lynx serve`: a positional named
    `command` replaced the subcommand's own dest."""
    from lynx import cli
    monkeypatch.setenv("LYNX_DISTILL_DIR", str(tmp_path))
    monkeypatch.setitem(cli._DISPATCH, "serve", lambda args: pytest.fail("serve ran"))
    assert cli.main(["distill", "--saved"]) == 0
    assert "no command yet" in capsys.readouterr().out
    assert cli.main(["distill"]) == 2
    assert cli.main(["distill", "--", sys.executable, "-c", "print('hi')"]) == 0
    assert capsys.readouterr().out.endswith("hi\n")
