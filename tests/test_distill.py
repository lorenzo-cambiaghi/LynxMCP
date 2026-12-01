"""Command output distilled (lynx/distill.py): what an agent needs of a test,
build or git command, the rest kept for `lynx expand`."""
from __future__ import annotations

import json
import sys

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


def test_the_hook_rewrites_only_simple_commands_it_reads():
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
