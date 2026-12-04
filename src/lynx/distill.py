"""Command output, distilled for an agent: errors first, the summary, and the
rest kept on disk.

An agent that runs a test suite or a build reads every line it prints:
progress dots, passing tests, the same warning three hundred times, the
download bars of a package manager. It needs the failures, the errors and
the last line. `lynx distill -- <command>` runs the command, keeps its exit
code, prints what matters for its kind of output, and saves the whole of it
under a short reference that `lynx expand <ref>` prints back (or a range of
it, or the lines matching a pattern): nothing is lost, it is one command
away.

Kinds read: pytest, dotnet build / test and msbuild, npm / pnpm / yarn,
cargo, go test, git log, git diff, git status; anything else gets the
generic pass (repeated lines folded, progress lines dropped, the head, the
error lines and the tail of a long output).

Standard library only, and nothing of Lynx is imported: it runs in front of
every command it wraps.
"""
from __future__ import annotations

import hashlib
import json
import shlex
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence

KEEP_DAYS = 7
LONG = 120            # a generic output longer than this is cut to its head, errors and tail
HEAD = TAIL = 30
MAX_ERRORS = 60
MAX_BLOCK = 25        # lines kept of one failure or error block
# Below this saving the output is printed as it is, with no reference.
MIN_SAVED_SHARE = 0.2
MIN_SAVED_CHARS = 200
_PROGRESS = re.compile(r"(\d{1,3}%|\[[#=>\- .]{4,}\]|\.{6,}|^\s*[|/\\-]\s*$)")
_ERRORISH = re.compile(r"(?i)\b(error|errors|failed|failure|fatal|exception|traceback|panic|assert)\b")


def store_dir() -> Path:
    env = os.environ.get("LYNX_DISTILL_DIR")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
    return Path(base or Path.home() / ".cache") / "lynx" / "distill"


# ----------------------------------------------------------------------
# which kind of output
# ----------------------------------------------------------------------

def kind_of(argv: Sequence[str]) -> str:
    words = [os.path.basename(a).lower().removesuffix(".exe").removesuffix(".cmd") for a in argv[:4]]
    if not words:
        return "generic"
    w0 = words[0]
    rest = words[1:]
    if w0 in ("pytest", "py.test") or (w0 in ("python", "python3", "py") and "pytest" in rest):
        return "pytest"
    if w0 == "dotnet" and rest[:1] in (["build"], ["test"], ["msbuild"], ["publish"], ["pack"], ["restore"]):
        return "dotnet"
    if w0 == "msbuild":
        return "dotnet"
    if w0 in ("npm", "pnpm", "yarn", "npx"):
        return "npm"
    if w0 == "cargo":
        return "cargo"
    if w0 == "go" and rest[:1] == ["test"]:
        return "go"
    if w0 == "git" and rest:
        sub = rest[0]
        if sub == "log" and not any(a.startswith(("--oneline", "--format", "--pretty")) for a in argv):
            return "git_log"
        if sub in ("diff", "show"):
            return "git_diff"
        if sub == "status":
            return "git_status"
    return "generic"


# ----------------------------------------------------------------------
# the filters: lines in, lines out
# ----------------------------------------------------------------------

def _fold(lines: List[str]) -> List[str]:
    """Consecutive identical lines as one, with how many."""
    out, prev, n = [], None, 0
    for line in lines + [None]:
        if line == prev:
            n += 1
            continue
        if prev is not None:
            out.append(prev if n == 1 else f"{prev}  (x{n})")
        prev, n = line, 1
    return out


def generic(lines: List[str]) -> List[str]:
    lines = [ln for ln in _fold([ln.rstrip() for ln in lines]) if not _PROGRESS.search(ln) or _ERRORISH.search(ln)]
    if len(lines) <= LONG:
        return lines
    head, tail = lines[:HEAD], lines[-TAIL:]
    middle = [ln for ln in lines[HEAD:-TAIL] if _ERRORISH.search(ln)][:MAX_ERRORS]
    skipped = len(lines) - len(head) - len(tail) - len(middle)
    return head + [f"... {skipped} lines left out (lynx expand shows them)"] + middle + tail


_PYTEST_SECTION = re.compile(r"^=+ (.+?) =+$")
_PYTEST_FAIL_HEAD = re.compile(r"^_{3,} (.+?) _{3,}$")


def pytest(lines: List[str]) -> List[str]:
    sections: dict = {}
    current = "progress"
    for ln in lines:
        m = _PYTEST_SECTION.match(ln.strip())
        if m:
            current = m.group(1).lower()
            sections.setdefault(current, []).append(ln)
            continue
        sections.setdefault(current, []).append(ln)
    out = []
    for name in ("failures", "errors"):
        block = sections.get(name)
        if not block:
            continue
        out.append(block[0])
        cases, case = [], None
        for ln in block[1:]:
            if _PYTEST_FAIL_HEAD.match(ln.strip()):
                case = [ln]
                cases.append(case)
            elif case is not None:
                case.append(ln)
        for c in cases:
            # The failing line, the E lines and where it failed, plus the
            # end of the block, in the order pytest printed them.
            last = len(c) - 8
            keep = [ln for i, ln in enumerate(c) if i == 0 or i >= last or ln.startswith(("E ", ">"))
                    or re.match(r"^\S+:\d+:", ln)]
            out += keep[:MAX_BLOCK]
    summary = sections.get("short test summary info")
    if summary:
        out += summary[:MAX_ERRORS]
    warnings = sections.get("warnings summary")
    if warnings:
        out.append(f"({len(warnings) - 1} lines of warnings left out)")
    last = [ln for ln in lines if _PYTEST_SECTION.match(ln.strip()) and re.search(r"\b(passed|failed|error|no tests)\b", ln)]
    if last:
        out.append(last[-1])
    return out or generic(lines)


_MS_ERROR = re.compile(r":\s*error\s+([A-Z]+\d+)\s*:", re.I)
_MS_WARN = re.compile(r":\s*warning\s+([A-Z]+\d+)\s*:", re.I)


def dotnet(lines: List[str]) -> List[str]:
    errors, warn_codes, warn_first, out_tail = [], Counter(), {}, []
    failed_tests = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if _MS_ERROR.search(s):
            if s not in errors:
                errors.append(s)
        elif _MS_WARN.search(s):
            code = _MS_WARN.search(s).group(1).upper()
            warn_codes[code] += 1
            warn_first.setdefault(code, s)
        elif s.startswith("Failed ") or s.startswith("X "):
            failed_tests.append(s)
            failed_tests += [x.rstrip() for x in lines[i + 1:i + 8] if x.strip()]
        elif re.match(r"^(Build succeeded|Build FAILED|\d+ Warning\(s\)|\d+ Error\(s\)|Time Elapsed|"
                      r"Passed!|Failed!|Total tests|Test Run|Restored|Determining)", s):
            out_tail.append(s)
    out = errors[:MAX_ERRORS] + failed_tests[:MAX_ERRORS * 2]
    for code, n in warn_codes.most_common(5):
        out.append(f"warning {code} x{n}, e.g. {warn_first[code]}")
    if len(warn_codes) > 5:
        out.append(f"({len(warn_codes) - 5} more warning codes, {sum(warn_codes.values())} warnings in all)")
    return out + out_tail or generic(lines)


def npm(lines: List[str]) -> List[str]:
    errors = [ln.rstrip() for ln in lines if re.search(r"(npm ERR!|ERR_|\berror\b|Error:)", ln, re.I)]
    warns = Counter(re.sub(r"\s+", " ", ln.strip())[:120] for ln in lines if re.search(r"\bWARN\b", ln))
    keep = [ln.rstrip() for ln in lines
            if re.search(r"(added \d+ packages|removed \d+|changed \d+|up to date|found \d+ vulnerab|"
                         r"\d+ vulnerabilit|Done in|Tests?:|Test Suites:|passed|failed)", ln, re.I)]
    out = _fold(errors)[:MAX_ERRORS]
    if warns:
        out.append(f"{sum(warns.values())} warnings, e.g. {next(iter(warns))}")
    out += [k for k in keep if k not in out]
    return out or generic(lines)


def cargo(lines: List[str]) -> List[str]:
    out, i, warnings = [], 0, 0
    while i < len(lines):
        ln = lines[i]
        if re.match(r"^error(\[E\d+\])?:", ln):
            block = [ln.rstrip()]
            i += 1
            while i < len(lines) and lines[i].strip() and len(block) < MAX_BLOCK:
                block.append(lines[i].rstrip())
                i += 1
            out += block
            continue
        if ln.startswith("warning:"):
            warnings += 1
        elif re.match(r"^\s*(test result:|Finished|error: could not compile|---- .* stdout ----|failures:)", ln):
            out.append(ln.rstrip())
        i += 1
    if warnings:
        out.append(f"({warnings} warnings left out)")
    return out or generic(lines)


def go(lines: List[str]) -> List[str]:
    out, keep_after = [], 0
    for ln in lines:
        if re.match(r"^\s*(--- FAIL|FAIL|panic:|ok\s|PASS$)", ln):
            out.append(ln.rstrip())
            keep_after = 10 if "FAIL" in ln or "panic" in ln else 0
        elif keep_after and ln.strip():
            out.append(ln.rstrip())
            keep_after -= 1
    return out or generic(lines)


def git_log(lines: List[str], limit: int = 50) -> List[str]:
    out, sha, date = [], None, ""
    want_subject = False
    for ln in lines:
        if ln.startswith("commit "):
            sha, want_subject = ln.split()[1][:9], False
        elif ln.startswith("Date:"):
            m = re.search(r"(\w{3} \w{3} \d+ [\d:]+ \d{4})", ln)
            date = ln[5:].strip()
            if m:
                try:
                    date = time.strftime("%Y-%m-%d", time.strptime(m.group(1), "%a %b %d %H:%M:%S %Y"))
                except ValueError:
                    pass
            want_subject = True
        elif want_subject and ln.startswith("    ") and sha:
            out.append(f"{sha} {date} {ln.strip()}")
            want_subject = False
    if len(out) > limit:
        out = out[:limit] + [f"... {len(out) - limit} more commits"]
    return out or generic(lines)


def git_diff(lines: List[str], per_file: int = 60, total: int = 400) -> List[str]:
    out, files, current, n = [], [], None, 0
    for ln in lines:
        if ln.startswith("diff --git"):
            current = {"name": ln.split(" b/", 1)[-1], "plus": 0, "minus": 0}
            files.append(current)
            n = 0
            out.append(ln)
            continue
        if current is not None:
            if ln.startswith("+") and not ln.startswith("+++"):
                current["plus"] += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                current["minus"] += 1
        if ln.startswith(("index ", "--- ", "+++ ")):
            continue
        n += 1
        if n <= per_file:
            out.append(ln)
        elif n == per_file + 1:
            out.append(f"... (the rest of {current['name'] if current else 'this file'} left out)")
    if len(out) > total:
        out = out[:total] + [f"... {len(out) - total} more lines left out"]
    stat = [f" {f['name']} +{f['plus']} -{f['minus']}" for f in files]
    return (stat + [""] + out) if files else generic(lines)


def git_status(lines: List[str]) -> List[str]:
    return [ln.rstrip() for ln in lines if ln.strip() and not ln.strip().startswith("(use ")]


FILTERS = {"pytest": pytest, "dotnet": dotnet, "npm": npm, "cargo": cargo, "go": go, "git_log": git_log,
           "git_diff": git_diff, "git_status": git_status, "generic": generic}


def distill(text: str, kind: str) -> str:
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(FILTERS.get(kind, generic)(lines))


# ----------------------------------------------------------------------
# running a command, and what is kept
# ----------------------------------------------------------------------

def _prune(folder: Path, now: float) -> None:
    try:
        for p in folder.glob("*.log"):
            if now - p.stat().st_mtime > KEEP_DAYS * 86400:
                p.unlink()
    except OSError:
        pass


def save(text: str, argv: Sequence[str], folder: Optional[Path] = None) -> str:
    folder = folder or store_dir()
    folder.mkdir(parents=True, exist_ok=True)
    now = time.time()
    ref = hashlib.sha1(f"{now}{' '.join(argv)}".encode("utf-8", "replace")).hexdigest()[:8]
    with open(folder / f"{ref}.log", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"$ {' '.join(argv)}\n{text}")
    _prune(folder, now)
    return ref


def ledger(kind: str, argv: Sequence[str], chars_in: int, chars_out: int, code: int,
           folder: Optional[Path] = None) -> None:
    folder = folder or store_dir()
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "ledger.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": int(time.time()), "kind": kind, "cmd": os.path.basename(argv[0]) if argv else "",
                             "in": chars_in, "out": chars_out, "exit": code}) + "\n")


def _printable_stdout() -> None:
    """A pipe on Windows writes in the code page (cp1252), which has no `✓`,
    no emoji and no `�` of a byte the command's output could not decode: such
    a character is replaced, instead of a traceback and the command's exit
    code lost."""
    try:
        sys.stdout.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass


def _on_path(name: str) -> Optional[str]:
    """Where a shell finds a program named bare: in the PATH, never in the
    current folder. On Windows `shutil.which` looks there first (before
    Python 3.12, whatever NoDefaultCurrentDirectoryInExePath says), so a
    git.cmd in the project ran for `git`."""
    exts = [""]
    if os.name == "nt":
        pathext = [e.lower() for e in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(os.pathsep) if e]
        exts = ([""] if os.path.splitext(name)[1].lower() in pathext else []) + pathext
    here = os.path.normcase(os.path.realpath(os.getcwd()))
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        folder = folder.strip('"')
        if not folder or folder == os.curdir or os.path.normcase(os.path.realpath(folder)) == here:
            continue
        for ext in exts:
            candidate = os.path.join(folder, name + ext)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
    return None


def run(argv: Sequence[str], folder: Optional[Path] = None) -> int:
    """Run `argv`, print its distilled output and where the rest is, and
    return its exit code."""
    _printable_stdout()
    if not argv:
        print("usage: lynx distill -- <command> [args...]", file=sys.stderr)
        return 2
    exe = shutil.which(argv[0]) if re.search(r"[/\\:]", argv[0]) else _on_path(argv[0])
    if exe is None:
        print(f"lynx distill: {argv[0]} is not on the PATH", file=sys.stderr)
        return 127
    try:
        proc = subprocess.run([exe, *argv[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as e:
        print(f"lynx distill: cannot run {argv[0]}: {e}", file=sys.stderr)
        return 127
    text = proc.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
    kind = kind_of(argv)
    short = distill(text, kind)
    if len(text) - len(short) < max(MIN_SAVED_CHARS, MIN_SAVED_SHARE * len(text)):
        sys.stdout.write(text)
        ledger(kind, argv, len(text), len(text), proc.returncode, folder)
        return proc.returncode
    ref = save(text, argv, folder)
    ledger(kind, argv, len(text), len(short), proc.returncode, folder)
    print(short)
    print(f"[lynx distill: {kind}, exit {proc.returncode}; {len(text):,} characters shown as {len(short):,}; "
          f"the whole output: lynx expand {ref}]")
    return proc.returncode


def expand(ref: str, *, lines: str = "", grep: str = "", folder: Optional[Path] = None) -> int:
    _printable_stdout()
    path = (folder or store_dir()) / f"{ref}.log"
    if not path.exists():
        print(f"lynx expand: no output saved as {ref!r} (kept {KEEP_DAYS} days)", file=sys.stderr)
        return 1
    rows = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if lines:
        m = re.match(r"^(\d+)?-(\d+)?$", lines) or re.match(r"^(\d+)()$", lines)
        if m:
            a = int(m.group(1) or 1)
            b = int(m.group(2) or len(rows)) if "-" in lines else a
            rows = [f"{i}: {r}" for i, r in enumerate(rows, 1) if a <= i <= b]
    if grep:
        rx = re.compile(grep)
        rows = [r for r in rows if rx.search(r)]
    print("\n".join(rows))
    return 0


def saved(folder: Optional[Path] = None) -> str:
    path = (folder or store_dir()) / "ledger.jsonl"
    if not path.exists():
        return "lynx distill has run no command yet."
    per: dict = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        k = per.setdefault(r.get("kind", "?"), [0, 0, 0])
        k[0] += 1
        k[1] += int(r.get("in", 0))
        k[2] += int(r.get("out", 0))
    lines = ["kind        runs  characters in  shown  saved"]
    total_in = total_out = 0
    for kind, (n, a, b) in sorted(per.items(), key=lambda kv: -(kv[1][1] - kv[1][2])):
        lines.append(f"{kind:<10} {n:>5} {a:>14,} {b:>6,} {round(100 * (1 - b / a)) if a else 0:>4}%")
        total_in, total_out = total_in + a, total_out + b
    lines.append(f"all        {sum(v[0] for v in per.values()):>5} {total_in:>14,} {total_out:>6,} "
                 f"{round(100 * (1 - total_out / total_in)) if total_in else 0:>4}%")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# the optional Claude Code hook
# ----------------------------------------------------------------------

# A simple command: no pipe, list, redirection or substitution, which would
# make "the command's output" something else, and nothing a shell turns into
# other words after this check: braces (bash reads `{--output=x,}` as
# `--output=x`) or a cmd.exe variable (`%USERPROFILE%`, expanded where npm
# runs through its .cmd shim).
_SIMPLE = re.compile(r"^[^|&;<>`$(){}%\n]*$")


# A program named by a path (`./pytest`, `/tmp/x/git`) is whatever that file
# is: only a bare name, as PATH finds it, is the tool.
_BARE = re.compile(r"[a-z0-9][a-z0-9_.+-]*", re.I)

# `npm run` scripts: one that tests, builds or checks, under a name that does
# not also say it ships (`build:publish`, `test-deploy`).
_RUN_SCRIPTS = re.compile(r"(?:test|build|lint|check|typecheck)(?:[:_-][a-z0-9:_-]*)?")
_SHIPS = re.compile(r"publish|deploy|release|upload|push|ship")

# Options that run something else in the tool's place (another program or a
# shell, a target or a build event), or that delete what they name (pytest
# empties its --basetemp).
_REFUSED = {
    "pytest": {"basetemp"},
    "go": {"exec", "toolexec"},
    "cargo": {"config"},
    "npm": {"script-shell", "node-options", "shell"},
    "dotnet": {"t", "target", "p", "property", "rp", "restoreproperty"},
}
# A build loads a logger library; `dotnet test --logger trx` only names one.
_BUILD_LOGGERS = {"l", "logger", "dl", "distributedlogger"}


def _option_name(arg: str) -> str:
    return re.split(r"[=:]", arg.lstrip("-/"), maxsplit=1)[0].lower()


def _within(path: str, root: str) -> bool:
    root = os.path.normcase(os.path.realpath(root))
    try:
        return os.path.commonpath([os.path.normcase(path), root]) == root
    except ValueError:  # another drive
        return False


def _leaves_project(arg: str, here: str, root: str, files_at: bool) -> bool:
    """A path out of the project, as an argument, an option's value or what
    follows `name=`: one from the home folder, or one that, read from the
    command's folder, lands outside the project's. What the tool runs, reads
    or writes there is no test or build of this project. `@file` is a file
    of arguments only for the tools that read one (`files_at`); elsewhere
    `@scope/pkg` is a package."""
    from .read_guard import _native
    if arg.startswith("-"):
        m = re.match(r"-+[^=:]*[=:](.*)", arg)
        values = m.group(1).split(",") if m else ([arg[2:]] if not arg.startswith("--") and len(arg) > 2 else [])
    else:
        values = [arg, arg.split("=", 1)[1]] if "=" in arg else [arg]
    for v in values:
        if v.startswith("@"):
            if not files_at:
                continue
            v = v[1:]
        if v.startswith("~"):
            return True
        if not v:
            continue
        try:
            full = os.path.realpath(os.path.join(here, _native(v)))
        except (OSError, ValueError):
            continue
        if not _within(full, root):
            return True
    return False


def _hook_safe(argv: Sequence[str], here: Optional[str] = None, root: Optional[str] = None) -> bool:
    """A test, a build or a read of git: what the hook may rewrite. A
    command that publishes, installs or runs any package (`npm publish`,
    `npx`, `cargo install`) is left as it is, and so is one that names a
    program by its path, reaches out of the project (`root`, read from the
    command's folder `here`) or swaps in another program through an option
    (`go test -exec`, `npm test --script-shell`).

    A filter, not a sandbox: a test runs the project's code, and a tool has
    more options than any list. The permission is what guards, one rule per
    command as without the hook (`Bash(lynx distill -- pytest:*)`), never
    `Bash(lynx distill:*)`, which would let through whatever passes here."""
    if not _BARE.fullmatch(argv[0]):
        return False
    here = here or os.getcwd()
    root = root or here
    w0 = argv[0].lower().removesuffix(".exe").removesuffix(".cmd")
    rest = [a.lower() for a in argv[1:]]
    sub = rest[0] if rest else ""
    kind = kind_of(argv)
    if any(_leaves_project(a, here, root, files_at=kind in ("dotnet", "pytest")) for a in argv[1:]):
        return False
    refused = _REFUSED.get(kind, set())
    if kind == "dotnet" and (w0 == "msbuild" or sub == "build"):
        refused = refused | _BUILD_LOGGERS
    if any(a.startswith(("-", "/")) and _option_name(a) in refused for a in argv[1:]):
        return False
    if kind == "pytest":
        return w0 in ("pytest", "py.test") or rest[:2] == ["-m", "pytest"]
    if kind == "go":
        return True
    if kind.startswith("git_"):
        return not any(a.startswith(("--output", "--ext-diff", "-o")) for a in argv[2:])
    if kind == "dotnet":
        return w0 == "msbuild" or sub in ("build", "test")
    if kind == "cargo":
        return sub in ("build", "test", "check", "clippy", "bench")
    if kind == "npm":
        if w0 == "npx" or sub in ("dlx", "exec", "x"):
            return False
        if sub in ("test", "t", "build", "lint"):
            return True
        return (sub in ("run", "run-script") and len(rest) > 1
                and bool(_RUN_SCRIPTS.fullmatch(rest[1])) and not _SHIPS.search(rest[1]))
    return False


def lynx_command() -> str:
    """How a rewritten command calls this Lynx: `lynx` when it is on PATH,
    which the rules `Bash(lynx distill -- <command>:*)` match, else this
    interpreter with `-m lynx` (a command they do not match, so it is
    asked)."""
    if shutil.which("lynx"):
        return "lynx"
    return f"{shlex.quote(Path(sys.executable).as_posix())} -m lynx"


def hook_rewrite(command: str, lynx: Optional[str] = None, cwd: Optional[str] = None,
                 root: Optional[str] = None) -> Optional[str]:
    """The command run through `lynx distill`, or None when it is not a
    simple test, build or git read distill reads (anything else runs as it
    is). `cwd` is the folder the command runs in, `root` the project's
    (Claude Code's CLAUDE_PROJECT_DIR), both the current folder by default."""
    c = (command or "").strip()
    if not c or not _SIMPLE.match(c):
        return None
    try:
        argv = shlex.split(c, posix=True)
    except ValueError:
        return None
    # An assignment first (`LANG=C pytest`) is no kind distill reads either.
    if not argv or os.path.basename(argv[0]).lower().startswith("lynx"):
        return None
    here = cwd or os.getcwd()
    if kind_of(argv) == "generic" or not _hook_safe(argv, here, root or os.environ.get("CLAUDE_PROJECT_DIR") or here):
        return None
    return f"{lynx or lynx_command()} distill -- {c}"


def hook(stdin_text: str, lynx: Optional[str] = None) -> str:
    """Claude Code's PreToolUse hook on Bash (type command): the hook input
    on stdin, the hook JSON out. The command it rewrites needs a permission
    of its own (`Bash(lynx distill -- pytest:*)`, one per command), and auto
    mode refuses a command a hook changed (probed 2026-12-01): the hook is
    opt-in for that reason."""
    try:
        data = json.loads(stdin_text or "{}")
        command = ((data.get("tool_input") or {}).get("command")) or ""
        cwd = data.get("cwd") or None
    except (ValueError, AttributeError):
        return "{}"
    new = hook_rewrite(command, lynx, cwd=cwd)
    if not new:
        return "{}"
    return json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "updatedInput": {"command": new}}})
