"""Secrets and risky patterns in a source, in its tree and in its history.

Secrets: cloud and service keys with a shape of their own (AWS, GitHub,
GitLab, Slack, Google, Stripe, Anthropic, OpenAI, npm, Azure storage),
private keys, credentials written into a URL, and a password, token or key
assigned a literal that looks like one (long enough, varied enough, not a
placeholder). A value is never printed, not a character of it nor its
length.

A line that says `nosec`, `gitleaks:allow`, `lynx:allow` or `pragma:
allowlist secret` is skipped, and counted. A baseline file holds the
fingerprints of secrets already known (rule and value, not place, so a
moved file keeps them): those are listed apart and do not fail a check.

The tree is what git tracks, plus what it would add (its ignore rules
apply: a `.env` git ignores is where a secret belongs); out of a git
repository, every text file but the usual build and package folders.
With history, every line every commit added, on every branch, and whether
the secret is still in the tree: one only in the history was pushed all the
same, and is rotated, not deleted.

Risky patterns are hints, by language: eval and exec, pickle and unsafe
YAML, a shell command line, SQL built from strings, TLS checks turned off,
HTML written from strings, MD5 and SHA-1, BinaryFormatter and type-named
JSON. A comment is not code.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Iterable, Optional

BASELINE = ".lynx-secrets-baseline.json"
MAX_BYTES = 2_000_000
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "Library", "Temp", "obj", "Logs",
             ".idea", ".vs", "dist", "build", ".tox", ".mypy_cache", ".pytest_cache"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".bmp", ".tga", ".psd", ".exr", ".hdr", ".dds", ".zip",
              ".gz", ".7z", ".rar", ".tar", ".pdf", ".dll", ".exe", ".so", ".dylib", ".bin", ".fbx", ".obj",
              ".wav", ".mp3", ".ogg", ".mp4", ".mov", ".ttf", ".otf", ".woff", ".woff2", ".unitypackage",
              ".asset", ".prefab", ".unity", ".mat", ".anim", ".controller", ".meta", ".onnx", ".pyc", ".sqlite"}
ALLOW = re.compile(r"nosec|gitleaks:allow|lynx:allow|pragma:\s*allowlist secret", re.I)

# id -> (name, pattern with the value in group "v", the words a line must hold to be read)
RULES = {
    "aws_access_key": ("AWS access key", r"\b(?P<v>(?:AKIA|ASIA|ABIA|ACCA)[0-9A-Z]{16})\b", ("AKIA", "ASIA", "ABIA",
                                                                                              "ACCA")),
    "aws_secret_key": ("AWS secret key", r"(?i)aws.{0,20}?(?:secret|private).{0,20}?[\"'](?P<v>[0-9a-zA-Z/+]{40})[\"']",
                       ("aws", "AWS")),
    "github_token": ("GitHub token", r"\b(?P<v>(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})\b",
                     ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_")),
    "gitlab_token": ("GitLab token", r"\b(?P<v>glpat-[A-Za-z0-9_\-]{20,})", ("glpat-",)),
    "slack_token": ("Slack token", r"\b(?P<v>xox[baprs]-[A-Za-z0-9-]{10,})", ("xox",)),
    "slack_webhook": ("Slack webhook", r"(?P<v>https://hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]+)",
                      ("hooks.slack.com",)),
    "google_api_key": ("Google API key", r"\b(?P<v>AIza[0-9A-Za-z_\-]{35})", ("AIza",)),
    "stripe_key": ("Stripe key", r"\b(?P<v>(?:sk|rk)_live_[0-9a-zA-Z]{24,})", ("_live_",)),
    "anthropic_key": ("Anthropic key", r"\b(?P<v>sk-ant-[A-Za-z0-9_\-]{40,})", ("sk-ant-",)),
    "openai_key": ("OpenAI key", r"\b(?P<v>sk-(?:proj|svcacct|admin)-[A-Za-z0-9_\-]{40,})", ("sk-proj-", "sk-svcacct-",
                                                                                            "sk-admin-")),
    "npm_token": ("npm token", r"\b(?P<v>npm_[A-Za-z0-9]{36})\b", ("npm_",)),
    "azure_storage_key": ("Azure storage key", r"AccountKey=(?P<v>[A-Za-z0-9+/=]{80,})", ("AccountKey=",)),
    "private_key": ("private key", r"(?P<v>-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----)",
                    ("PRIVATE KEY",)),
    "url_credentials": ("credentials in a URL",
                        r"\b[a-z][a-z0-9+.\-]*://[^\s:/@\"'<>]{1,64}:(?P<v>[^\s@/\"'<>]{3,128})@[^\s/\"'<>]+",
                        ("://",)),
    "password_assignment": ("password or key assigned a literal",
                            r"(?i)\b[\w.\-]*(?:password|passwd|pwd|secret|api[_\-]?key|access[_\-]?key|auth[_\-]?token|"
                            r"access[_\-]?token|client[_\-]?secret|private[_\-]?key)[\w.\-]*[\"']?\s*(?::=|=>|[:=])\s*"
                            r"[@$]?[\"'](?P<v>[^\"'\s]{8,128})[\"']",
                            ("pass", "pwd", "secret", "key", "token", "PASS", "SECRET", "KEY", "TOKEN", "Pass",
                             "Secret", "Key", "Token")),
}
_PLACEHOLDER = re.compile(r"example|changeme|change_me|password|passwd|secret|xxx|\*\*\*|<|>|\$\{|\{\{|%\(|your[_\-]|"
                          r"dummy|sample|placeholder|redacted|replace|todo|test|fake|foo|bar|none|null|undefined|\.\.\.",
                          re.I)
# A literal that names something else: `settings.SECRET_KEY`, `API_KEY`,
# `session_token_name`. An alphanumeric jumble is not one of these.
_LOOKS_LIKE_CODE = re.compile(r"^(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+(?:\(\))?|[A-Z][A-Z0-9_]*|[a-z]+(?:_[a-z]+)+)$")
_COMPILED = {k: re.compile(v[1]) for k, v in RULES.items()}
_PREFILTER = re.compile("|".join(sorted({re.escape(w) for v in RULES.values() for w in v[2]})))

RISKY = {
    "eval_exec": ("eval or exec of a string", {
        "py": r"(?<![\w.])(?:eval|exec)\s*\(", "js": r"(?<![\w.])eval\s*\(|\bnew\s+Function\s*\(",
        "rb": r"(?<![\w.])eval\s*\(", "php": r"(?<![\w.])eval\s*\("}),
    "unsafe_deserialization": ("deserialization that runs code", {
        "py": r"\b(?:pickle|cPickle|dill)\.loads?\s*\(|\byaml\.load\s*\((?![^)]*Loader\s*=\s*(?:yaml\.)?(?:Safe|Base)Loader)"
              r"|\bmarshal\.loads?\s*\(",
        "cs": r"\bBinaryFormatter\b|\bNetDataContractSerializer\b|\bLosFormatter\b|\bSoapFormatter\b"
              r"|TypeNameHandling\s*=\s*TypeNameHandling\.(?:All|Auto|Objects|Arrays)",
        "jvm": r"\bnew\s+ObjectInputStream\s*\(|\bXMLDecoder\s*\(", "php": r"(?<![\w.])unserialize\s*\(",
        "rb": r"\bMarshal\.load\s*\(|\bYAML\.load\s*\("}),
    "shell_command": ("a command run through the shell", {
        "py": r"\bshell\s*=\s*True\b|\bos\.(?:system|popen)\s*\(", "js": r"\bchild_process\.exec(?:Sync)?\s*\(|\bexecSync\s*\(",
        "go": r"exec\.Command\s*\(\s*\"(?:sh|bash|cmd)\"", "rb": r"(?<![\w.])system\s*\(|`[^`]*#\{",
        "php": r"(?<![\w.])(?:shell_exec|system|passthru|exec)\s*\("}),
    "sql_from_strings": ("SQL built from strings", {
        "py": r"\.execute(?:many)?\s*\(\s*(?:f[\"']|[\"'][^\"']*[\"']\s*(?:%|\+|\.format\s*\())",
        "cs": r"\bnew\s+(?:Sql|Npgsql|MySql|Sqlite|OleDb|Odbc)Command\s*\(\s*(?:\$\"|\"[^\"]*\"\s*\+)"
              r"|\.(?:FromSqlRaw|ExecuteSqlRaw)\s*\(\s*(?:\$\"|\"[^\"]*\"\s*\+)",
        "jvm": r"\.(?:executeQuery|executeUpdate|execute|prepareStatement)\s*\(\s*\"[^\"]*\"\s*\+",
        "js": r"\.query\s*\(\s*(?:`[^`]*\$\{|[\"'][^\"']*[\"']\s*\+)",
        "go": r"\.(?:Query|QueryRow|Exec)(?:Context)?\s*\([^)]*fmt\.Sprintf\s*\(",
        "php": r"(?:mysqli_query|->query)\s*\([^)]*\.\s*\$"}),
    "tls_unchecked": ("TLS certificate checks turned off", {
        "py": r"\bverify\s*=\s*False\b|_create_unverified_context\s*\(|CERT_NONE\b",
        "cs": r"ServerCertificate(?:Custom)?ValidationCallback\s*=\s*[^;]*=>\s*true\b|DangerousAcceptAnyServerCertificateValidator",
        "js": r"rejectUnauthorized\s*:\s*false\b|NODE_TLS_REJECT_UNAUTHORIZED[\"']?\s*\]?\s*=\s*[\"']?0",
        "go": r"InsecureSkipVerify\s*:\s*true\b", "jvm": r"\bTrustAllCerts?\b|ALLOW_ALL_HOSTNAME_VERIFIER"}),
    "html_from_strings": ("HTML written from strings", {
        "js": r"\.(?:innerHTML|outerHTML)\s*=(?!=)(?!\s*(?:\"\"|''|``)\s*;?\s*$)|\bdangerouslySetInnerHTML\b"
              r"|\bdocument\.write\s*\(|"
              r"\.insertAdjacentHTML\s*\(",
        "py": r"\bmark_safe\s*\(|\|\s*safe\b|Markup\s*\(", "cs": r"\bHtml\.Raw\s*\("}),
    "weak_hash": ("MD5 or SHA-1 (fine for ids and caches, not for passwords or signatures)", {
        "py": r"\bhashlib\.(?:md5|sha1)\s*\((?![^)]*usedforsecurity\s*=\s*False)|\bhashlib\.new\s*\(\s*[\"'](?:md5|sha1)",
        "cs": r"\b(?:MD5|SHA1)\.Create\s*\(|\bnew\s+(?:MD5|SHA1)(?:CryptoServiceProvider|Managed|Cng)\s*\(",
        "js": r"createHash\s*\(\s*[\"'](?:md5|sha1)[\"']", "jvm": r"getInstance\s*\(\s*\"(?:MD5|SHA-?1)\"",
        "go": r"\b(?:md5|sha1)\.(?:New|Sum)\s*\(", "php": r"(?<![\w.])(?:md5|sha1)\s*\("}),
}
RISKY_GROUP = {".py": "py", ".pyw": "py", ".cs": "cs", ".js": "js", ".jsx": "js", ".ts": "js", ".tsx": "js",
               ".mjs": "js", ".cjs": "js", ".vue": "js", ".svelte": "js", ".astro": "js", ".java": "jvm", ".kt": "jvm",
               ".scala": "jvm", ".go": "go", ".rb": "rb", ".php": "php"}
_RISKY_COMPILED: dict = {}
_COMMENT = {"py": ("#",), "rb": ("#",), "cs": ("//", "/*", "*"), "js": ("//", "/*", "*"), "jvm": ("//", "/*", "*"),
            "go": ("//", "/*", "*"), "php": ("//", "#", "/*", "*")}


def mask(value: str) -> str:
    """Nothing of the value: neither its first characters nor its length,
    which together leave a short password a few characters to guess."""
    return "****"


# A fingerprint goes where anyone may read it (a committed baseline, SARIF,
# a GitLab report), so a short password must not be found back from it by
# hashing guesses: a slow hash, salted by the rule.
_FINGERPRINT_ROUNDS = 50_000


@functools.lru_cache(maxsize=4096)
def fingerprint(rule: str, value: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", value.encode("utf-8"), f"lynx-secret/{rule}".encode("utf-8"),
                               _FINGERPRINT_ROUNDS).hex()[:16]


def _entropy(s: str) -> float:
    counts = {c: s.count(c) for c in set(s)}
    return -sum(n / len(s) * math.log2(n / len(s)) for n in counts.values())


def _plausible(rule: str, value: str) -> bool:
    """A literal that could be a real secret, for the rules that match a
    name and a literal: not a placeholder, not a name of something else,
    varied enough."""
    if rule == "url_credentials":
        from urllib.parse import unquote
        value = unquote(value)
        return (len(value) >= 8 and _entropy(value) >= 2.5 and not _PLACEHOLDER.search(value)
                and not value.startswith(("$", "%", "{")))
    if rule != "password_assignment":
        return True
    if _PLACEHOLDER.search(value) or _LOOKS_LIKE_CODE.match(value) or value.startswith(("http", "/", "./")):
        return False
    return _entropy(value) >= 3.0 and bool(re.search(r"[\d\W_]", value))


def scan_text(text: str, path: str) -> tuple:
    """(secrets found, lines skipped by an allow comment) in one file."""
    found, allowed = [], 0
    if not _PREFILTER.search(text):
        return found, allowed
    for i, line in enumerate(text.splitlines(), 1):
        if len(line) > 4000 or not _PREFILTER.search(line):
            continue
        hits = []
        for rule, rx in _COMPILED.items():
            for m in rx.finditer(line):
                value = m.group("v")
                if _plausible(rule, value):
                    hits.append((rule, value))
        if not hits:
            continue
        if ALLOW.search(line):
            allowed += len(hits)
            continue
        for rule, value in hits:
            found.append({"rule": rule, "name": RULES[rule][0], "path": path, "line": i, "masked": mask(value),
                          "fingerprint": fingerprint(rule, value)})
    return found, allowed


def _in_string(line: str, at: int) -> bool:
    """Whether a position of a line is inside a string literal that opened
    on it, walking the quotes in order: an apostrophe inside a double-quoted
    string opens nothing."""
    quote, i = None, 0
    while i < at:
        c = line[i]
        if quote and c == "\\":
            i += 2
            continue
        if quote:
            if c == quote:
                quote = None
        elif c in "\"'`":
            quote = c
        i += 1
    return quote is not None


# What starts a comment in the middle of a line, per group (`*` there is a
# product, not a comment).
_TRAILING_COMMENT = {"py": ("#",), "rb": ("#",), "php": ("//", "#", "/*")}
# A literal a hint keeps: one word the pattern names, such as "sha1" or "sh".
_KEPT_LITERAL = re.compile(r"[\w.\-]{1,10}")


def _hint(line: str, keep: tuple, group: str = "") -> str:
    """The line a risky-pattern hint shows, safe to print. Read once from
    the left: a string literal is shown as "..." unless it is one short word
    of the pattern's own match (the "sha1" of a weak hash); a string left
    open at the end of the line (a triple-quoted text goes on) hides the
    rest; a comment is cut; and what a secret rule matches is masked. A
    credential written on the same line never leaves the scan."""
    s, e = keep
    marks = _TRAILING_COMMENT.get(group, ("//", "/*"))
    out, i, n = [], 0, len(line)
    while i < n:
        mark = next((mk for mk in marks if line.startswith(mk, i)), None)
        if mark:
            out.append(mark + " ...")
            break
        c = line[i]
        if c not in "\"'`":
            out.append(c)
            i += 1
            continue
        q = line[i:i + 3] if line[i:i + 3] in ('"""', "'''") else c
        j = i + len(q)
        while j < n and not line.startswith(q, j):
            j += 2 if line[j] == "\\" else 1
        if j >= n:  # open to the end of the line
            out.append(q + "...")
            break
        end = j + len(q)
        body = line[i + len(q):j]
        kept = i < e and end > s and _KEPT_LITERAL.fullmatch(body)
        out.append(line[i:end] if kept else q + "..." + q)
        i = end
    text = "".join(out)
    for rx in _COMPILED.values():
        text = rx.sub(lambda m: m.group(0).replace(m.group("v"), mask(m.group("v"))), text)
    return text.strip()[:120]


def risky_text(text: str, path: str) -> list:
    group = RISKY_GROUP.get(os.path.splitext(path)[1].lower())
    if group is None:
        return []
    out = []
    marks = _COMMENT.get(group, ())
    for i, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith(marks) or len(line) > 2000:
            continue
        for rule, (name, pats) in RISKY.items():
            pat = pats.get(group)
            if pat is None:
                continue
            rx = _RISKY_COMPILED.get(pat) or _RISKY_COMPILED.setdefault(pat, re.compile(pat))
            m = rx.search(line)
            if m is None or ALLOW.search(line) or _in_string(line, m.start()):
                continue
            out.append({"rule": rule, "name": name, "path": path, "line": i, "code": _hint(line, m.span(), group)})
    return out


def tree_files(root: str, ignored: Iterable[str] = ()) -> list:
    """The files a scan reads, relative to root: what git tracks or would
    add, or out of a git repository every file outside the usual build and
    package folders."""
    root = os.path.abspath(root)
    frags = [f.strip("/\\") for f in ignored if f and f.strip("/\\")]
    try:
        out = subprocess.run(["git", "-C", root, "ls-files", "-z", "-co", "--exclude-standard"], capture_output=True,
                             timeout=120)
        if out.returncode == 0:
            rels = [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]
            return [r for r in rels if not any(f"/{f}/" in f"/{r}" for f in frags)]
    except (OSError, subprocess.SubprocessError):
        pass  # no git here: the walk below reads the folder
    rels = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and not x.startswith(".") or x in (".github", ".gitlab"))
        for f in sorted(files):
            rels.append(os.path.relpath(os.path.join(d, f), root).replace("\\", "/"))
    return [r for r in rels if not any(f"/{f}/" in f"/{r}" for f in frags)]


def _read(path: str) -> Optional[str]:
    if os.path.splitext(path)[1].lower() in BINARY_EXT:
        return None
    try:
        if os.path.getsize(path) > MAX_BYTES:
            return None
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        return None
    if b"\0" in data[:8192]:
        return None
    return data.decode("utf-8", "replace")


def load_baseline(root: str, path: Optional[str] = None) -> set:
    p = Path(path) if path else Path(root) / BASELINE
    try:
        return set(json.loads(p.read_text(encoding="utf-8")).get("fingerprints") or ())
    except (OSError, ValueError, AttributeError):
        return set()


def write_baseline(root: str, found: list, path: Optional[str] = None) -> str:
    p = Path(path) if path else Path(root) / BASELINE
    prints = sorted({f["fingerprint"] for f in found})
    p.write_text(json.dumps({"version": 1, "note": "Fingerprints of known secrets (rule and value hashed); "
                                                   "written by lynx secrets --update-baseline.",
                             "fingerprints": prints}, indent=2) + "\n", encoding="utf-8")
    return str(p)


def scan_tree(root: str, *, ignored: Iterable[str] = (), risky: bool = True, baseline: Optional[set] = None) -> dict:
    """Secrets and risky patterns in the files of the tree."""
    import time
    t0 = time.perf_counter()
    baseline = baseline or set()
    secrets, hints, allowed, files = [], [], 0, 0
    for rel in tree_files(root, ignored):
        text = _read(os.path.join(root, rel))
        if text is None:
            continue
        files += 1
        got, skipped = scan_text(text, rel)
        secrets += got
        allowed += skipped
        if risky:
            hints += risky_text(text, rel)
    for s in secrets:
        s["known"] = s["fingerprint"] in baseline
    return {"files": files, "secrets": secrets, "risky": hints, "allowed": allowed,
            "new": sum(1 for s in secrets if not s["known"]), "ms": round((time.perf_counter() - t0) * 1000)}


def scan_history(root: str, *, baseline: Optional[set] = None, tree_prints: Optional[set] = None,
                 since: Optional[str] = None) -> dict:
    """Every line a commit added, on every branch: the secrets in them, the
    commit that added each, and whether it is still in the tree."""
    baseline = baseline or set()
    tree_prints = tree_prints or set()
    from .history import DIFF_PREFIXES, diff_header_path
    args = ["git", "-C", os.path.abspath(root), "-c", "core.quotepath=off", "log", "--all", "-p", "-U0", "--no-color",
            "--no-ext-diff", *DIFF_PREFIXES, "--format=%x00%H%x00%at%x00%an"]
    if since:
        args.append(f"--since={since}")
    found, seen, commits = [], set(), 0
    commit = when = author = None
    path, line_no, allowed = None, 0, 0
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("\0"):
                _, commit, when, author = (line.split("\0") + ["", "", ""])[:4]
                commits += 1
                continue
            if line.startswith("+++ "):
                path = diff_header_path(line[4:], "b")
                continue
            if line.startswith("@@"):
                m = re.search(r"\+(\d+)", line)
                line_no = int(m.group(1)) if m else 0
                continue
            if not line.startswith("+") or path is None:
                continue
            text = line[1:]
            got, skipped = scan_text(text, path)
            allowed += skipped
            for s in got:
                key = (s["fingerprint"], path)
                if key in seen:
                    continue
                seen.add(key)
                s.update({"line": line_no, "commit": commit[:10], "date": int(when or 0), "author": author,
                          "known": s["fingerprint"] in baseline, "in_tree": s["fingerprint"] in tree_prints})
                found.append(s)
            line_no += 1
    finally:
        proc.stdout.close()
        proc.wait()
    return {"commits": commits, "secrets": found, "allowed": allowed,
            "new": sum(1 for s in found if not s["known"])}


def scan_ranges(root: str, ranges_by_file: dict) -> list:
    """The secrets in given line ranges of files of the tree (the lines a
    change added), masked."""
    out = []
    for rel, ranges in ranges_by_file.items():
        text = _read(os.path.join(root, rel))
        if text is None:
            continue
        got, _ = scan_text(text, rel)
        out += [s for s in got if any(a <= s["line"] <= b for a, b in ranges)]
    return out


def sarif(tree: dict, history: Optional[dict] = None) -> dict:
    """SARIF 2.1.0: a secret is an error (a known one a note), a risky
    pattern a warning."""
    rules, results = {}, []

    def rule(rid, name, level):
        rules.setdefault(rid, {"id": rid, "name": name, "shortDescription": {"text": name},
                               "defaultConfiguration": {"level": level}})

    for s in tree.get("secrets") or ():
        rule(f"secret/{s['rule']}", s["name"], "error")
        results.append({"ruleId": f"secret/{s['rule']}", "level": "note" if s.get("known") else "error",
                        "message": {"text": f"{s['name']}: {s['masked']}"},
                        "locations": [{"physicalLocation": {"artifactLocation": {"uri": s["path"]},
                                                            "region": {"startLine": s["line"]}}}],
                        "partialFingerprints": {"lynxSecret/v1": s["fingerprint"]}})
    for r in tree.get("risky") or ():
        rule(f"risky/{r['rule']}", r["name"], "warning")
        results.append({"ruleId": f"risky/{r['rule']}", "level": "warning", "message": {"text": r["name"]},
                        "locations": [{"physicalLocation": {"artifactLocation": {"uri": r["path"]},
                                                            "region": {"startLine": r["line"]}}}]})
    for s in (history or {}).get("secrets") or ():
        if s.get("in_tree"):
            continue
        rule(f"secret/{s['rule']}", s["name"], "error")
        results.append({"ruleId": f"secret/{s['rule']}", "level": "note" if s.get("known") else "error",
                        "message": {"text": f"{s['name']} added in commit {s['commit']} and gone from the tree: "
                                            f"rotate it. {s['masked']}"},
                        "locations": [{"physicalLocation": {"artifactLocation": {"uri": s["path"]},
                                                            "region": {"startLine": max(1, s["line"])}}}],
                        "partialFingerprints": {"lynxSecret/v1": s["fingerprint"]}})
    return {"$schema": "https://json.schemastore.org/sarif-2.1.0.json", "version": "2.1.0",
            "runs": [{"tool": {"driver": {"name": "lynx-secrets", "informationUri": "https://github.com/lorenzo-cambiaghi/LynxMCP",
                                          "rules": sorted(rules.values(), key=lambda r: r["id"])}},
                      "results": results}]}


def render(root: str, tree: dict, history: Optional[dict] = None, baseline_path: Optional[str] = None) -> str:
    """The text answer of `lynx secrets`."""
    import datetime as _dt
    secrets = tree.get("secrets") or []
    known = sum(1 for s in secrets if s.get("known"))
    lines = [f"secrets in {root} ({tree.get('files', 0):,} files read, {tree.get('ms', 0)} ms): "
             f"{len(secrets) - known} found" + (f", {known} in the baseline" if known else "")
             + (f", {tree['allowed']} skipped by an allow comment" if tree.get("allowed") else "")
             + ". Values are masked."]
    for s in sorted(secrets, key=lambda s: (s.get("known", False), s["path"], s["line"])):
        lines.append(f"  {s['name']}  {s['path']}:{s['line']}  {s['masked']}" + ("  (in the baseline)" if s.get("known")
                                                                                 else ""))
    if history is not None:
        hs = history.get("secrets") or []
        gone = [s for s in hs if not s.get("in_tree")]
        lines.append(f"history: {history.get('commits', 0):,} commits read, {len(hs)} secrets added in them, "
                     f"{len(gone)} no longer in the tree (pushed all the same: rotate them, deleting is not enough).")
        for s in sorted(gone, key=lambda s: (s.get("known", False), -s.get("date", 0)))[:30]:
            day = _dt.datetime.fromtimestamp(s.get("date") or 0, _dt.timezone.utc).strftime("%Y-%m-%d")
            lines.append(f"  {s['name']}  {s['path']}:{s['line']}  commit {s['commit']} ({day})  {s['masked']}"
                         + ("  (in the baseline)" if s.get("known") else ""))
    risky = tree.get("risky") or []
    if risky:
        lines.append(f"risky patterns ({len(risky)}; hints to read, not failures):")
        for r in risky[:40]:
            lines.append(f"  {r['name']}  {r['path']}:{r['line']}  {r['code']}")
        if len(risky) > 40:
            lines.append(f"  ... and {len(risky) - 40} more (--format json lists them all)")
    if baseline_path:
        lines.append(f"Baseline written: {baseline_path}. Commit it; the secrets in it stop failing the check.")
    return "\n".join(lines)
