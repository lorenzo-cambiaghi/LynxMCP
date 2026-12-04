"""Secrets and risky patterns (lynx/secret_scan.py): what each rule finds,
what it lets pass, the mask, the allow comments, the baseline, the history
and the exit code. Every fake secret is put together at run time, so this
file holds none in a shape a scanner would match."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lynx import secret_scan as ss

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

AWS = "AK" + "IA" + "QWERTYUIOPASDFGH"
GH = "gh" + "p_" + "a1B2c3D4e5F6g7H8i9J0" * 2
SLACK = "xo" + "xb-" + "1234567890-abcdefghij"
GOOGLE = "AI" + "za" + "Sy" + "B" * 33
STRIPE = "sk" + "_live_" + "4eC39HqLyjWDarjtT1zdp7dc"
ANTHROPIC = "sk-" + "ant-" + "api03-" + "Xy9" * 20
KEY = "-----BEGIN " + "RSA PRIVATE KEY-----"
PASSWORD = "Zq8" + "#mT2!vR4k"


def _names(found):
    return sorted(s["rule"] for s in found)


def test_each_shape_is_found_and_its_value_never_shown():
    text = "\n".join([f'aws = "{AWS}"', f"token: {GH}", f"slack = '{SLACK}'", f"maps_key = '{GOOGLE}'",
                      f"STRIPE = '{STRIPE}'", f"llm = '{ANTHROPIC}'", KEY,
                      f"DATABASE_URL=postgres://app:{PASSWORD}@db:5432/shop",
                      f'api_key = "{PASSWORD}"'])
    found, allowed = ss.scan_text(text, "conf.txt")
    assert _names(found) == ["anthropic_key", "aws_access_key", "github_token", "google_api_key",
                             "password_assignment", "private_key", "slack_token", "stripe_key", "url_credentials"]
    shown = json.dumps(found)
    for value in (AWS, GH, SLACK, GOOGLE, STRIPE, ANTHROPIC, PASSWORD):
        assert value not in shown, "a value is masked"
    assert allowed == 0
    masks = {s["masked"] for s in found}
    assert len(masks) == 1 and PASSWORD[:3] not in masks.pop(), \
        "the mask tells nothing of the value: not its first characters, not its length"


def test_a_fingerprint_cannot_be_checked_against_guesses_with_a_fast_hash():
    import hashlib
    value = "pw8chars"
    print_ = ss.fingerprint("password_assignment", value)
    assert print_ == ss.fingerprint("password_assignment", value), "the same secret, the same fingerprint"
    assert print_ != ss.fingerprint("url_credentials", value), "salted by the rule"
    fast = {hashlib.sha256(f"password_assignment\0{value}".encode()).hexdigest()[:16],
            hashlib.sha256(value.encode()).hexdigest()[:16], hashlib.sha1(value.encode()).hexdigest()[:16]}
    assert print_ not in fast, "a committed baseline or a SARIF report would give a short password away"
    assert ss._FINGERPRINT_ROUNDS >= 10_000


def test_placeholders_names_and_allow_comments_are_not_secrets():
    found, _ = ss.scan_text('secret_key = "' + "Xk92" + 'mQ7vLpR4"\n', "conf.py")
    assert _names(found) == ["password_assignment"], "letters and digits, varied: a password, not a name"
    text = "\n".join(['password = "changeme123"', 'api_key = "${API_KEY}"', 'secret = "settings.SECRET_KEY"',
                      'token_name = "API_TOKEN"', 'auth_token = "session_token_name"', 'password = "aaaa1111"',
                      "url = 'https://user:pass@example.org/'", 'token = "abcdefgh"',
                      f'api_key = "{PASSWORD}"  # lynx:allow a test fixture',
                      f'aws = "{AWS}"  # gitleaks:allow'])
    found, allowed = ss.scan_text(text, "conf.py")
    assert found == [] and allowed == 2


def test_risky_patterns_by_language_and_never_in_a_comment_or_a_string():
    py = ("import subprocess, pickle, hashlib, requests\n"
          "subprocess.run(cmd, shell=True)\n# subprocess.run(cmd, shell=True)\n"
          "requests.get(u, verify=False)\ndata = pickle.loads(blob)\nh = hashlib.md5(b'x')\n"
          "cur.execute(f\"SELECT * FROM t WHERE id = {i}\")\nhelp = 'call it with shell=True'\n")
    got = {(r["rule"], r["line"]) for r in ss.risky_text(py, "a.py")}
    assert got == {("shell_command", 2), ("tls_unchecked", 4), ("unsafe_deserialization", 5), ("weak_hash", 6),
                   ("sql_from_strings", 7)}
    js = "box.innerHTML = html;\nbox.innerHTML = '';\n// el.innerHTML = x\n"
    assert [(r["rule"], r["line"]) for r in ss.risky_text(js, "a.js")] == [("html_from_strings", 1)], \
        "emptying an element writes no HTML"
    cs = "var f = new BinaryFormatter();\n"
    assert [r["rule"] for r in ss.risky_text(cs, "A.cs")] == ["unsafe_deserialization"]
    assert ss.risky_text(py, "notes.txt") == [], "no language, no hint"


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


@needs_git
def test_history_finds_a_secret_gone_from_the_tree_and_the_baseline_quiets_a_known_one(tmp_path, capsys):
    from lynx import cli
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".gitignore").write_text(".env\n", encoding="utf-8")
    (root / ".env").write_text(f"TOKEN={GH}\n", encoding="utf-8")
    (root / "app.py").write_text(f"KEY = '{STRIPE}'\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    (root / "app.py").write_text("import os\nKEY = os.environ['KEY']\n", encoding="utf-8")
    (root / "conf.py").write_text(f"slack = '{SLACK}'\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "move the key out")
    assert cli.main(["secrets", str(root), "--history", "--format", "json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert _names(out["tree"]["secrets"]) == ["slack_token"], "the ignored .env is where a secret belongs"
    gone = [s for s in out["history"]["secrets"] if not s["in_tree"]]
    assert [(s["rule"], s["path"]) for s in gone] == [("stripe_key", "app.py")]
    assert cli.main(["secrets", str(root), "--history", "--update-baseline"]) == 0
    assert (root / ss.BASELINE).exists()
    capsys.readouterr()
    assert cli.main(["secrets", str(root), "--history"]) == 0, "every secret is in the baseline now"
    assert "(in the baseline)" in capsys.readouterr().out
    (root / "more.py").write_text(f"aws = '{AWS}'\nslack2 = '{SLACK[:-1]}Z'\n", encoding="utf-8")
    assert cli.main(["secrets", str(root), "--format", "sarif", "-o", str(tmp_path / "out.sarif")]) == 1
    sarif = json.loads((tmp_path / "out.sarif").read_text(encoding="utf-8"))
    levels = {(r["ruleId"], r["level"]) for r in sarif["runs"][0]["results"]}
    assert levels >= {("secret/aws_access_key", "error"), ("secret/slack_token", "note"),
                      ("secret/slack_token", "error")}, "a known token is known by its value: another one is new"
    assert sarif["version"] == "2.1.0" and AWS not in json.dumps(sarif)


@needs_git
def test_change_risk_names_a_secret_in_the_lines_a_change_adds(tmp_path):
    from lynx.change_risk import assess
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text(f"OLD = '{STRIPE}'\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    (root / "a.py").write_text(f"OLD = '{STRIPE}'\nNEW = '{GOOGLE}'\n", encoding="utf-8")
    out = assess(str(root))
    assert [(s["rule"], s["line"]) for s in out["secrets"]] == [("google_api_key", 2)], \
        "the line the change adds, not the one it found there"


def test_a_risky_hint_never_prints_a_literal_or_a_secret_of_its_line():
    line = f'requests.get(url, verify=False, auth=("svc", "{PASSWORD}"))\nx = hashlib.new("sha1")\n'
    got = ss.risky_text(line, "app.py")
    assert [r["rule"] for r in got] == ["tls_unchecked", "weak_hash"]
    assert PASSWORD not in json.dumps(got) and '"..."' in got[0]["code"]
    assert '"sha1"' in got[1]["code"], "the pattern's own literal stays, it is what the hint is about"
    secret = f"requests.get(u + {GH}, verify=False)\n"
    assert GH not in json.dumps(ss.risky_text(secret, "app.py")), "a secret outside a literal is masked"


@pytest.mark.parametrize("line, path, shown", [
    (f"requests.get(url, verify=False)  # prod pass: {PASSWORD}", "app.py", "requests.get(url, verify=False)  # ..."),
    (f'requests.get(url, verify=False, data="""{PASSWORD}', "app.py", 'requests.get(url, verify=False, data="""...'),
    (f"cur.execute(f\"SELECT * FROM u WHERE tok='{PASSWORD}' AND id={{uid}}\")", "app.py", 'cur.execute(f"...")'),
    (f"db.query(`SELECT * FROM u WHERE k='{PASSWORD}' AND id=${{id}}`)", "a.js", "db.query(`...`)"),
    (f"el.innerHTML = html; // admin {PASSWORD}", "a.js", "el.innerHTML = html; // ..."),
])
def test_a_hint_hides_comments_open_strings_and_the_pattern_s_own_long_literal(line, path, shown):
    got = ss.risky_text(line + "\n", path)
    assert [r["code"] for r in got] == [shown]


def test_an_apostrophe_in_a_double_quoted_string_opens_nothing():
    assert [r["rule"] for r in ss.risky_text('msg = "don\'t"; data = pickle.loads(blob)\n', "a.py")] == \
        ["unsafe_deserialization"]
    assert ss.risky_text("help = \"it's not: pickle.loads(blob)\"\n", "a.py") == []
    assert [r["rule"] for r in ss.risky_text("box.innerHTML = html;\n", "Card.astro")] == ["html_from_strings"]


@needs_git
@pytest.mark.parametrize("config", [(), ("diff.noprefix", "true"), ("diff.mnemonicPrefix", "true")])
def test_the_history_reads_every_path_whatever_the_diff_settings(tmp_path, config):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    if config:
        _git(root, "config", *config)
    (root / "café.py").write_text(f"KEY = '{STRIPE}'\n", encoding="utf-8")
    (root / "with space.py").write_text(f"aws = '{AWS}'\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    got = ss.scan_history(str(root))
    assert sorted((s["rule"], s["path"]) for s in got["secrets"]) == \
        [("aws_access_key", "with space.py"), ("stripe_key", "café.py")]


def test_out_of_git_the_files_come_in_name_order_on_every_file_system(tmp_path, monkeypatch):
    """Windows lists a folder by name, Linux in no order: the same tree
    gives its secrets in the same order either way."""
    for rel in ("b.py", "a.py", "sub/d.py", "sub/c.py", "zeta/e.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x = 1\n", encoding="utf-8")

    def no_git(*args, **kwargs):
        raise OSError("no git here")

    def backwards(top):
        names = os.listdir(top)
        dirs = sorted((n for n in names if os.path.isdir(os.path.join(top, n))), reverse=True)
        files = sorted((n for n in names if not os.path.isdir(os.path.join(top, n))), reverse=True)
        yield top, dirs, files
        for d in dirs:  # the caller's pruning and sorting of `dirs` holds, as in os.walk
            yield from backwards(os.path.join(top, d))

    monkeypatch.setattr(ss.subprocess, "run", no_git)
    monkeypatch.setattr(ss.os, "walk", backwards)
    assert ss.tree_files(str(tmp_path)) == ["a.py", "b.py", "sub/c.py", "sub/d.py", "zeta/e.py"]
