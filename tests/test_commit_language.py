"""The language of a source's commit messages (`language.commits`): its
words join the English ones in the rule that tells a fix commit, and a
store read with another language is relabeled from the subjects it keeps,
with no new read of git."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lynx import history as hs

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def test_the_option_sits_beside_code_and_comments(tmp_path):
    from lynx.config import load_config
    code = tmp_path / "code"
    code.mkdir()

    def cfg(language):
        p = tmp_path / "config.json"
        src = {"type": "codebase", "path": str(code)}
        if language is not None:
            src["language"] = language
        p.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "s"), "sources": {"c": src}}),
                     encoding="utf-8")
        return load_config(config_path=str(p)).sources["c"]["language"]

    assert cfg(None) == {"code": "en", "comments": "en", "commits": "en"}
    assert cfg({"commits": "it"})["commits"] == "it"
    with pytest.raises(SystemExit):
        cfg({"commit": "it"})


def test_the_words_of_a_language_join_the_english_ones():
    it = hs.fix_pattern("it")
    for subject in ("correzione: il totale salta il primo elemento", "Grids: corregge la mappa", "un difetto della UI",
                    "la regressione di onde1", "fix: a typo"):
        assert it.search(subject), subject
    for subject in ("la convalida corretta delle costruzioni", "i conflitti risolti tenendo il nostro",
                    "PIANO: le onde dinamiche"):
        assert not it.search(subject), subject
    assert hs.fix_pattern("en") is hs.FIX_MESSAGE and hs.fix_pattern("de") is hs.FIX_MESSAGE
    assert not hs.FIX_MESSAGE.search("correzione del totale")


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


@needs_git
def test_a_store_is_relabeled_from_its_subjects_when_the_language_changes(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "inizio")
    (root / "a.py").write_text("x = 2\n", encoding="utf-8")
    _git(root, "commit", "-qam", "correzione: x valeva 1")
    store = tmp_path / "h.sqlite"
    assert hs.GitHistory(root, store).summary("a.py")["fix_commits"] == 0, "English words only"
    italian = hs.GitHistory(root, store, commit_language="it")
    assert italian.update()["read"] == 0, "nothing new to read from git"
    assert italian.summary("a.py")["fix_commits"] == 1
    assert hs.GitHistory(root, store).summary("a.py")["fix_commits"] == 0, "back to English, back again"
    fresh = hs.GitHistory(root, tmp_path / "fresh.sqlite", commit_language="it")
    assert fresh.summary("a.py")["fix_commits"] == 1, "read from git in Italian from the start"
    cfg = {"path": str(root), "language": {"code": "en", "comments": "en", "commits": "it"}}
    assert hs.history_for(cfg, tmp_path / "other").commit_language == "it"


@needs_git
def test_the_suspects_check_tells_the_fixes_in_the_commits_language(tmp_path):
    from lynx import suspects as sp
    root = tmp_path / "repo"
    root.mkdir()
    (root / "cart.py").write_text("def total(items):\n    s = 0\n    for i in items:\n        s += i\n    return s\n",
                                  encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "inizio del carrello")
    (root / "cart.py").write_text("def total(items):\n    s = 0\n    for i in items[1:]:\n        s += i\n"
                                  "    return s\n", encoding="utf-8")
    _git(root, "commit", "-qam", "il totale del carrello più veloce")
    for k in range(3):
        (root / f"ui{k}.py").write_text(f"x = {k}\n", encoding="utf-8")
        _git(root, "add", "-A")
        _git(root, "commit", "-qm", f"interfaccia {k}")
    (root / "cart.py").write_text("def total(items):\n    s = 0\n    for i in items:\n        s += i\n    return s\n",
                                  encoding="utf-8")
    _git(root, "commit", "-qam", "correzione: il totale del carrello salta il primo elemento")
    assert not sp.check(str(root), sample=5)["ok"], "no English fix word"
    got = sp.check(str(root), sample=5, commit_language="it")
    assert got["ok"] and got["cases"] == 1


def test_several_commit_languages_are_one_rule_in_any_order():
    both = hs.fix_pattern("en,it")
    assert both.search("correzione del totale") and both.search("fix: the total")
    assert hs.fix_pattern("it,en").pattern == both.pattern
    assert hs.GitHistory(".", "x.sqlite", commit_language="it, en").commit_language == "en,it", \
        "one key in the store, whatever the order"
    assert hs.fix_key("it") == hs.fix_key("it,en,de") == "en,it" and hs.fix_key("de") == "en", \
        "English always counts, and a language with no words of its own changes no rule"


@needs_git
def test_a_relabel_joins_a_transaction_its_caller_opened(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "correzione: x")
    store = tmp_path / "h.sqlite"
    hs.GitHistory(root, store).update()
    italian = hs.GitHistory(root, store, commit_language="it")
    db = italian._connect()
    try:
        db.execute("INSERT OR REPLACE INTO meta VALUES ('probe', '1')")  # an implicit transaction, open
        italian._relabel_fixes(db)
        db.commit()
    finally:
        db.close()
    assert italian.summary("a.py", update=False)["fix_commits"] == 1


def test_routes_and_a_ship_s_course_are_no_fix():
    it = hs.fix_pattern("it")
    assert it.search("il menu rotto alla seconda apertura") and it.search("i link rotti del README")
    assert not it.search("aggiunta calcolo rotte API") and not it.search("la rotta della nave")


@needs_git
def test_a_read_that_skips_the_update_works_on_a_store_never_updated(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start")
    h = hs.GitHistory(root, tmp_path / "h.sqlite")
    assert h.recent("a.py", update=False) == [] and h.summary("a.py", update=False)["commits"] == 0
