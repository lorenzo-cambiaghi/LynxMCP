"""The wiki built from the code (lynx/wiki.py): what a file or a folder is
for, the facts of a page, the Markdown export and its links, the manager's
page and the command."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from lynx import wiki as wk

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def test_what_a_file_or_a_folder_is_for(tmp_path):
    assert wk.purpose_of_file(['#!/usr/bin/env python', '"""Reads the pool.', '', 'More detail."""']) == \
        "Reads the pool."
    assert wk.purpose_of_file(["/**", " * Draws the map.", " */", "export function draw() {}"]) == "Draws the map."
    assert wk.purpose_of_file(["/// <summary>Moves the car.</summary>", "public class Car {}"]) == "Moves the car."
    assert wk.purpose_of_file(["import os", "x = 1"]) == ""
    (tmp_path / "net").mkdir()
    (tmp_path / "net" / "README.md").write_text("# Net\n\nThe sockets and their retries.\n\nMore.\n",
                                                encoding="utf-8")
    assert wk.purpose_of_folder(str(tmp_path), "net") == "The sockets and their retries."


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "user.name=Ann", "-c", "user.email=a@example.com",
                    *args], cwd=root, check=True, capture_output=True, env={**os.environ})


FILES = {
    "app/__init__.py": '"""The app: a cart and its pricing."""\n',
    "app/cart.py": ('"""The cart a customer fills."""\nfrom app.price import total\n\n\n'
                    'def checkout(items):\n    """Pays for the items."""\n    return total(items)\n\n\n'
                    "def _hidden():\n    return 0\n"),
    "app/price.py": "def total(items):\n    return sum(items)\n",
    "tests/test_cart.py": "from app.cart import checkout\n\n\ndef test_checkout():\n    checkout([1])\n",
}


def _wiki(tmp_path):
    from lynx.graph import GraphLayer
    from lynx.history import GitHistory
    root = tmp_path / "proj"
    for rel, text in FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "start the cart")
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=root, supported_extensions=[".py"])
    layer.rebuild(force=True)
    return root, layer, wk.Wiki(layer.graph, str(root), GitHistory(root, tmp_path / "h.sqlite"))


@needs_git
def test_a_file_page_and_a_folder_page_hold_the_facts_of_the_code(tmp_path):
    root, layer, w = _wiki(tmp_path)
    p = w.page("app/cart.py")
    assert p["purpose"] == "The cart a customer fills."
    assert [s["label"] for s in p["symbols"]] == ["checkout"] and p["symbols"][0]["doc"] == "Pays for the items."
    assert p["uses"] == [("app/price.py", 2)] or [x[0] for x in p["uses"]] == ["app/price.py"]
    assert [t["label"] for t in p["tests"]] == ["test_checkout"]
    assert p["history"]["recent"][0]["subject"] == "start the cart"
    f = w.page("app")
    assert f["purpose"] == "The app: a cart and its pricing."
    assert [c["path"] for c in f["children"]] == ["app/__init__.py", "app/cart.py", "app/price.py"]
    assert f["uses"] == [], "cart using price is the folder using itself"
    assert w.page("")["kind"] == "folder" and "tests/test_cart.py" not in w.pages(), "tests have no page"
    with pytest.raises(KeyError):
        w.page("nowhere.py")


@needs_git
def test_the_export_writes_linked_pages(tmp_path):
    _root, _layer, w = _wiki(tmp_path)
    out = tmp_path / "wiki"
    assert wk.export(w, str(out)) == len(w.pages())
    cart = (out / "app" / "cart.py.md").read_text(encoding="utf-8")
    assert cart.startswith("# app/cart.py") and "[`app/price.py`](price.py.md) (2 references)" in cart
    assert (wk.references(1), wk.references(2)) == ("1 reference", "2 references")
    index = (out / "index.md").read_text(encoding="utf-8")
    assert "[`app`](app/index.md)" in index
    for target in ("app/index.md", "app/price.py.md"):
        assert (out / target).is_file(), "every link lands on a page"


@needs_git
def test_the_manager_page_and_the_command(tmp_path, capsys):
    from fastapi.testclient import TestClient
    from lynx import cli
    from lynx.manager.ui.app import create_app
    root, layer, _w = _wiki(tmp_path)
    backend = SimpleNamespace(graph=layer, source_config={"path": str(root)})
    app = create_app(None)
    app.state.manager = SimpleNamespace(backends={"app": backend}, get=lambda name: backend,
                                        list_sources=lambda: [], config=SimpleNamespace(storage_path=str(tmp_path)))
    client = TestClient(app)
    page = client.get("/wiki", params={"path": "app/cart.py"})
    assert page.status_code == 200 and 'data-kind="file"' in page.text and "checkout" in page.text
    assert "2 references</span>" in page.text
    assert 'href="/wiki' in client.get("/wiki").text, "the menu leads to it"
    assert client.get("/wiki", params={"path": "nowhere"}).status_code == 404
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "storage"), "sources": {
        "app": {"type": "codebase", "path": str(root), "supported_extensions": [".py"],
                "graph": {"enabled": True}, "git_integration": {"enabled": True}}}}), encoding="utf-8")
    shutil.copytree(tmp_path / "graph", tmp_path / "storage" / "app" / "graph")
    assert cli.main(["wiki", "app/cart.py", "--config", str(cfg)]) == 0
    assert capsys.readouterr().out.startswith("# app/cart.py")
    assert cli.main(["wiki", "--config", str(cfg), "--export", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "index.md").is_file()


@needs_git
def test_a_page_asks_the_history_store_without_running_git(tmp_path, monkeypatch):
    from lynx.history import GitHistory
    _root, _layer, w = _wiki(tmp_path)
    monkeypatch.setattr(GitHistory, "update", lambda self: (_ for _ in ()).throw(AssertionError("git again")))
    assert w.page("app/price.py")["history"]["commits"] == 1


@pytest.mark.parametrize("lang, name, prefix, inside, public", [
    ("c_sharp", "Pay", "void ", False, False), ("c_sharp", "Pay", "public void ", False, True),
    ("c_sharp", "Pay", "void ", True, True), ("c_sharp", "Help", "private void ", True, False),
    ("java", "run", "void ", False, False),
    ("go", "unexported", "func ", False, False), ("go", "Exported", "func ", False, True),
    ("rust", "f", "pub(crate) fn ", False, False), ("rust", "f", "pub fn ", False, True),
    ("swift", "f", "func ", False, False), ("swift", "f", "open func ", False, True),
    ("python", "create_repo", "def ", False, True), ("python", "_hidden", "def ", False, False),
    ("kotlin", "f", "internal fun ", False, False), ("kotlin", "f", "fun ", False, True),
    ("c", "f", "static int ", False, False), ("typescript", "#secret", "", False, False),
])
def test_each_language_says_what_a_file_offers_by_its_own_rule(lang, name, prefix, inside, public):
    assert wk.is_public(lang, name, prefix, in_interface=inside) is public


@needs_git
def test_a_page_lists_what_the_language_makes_public_and_ranks_by_recent_commits(tmp_path):
    from lynx.graph import GraphLayer
    root = tmp_path / "proj"
    root.mkdir()
    (root / "Shop.cs").write_text(
        "public interface IShop {\n  void Pay();\n}\n"
        "class Hidden {\n  public void Shown() {}\n}\n"
        "public class Shop {\n  void Secret() {}\n  public void Open(bool @private) {}\n}\n", encoding="utf-8")
    (root / "repo.py").write_text("def create_repo(name, private=False):\n    return name\n", encoding="utf-8")
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=root, supported_extensions=[".cs", ".py"])
    layer.rebuild(force=True)
    old, recent = "c-old", "c-new"
    history = SimpleNamespace(update=lambda: None, commit_index=lambda days: {
        "files": {"Shop.cs": {old, "c-old2"}, "repo.py": {recent}}, "since": 1000,
        "commits": {old: (10, "a", 0, 1), "c-old2": (20, "a", 0, 1), recent: (2000, "a", 0, 1)}})
    w = wk.Wiki(layer.graph, str(root), history)
    assert [s["label"] for s in w.page("Shop.cs")["symbols"]] == ["IShop", "IShop.Pay", "Shop", "Shop.Open"]
    assert [s["label"] for s in w.page("repo.py")["symbols"]] == ["create_repo"], "a parameter is no modifier"
    assert w.rank == {"repo.py": 1}, "the commits of the window, not of all time"
    index = history.commit_index(180)
    stale = SimpleNamespace(update=lambda: (_ for _ in ()).throw(AssertionError("read again")),
                            commit_index=lambda days: (_ for _ in ()).throw(AssertionError("read again")))
    assert wk.Wiki(layer.graph, str(root), stale, index=index).rank == {"repo.py": 1}, \
        "the manager reads the history before it holds the graph, and hands it over"
