"""What a change touches and may break (lynx/change_risk.py)."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from lynx.change_risk import assess, read_diff
from lynx.history import GitHistory

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

ENGINE = ("def run():\n    helper()\n    return 1\n\n\n"
          "def helper():\n    pass\n\n\n"
          "def stop():\n    run()\n")  # a caller inside the change: not listed as leaning on it
MAIN = "from core.engine import run\n\n\ndef main():\n    run()\n"
TEST = "from app.main import main\n\n\ndef test_main():\n    main()\n"


def _git(root: Path, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "Ann", "GIT_AUTHOR_EMAIL": "ann@example.com",
           "GIT_COMMITTER_NAME": "Ann", "GIT_COMMITTER_EMAIL": "ann@example.com"}
    subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True, env=env)


def _write(root: Path, files: dict):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        if isinstance(text, bytes):
            (root / rel).write_bytes(text)
        else:
            (root / rel).write_text(text, encoding="utf-8")


def _commit(root: Path, files: dict, msg: str):
    _write(root, files)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", msg)


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, {"core/engine.py": ENGINE, "app/main.py": MAIN, "tests/test_engine.py": TEST,
                   "docs/engine.md": "v0\n"}, "start")
    for i in range(3):
        # notes.md changes with the engine twice: under the 3 commits a partner needs
        notes = {"notes.md": f"n{i}\n"} if i < 2 else {}
        _commit(root, {"core/engine.py": ENGINE + f"\n# {i}\n", "docs/engine.md": f"v{i + 1}\n", **notes}, f"engine {i}")
    _commit(root, {"core/engine.py": ENGINE + "\n# fixed\n", "CHANGES.md": "fixed stop\n"}, "fix: stop no longer crashes")
    return root


def _layer(tmp_path: Path, root: Path):
    from lynx.graph import GraphLayer
    layer = GraphLayer(storage_dir=tmp_path / "graph", codebase_path=root, supported_extensions=[".py"])
    layer.rebuild(force=True)
    return layer


def _graph(tmp_path: Path, root: Path):
    return _layer(tmp_path, root).graph


def test_a_change_names_who_leans_on_it_what_should_change_with_it_and_its_tests(tmp_path):
    root = _repo(tmp_path)
    text = (root / "core/engine.py").read_text(encoding="utf-8").replace("    return 1\n", "    return 2\n")
    _write(root, {"core/engine.py": text, "extra.py": "def fresh():\n    return 3\n", "CHANGES.md": "more\n"})
    out = assess(str(root), _graph(tmp_path, root), GitHistory(root, tmp_path / "h" / "history.sqlite"))
    assert [(f["path"], f["status"]) for f in out["files"]] == [
        ("CHANGES.md", "M"), ("core/engine.py", "M"), ("extra.py", "A")]
    assert {(s["label"], s["new"]) for s in out["symbols"]} == {("run", False), ("fresh", True)}
    assert out["dependents"] == [{"symbol": "run", "file": "core/engine.py", "count": 1,
                                  "by": [{"label": "main", "file": "app/main.py", "line": 5}]}]
    assert [(t["label"], t["depth"]) for t in out["tests"]] == [("test_main", 2)]
    assert out["missing_partners"] == [{"file": "core/engine.py", "partner": "docs/engine.md",
                                        "together": 4, "share": 0.8}]
    assert [(b["file"], b["fixes"]) for b in out["bug_history"]] == [("core/engine.py", 1)], "a doc is no bug magnet"
    assert out["size"]["files"] == 3 and out["size"]["of"] == 5


def test_a_partner_changed_with_it_is_not_missing(tmp_path):
    root = _repo(tmp_path)
    _write(root, {"core/engine.py": ENGINE + "\n# again\n", "docs/engine.md": "v9\n"})
    out = assess(str(root), None, GitHistory(root, tmp_path / "h" / "history.sqlite"))
    assert out["missing_partners"] == [] and "symbols" not in out, out


def test_against_a_base_the_branch_is_the_change(tmp_path):
    root = _repo(tmp_path)
    _git(root, "checkout", "-q", "-b", "feature")
    _commit(root, {"app/main.py": MAIN + "\n\ndef other():\n    return 0\n"}, "other")
    _write(root, {"scratch.py": "x = 1\n"})  # untracked: not the branch's
    d = read_diff(str(root), base="main")
    assert list(d["files"]) == ["app/main.py"] and d["files"]["app/main.py"]["status"] == "M"
    assert read_diff(str(root))["files"].keys() == {"scratch.py"}


def test_deleted_binary_and_renamed_files_are_all_listed(tmp_path):
    root = _repo(tmp_path)
    _commit(root, {"img.bin": b"\x00\x01\x02"}, "binary")
    (root / "docs/engine.md").unlink()
    _write(root, {"img.bin": b"\x00\x09\x09\x09"})
    _git(root, "mv", "app/main.py", "app/entry.py")
    files = read_diff(str(root))["files"]
    assert files["docs/engine.md"]["status"] == "D"
    assert "img.bin" in files
    assert files["app/entry.py"]["status"] == "R" and files["app/entry.py"]["from"] == "app/main.py"


def test_a_field_changed_names_its_class_and_a_method_changed_only_the_method(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    body = "class Shop:\n    rate = 1\n\n    def price(self):\n        return 2\n"
    _commit(root, {"shop.py": body}, "start")
    G_root = root
    _write(root, {"shop.py": body.replace("rate = 1", "rate = 3")})
    out = assess(str(root), _graph(tmp_path / "a", G_root), None)
    assert [s["label"] for s in out["symbols"]] == ["Shop"]
    _write(root, {"shop.py": body.replace("return 2", "return 5")})
    out = assess(str(root), _graph(tmp_path / "b", G_root), None)
    assert [s["label"] for s in out["symbols"]] == ["Shop.price"]
    _write(root, {"shop.py": body.replace("    def price", "    def tax(self):\n        return 1\n\n    def price")})
    out = assess(str(root), _graph(tmp_path / "c", G_root), None)
    assert [s["label"] for s in out["symbols"]] == ["Shop.tax"], "a method added between others changes no type"


def test_a_name_with_a_space_a_deleted_file_and_an_untracked_binary(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, {"my file.py": "def a():\n    return 1\n", "lib.py": "def helper():\n    return 1\n",
                   "caller.py": "from lib import helper\n\n\ndef use():\n    return helper()\n"}, "start")
    layer = _layer(tmp_path, root)  # built before the change, as the graph lags the working tree
    G = layer.graph
    _write(root, {"my file.py": "def a():\n    return 2\n", "blob.bin": b"\x00\x01\n" * 500})
    (root / "lib.py").unlink()
    files = read_diff(str(root))["files"]
    assert set(files) == {"my file.py", "lib.py", "blob.bin"}, "git ends a header path with a space by a tab"
    assert files["blob.bin"]["added"] == 0 and files["blob.bin"].get("binary")
    out = assess(str(root), G, None, indexed_sha=layer.indexed_sha256)
    assert {(s["label"], s["deleted"]) for s in out["symbols"]} == {("a", False), ("helper", True)}
    assert out["dependents"] == [{"symbol": "helper", "file": "lib.py", "count": 1,
                                  "by": [{"label": "use", "file": "caller.py", "line": 5}]}]
    # the graph read "my file.py" before the change: its symbols may be off
    assert out["graph_behind"] == ["my file.py"]
    layer.update_file(str(root / "my file.py"))
    assert assess(str(root), layer.graph, None, indexed_sha=layer.indexed_sha256)["graph_behind"] == []


@pytest.mark.parametrize("config", [(), ("diff.noprefix", "true"), ("diff.mnemonicPrefix", "true")])
def test_the_diff_names_every_file_whatever_the_diff_settings(tmp_path, config):
    root = _repo(tmp_path)
    if config:
        _git(root, "config", *config)
    _git(root, "mv", "notes.md", "renamed notes.md")
    _write(root, {"core/engine.py": ENGINE + "\n# edit\n", "app/main.py": MAIN + "\n# edit\n"})
    assert sorted(read_diff(str(root))["files"]) == ["app/main.py", "core/engine.py", "renamed notes.md"]
