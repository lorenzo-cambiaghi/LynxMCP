"""Feature recipes (lynx/recipes.py): what adding another one like X touches,
learned from the commits that added X's siblings."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import networkx as nx
import pytest

from lynx import recipes as rc

DAY = 86400
NOW = 1_800_000_000
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def test_the_words_and_the_shape_of_a_name():
    assert rc.words("_cmd_history") == ["cmd", "history"]
    assert rc.words("HistoryPanel") == ["history", "panel"]
    assert rc.words("HTTPServer") == ["http", "server"]
    assert [rc._shape(n) for n in ("change_risk", "history", "HistoryPanel", "historyPanel", "TOOLS", "a.b")] == [
        "snake", "snake", "Camel", "camel", "upper", "dotted"]


def _g():
    G = nx.DiGraph()
    for n, label, kind, f in [("base", "Exporter", "class", "x/base.py"), ("a", "PngExporter", "class", "x/png.py"),
                              ("b", "SvgExporter", "class", "x/svg.py"), ("c", "PdfExporter", "class", "x/pdf.py"),
                              ("helper", "Helper", "class", "x/helper.py"), ("q", "Other", "class", "x/other.py"),
                              ("h1", "_cmd_history", "function", "cli/q.py"),
                              ("h2", "_cmd_health", "function", "cli/q.py"),
                              ("h3", "_cmd_why", "function", "cli/q.py"),
                              ("o", "_format_history", "function", "cli/q.py"),
                              ("z", "_cmd_far", "function", "other/q.py"),
                              ("p1", "_run_alpha", "function", "jobs/a.py"),
                              ("p2", "_run_beta", "function", "jobs/b.py"),
                              ("p3", "_run_gamma", "function", "elsewhere/c.py")]:
        G.add_node(n, label=label, kind=kind, file=os.path.normpath("/r/" + f))
    for child in ("a", "b", "c"):
        G.add_edge(child, "base", relation="inherits")
    # A call is no base: Other derives from Helper, PngExporter only calls it.
    G.add_edge("a", "helper", relation="calls")
    G.add_edge("q", "helper", relation="inherits")
    return G


def test_siblings_by_base_and_by_shape():
    G = _g()
    assert sorted(rc.same_base(G, "a")) == ["b", "c"]
    # Same kind and file, sharing the first or the last word.
    assert sorted(rc.same_shape(G, "h1", "/r")) == ["h2", "h3", "o"], "_format_history shares the last word"
    # Alone in its file: the files of its folder, not of another folder.
    assert rc.same_shape(G, "p1", "/r") == ["p2"]
    assert rc.same_shape(G, "base", "/r") == [], "a one-word name has no shape to share"


def _git(root: Path, *args):
    subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=root, check=True, capture_output=True,
                   env={**os.environ})


def _commit(root: Path, files: dict, msg: str, days_ago: int):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    when = f"{NOW - days_ago * DAY} +0000"
    env = {"GIT_AUTHOR_NAME": "Ann", "GIT_AUTHOR_EMAIL": "a@example.com", "GIT_COMMITTER_NAME": "Ann",
           "GIT_COMMITTER_EMAIL": "a@example.com", "GIT_AUTHOR_DATE": when, "GIT_COMMITTER_DATE": when}
    _git(root, "add", "-A")
    subprocess.run(["git", "-c", "commit.gpgsign=false", "commit", "-q", "-m", msg], cwd=root, check=True,
                   capture_output=True, env={**os.environ, **env})


def _registry(names):
    return "TOOLS = (\n" + "".join(f'    "{n}",\n' for n in names) + ")\n"


TOOLS = ["search", "history", "health", "lint"]


@pytest.fixture
def repo(tmp_path):
    """Four tools added one at a time (a registry line, a module, a test, a
    README line), after a commit that moved four old ones in at once, a note
    added to the tools folder, and an unrelated fix."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, {"app/registry.py": _registry([]), "README.md": "# Tools\n", "app/core.py": "x = 1\n",
                   "NOTES.md": "notes\n"}, "start", 60)
    # The bulk move: four names in one commit, three modules: it teaches
    # nothing. A Camel name in the list is of another shape.
    names = ["old_a", "old_b", "old_research", "LegacyTool"]
    modules = {f"app/tools/{n.replace('_', '')}.py": "x = 0\n" for n in names[:3]}
    _commit(root, {"app/registry.py": _registry(names), **modules},
            "move the old tools into the registry", 50)
    _commit(root, {"app/tools/notes.txt": "about the tools\n", "README.md": "# Tools\n\nSee notes.\n"},
            "docs: a note on the tools", 45)
    readme = "# Tools\n\nSee notes.\n"
    for i, name in enumerate(TOOLS):
        names.append(name)
        readme += f"- {name}\n"
        files = {"app/registry.py": _registry(names), "README.md": readme,
                 f"app/tools/{name}.py": f"def run_{name}():\n    return 1\n",
                 f"tests/test_{name}.py": f"def test_{name}():\n    pass\n"}
        if name == "history":  # one addition, two test files: still one addition with tests
            files["tests/test_history_more.py"] = "def test_more():\n    pass\n"
        if name == "search":  # touched by one addition of four: not part of the recipe
            files["NOTES.md"] = "notes on search\n"
        _commit(root, files, f"feat: a {name} tool", 40 - i)
    _commit(root, {"app/core.py": "x = 2\n"}, "fix: core", 5)
    return root


@needs_git
def test_registered_with_finds_the_list_and_the_names_of_its_shape(repo):
    path, line, names = rc.registered_with(str(repo), "health")
    assert path == "app/registry.py" and line > 1
    assert names == ["old_a", "old_b", "old_research", "search", "history", "lint"], \
        "the whole list, up and down, without the Camel name"
    assert rc.registered_with(str(repo), "nowhere") == ("", 0, [])


@needs_git
def test_first_added_is_the_oldest_commit_that_wrote_the_name_as_a_word(repo):
    found = rc.first_added(str(repo), "app/registry.py", ["search", "old_b", "lint"])
    subjects = {n: c[2] for n, c in found.items()}
    assert subjects == {"search": "feat: a search tool", "old_b": "move the old tools into the registry",
                        "lint": "feat: a lint tool"}, "old_research holds 'search' but not as a word"


@needs_git
def test_the_recipe_is_what_the_additions_of_the_siblings_touched(repo):
    out = rc.recipe(None, str(repo), "lint")
    assert out["family"] == "registered with it in app/registry.py:" + str(out["lists"][0]["line"])
    # The four moved in at once say nothing about adding one.
    assert [s["name"] for s in out["siblings"]] == ["health", "history", "search"]
    # NOTES.md changed with one addition of three: under half, left out.
    assert [(f["path"], f["share"]) for f in out["files"]] == [("README.md", 1.0), ("app/registry.py", 1.0)]
    assert [(n["pattern"], n["share"]) for n in out["new_files"]] == [("app/tools/*.py", 1.0),
                                                                      ("tests/test_*.py", 1.0)]
    registry = next(f for f in out["files"] if f["path"] == "app/registry.py")
    assert registry["lines"], "the line where the siblings are listed"
    assert rc.recipe(None, str(repo), "nothing_like_it")["family"] is None


@needs_git
def test_a_new_file_gets_what_came_with_the_files_of_its_kind(repo):
    out = rc.file_recipe(str(repo), "app/tools/fmt.py")
    assert out["family"] == "files like app/tools/*.py"
    # Not the three moved in at once, nor the note of another kind.
    assert [s["name"] for s in out["siblings"]] == ["app/tools/lint.py", "app/tools/health.py",
                                                    "app/tools/history.py", "app/tools/search.py"]
    assert [(f["path"], f["share"]) for f in out["files"]] == [("README.md", 1.0), ("app/registry.py", 1.0)]
    assert [(n["pattern"], n["share"]) for n in out["new_files"]] == [("tests/test_*.py", 1.0)]
    assert rc.file_recipe(str(repo), "app/core.py")["family"] is None, "one file of its kind: nothing to learn"


@needs_git
def test_a_sweep_teaches_nothing(tmp_path):
    root = tmp_path / "sweep"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    _commit(root, {f"f{i}.py": "x\n" for i in range(rc.LARGE_COMMIT + 1)}, "reformat everything", 3)
    _commit(root, {"f0.py": "y\n", "f1.py": "y\n"}, "small", 2)

    def sha(ref):
        return subprocess.run(["git", "rev-parse", ref], cwd=root, capture_output=True, text=True).stdout.strip()

    info = rc.commits_files(str(root), [sha("HEAD~1"), sha("HEAD")], "")
    assert info[sha("HEAD~1")] is None and info[sha("HEAD")]["files"] == ["f0.py", "f1.py"]


def test_the_text_of_a_recipe():
    from lynx._format import _format_recipe
    d = {"target": "lint", "family": "registered with it in app/registry.py:4",
         "siblings": [{"name": "health", "commit": "abc1234567", "date": NOW, "subject": "feat: a health tool"},
                      {"name": "search", "commit": "def1234567", "date": NOW - DAY, "subject": "feat: a search tool"}],
         "files": [{"path": "app/registry.py", "share": 1.0, "commits": 2, "lines": [4, 5]},
                   {"path": "README.md", "share": 0.5, "commits": 1}],
         "new_files": [{"pattern": "tests/test_*.py", "share": 1.0, "example": "tests/test_health.py"}]}
    text = _format_recipe("app", d)
    assert text.startswith("a new one like 'lint' in 'app': learned from the 2 commits that added its siblings")
    assert "  app/registry.py  100% lines 4, 5" in text and "  README.md  50%" in text
    assert "  tests/test_*.py  100%  e.g. tests/test_health.py" in text
    assert "abc1234567" in text and "health: feat: a health tool" in text
    assert "no siblings to learn from" in _format_recipe("app", {"target": "x", "family": None})


def test_the_hook_names_what_came_with_new_files_of_the_kind():
    from lynx.file_context import edit_lines
    recipe = {"family": "files like app/tools/*.py", "siblings": [{}, {}, {}, {}],
              "files": [{"path": "README.md", "commits": 4}, {"path": "app/registry.py", "commits": 4}],
              "new_files": [{"pattern": "tests/test_*.py"}]}
    lines = edit_lines({"recipe": recipe}, edited={"README.md"}, symbols=[], now=NOW)
    assert lines == ["New files like app/tools/*.py came with changes to app/registry.py (4 of 4), and a new "
                     "tests/test_*.py (the 4 latest additions); `recipe` gives the lines."], \
        "README.md is edited already in this session"


@needs_git
def test_a_new_file_s_first_edit_brings_its_recipe(repo, tmp_path):
    from lynx.sources.codebase import CodebaseBackend
    (repo / "app" / "tools" / "fmt.py").write_text("def run_fmt():\n    return 1\n", encoding="utf-8")
    b = CodebaseBackend.__new__(CodebaseBackend)
    b.name, b.storage_dir = "demo", tmp_path / "store"
    b.source_config = {"path": str(repo), "git_integration": {"enabled": True}}
    b._before_read = lambda: None
    b.graph = None
    b._git_history().update()
    assert "recipe" not in b.file_context("app/tools/fmt.py"), "a read gets no recipe"
    facts = b.file_context("app/tools/fmt.py", for_edit=True)
    assert [f["path"] for f in facts["recipe"]["files"]] == ["README.md", "app/registry.py"]
    assert "recipe" not in b.file_context("app/tools/lint.py", for_edit=True), "an old file gets none"
    assert b.recipe("app/tools/fmt.py")["family"] == "files like app/tools/*.py"
    assert [s["name"] for s in b.recipe("lint")["siblings"]] == ["health", "history", "search"]


@needs_git
def test_the_command_line(repo, tmp_path, capsys):
    import json
    from lynx import cli
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(tmp_path / "storage"), "sources": {
        "app": {"type": "codebase", "path": str(repo), "git_integration": {"enabled": True}}}}), encoding="utf-8")
    assert cli.main(["recipe", "lint", "--config", str(cfg), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] and [f["path"] for f in out["files"]] == ["README.md", "app/registry.py"]
    assert cli.main(["recipe", "app/tools/new.py", "--config", str(cfg)]) == 0
    assert "files like app/tools/*.py" in capsys.readouterr().out
