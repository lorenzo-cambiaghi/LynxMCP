"""Zero-config `lynx serve <PATH>` tests.

Nothing here loads an embedding model or starts stdio transport: `run_server`
is monkeypatched where the CLI dispatch is exercised, so the whole module runs
in milliseconds.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from lynx.cli import main as cli_main
from lynx.config import (
    SOURCE_NAME_RE,
    build_zero_config,
    default_auto_storage_dir,
    sanitize_source_name,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("my-cool-repo", "my_cool_repo"),
        ("2026-project", "repo_2026_project"),
        ("___", "project"),
        ("", "project"),
        ("already_valid_1", "already_valid_1"),
        ("a" * 60, "a" * 40),
    ],
)
def test_sanitize_source_name_matches_schema_regex(raw, expected):
    out = sanitize_source_name(raw)
    assert out == expected
    assert SOURCE_NAME_RE.match(out), f"{out!r} does not match SOURCE_NAME_RE"


def test_default_auto_storage_dir_lives_outside_repo_and_is_deterministic(tmp_path):
    repo_a = tmp_path / "repo-a"
    repo_b = tmp_path / "repo-b"
    repo_a.mkdir()
    repo_b.mkdir()

    s1 = default_auto_storage_dir(repo_a)
    s2 = default_auto_storage_dir(repo_a)
    s3 = default_auto_storage_dir(repo_b)

    assert s1 == s2
    assert s1 != s3
    # Never pollutes the repository itself.
    assert repo_a.resolve() not in s1.parents
    assert s1 != repo_a.resolve()


def test_build_zero_config_detects_extensions_git_and_enables_graph(tmp_path):
    repo = tmp_path / "my-game"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "player.gd").write_text("extends Node\nfunc move():\n    pass\n", encoding="utf-8")
    (repo / "README.md").write_text("# game\n", encoding="utf-8")

    cfg = build_zero_config(repo)

    assert list(cfg.sources) == ["my_game"]
    src = cfg.sources["my_game"]
    assert src["type"] == "codebase"
    assert src["path"] == repo.resolve()
    assert {".gd", ".md"}.issubset(src["supported_extensions"])
    assert src["graph"] == {"enabled": True}
    assert src["git_integration"] == {"enabled": True}
    assert src["watcher"]["enabled"] is True
    joined_ignores = " ".join(src["ignored_path_fragments"]).replace("\\", "/")
    assert "/node_modules/" in joined_ignores
    # Not a Godot or Unity project: their folder names stay indexable.
    assert "/Library/" not in joined_ignores
    # Building the config must not touch the user's repo.
    assert sorted(p.name for p in repo.iterdir()) == [".git", "README.md", "player.gd"]


def _ignores(cfg):
    src = next(iter(cfg.sources.values()))
    return " ".join(src["ignored_path_fragments"]).replace("\\", "/")


def test_build_zero_config_keeps_binary_and_engine_files_out(tmp_path):
    # A Unity project: assets and their .meta files outnumber the scripts.
    repo = tmp_path / "shooter"
    (repo / "Assets" / "Scripts").mkdir(parents=True)
    (repo / "ProjectSettings").mkdir()
    (repo / "Library" / "PackageCache").mkdir(parents=True)
    (repo / "Assets" / "Scripts" / "Player.cs").write_text("class Player {}\n", encoding="utf-8")
    for i in range(20):
        (repo / "Assets" / f"tex{i}.png").write_bytes(b"\x89PNG")
        (repo / "Assets" / f"tex{i}.png.meta").write_text("guid: x\n", encoding="utf-8")
    (repo / "Library" / "PackageCache" / "Gen.cs").write_text("class Gen {}\n", encoding="utf-8")

    cfg = build_zero_config(repo)

    src = cfg.sources["shooter"]
    assert sorted(src["supported_extensions"]) == [".cs"]
    assert "/Library/" in _ignores(cfg)


def test_build_zero_config_godot_project_ignores_its_cache(tmp_path):
    repo = tmp_path / "platformer"
    repo.mkdir()
    (repo / "project.godot").write_text("[application]\n", encoding="utf-8")
    (repo / "main.gd").write_text("extends Node\n", encoding="utf-8")

    assert "/.godot/" in _ignores(build_zero_config(repo))


def test_zero_config_extensions_cover_every_grammar():
    from lynx.chunking import grammar_extensions
    from lynx.config import ZERO_CONFIG_EXTENSIONS

    missing = set(grammar_extensions()) - ZERO_CONFIG_EXTENSIONS
    assert not missing, f"zero-config would skip parsed languages: {sorted(missing)}"


@pytest.mark.parametrize("which", ["home", "parent_of_home", "root"])
def test_build_zero_config_refuses_home_and_drive_root(tmp_path, monkeypatch, which):
    home = tmp_path / "users" / "me"
    home.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    target = {"home": home, "parent_of_home": home.parent, "root": Path(tmp_path.anchor)}[which]

    with pytest.raises(ValueError, match="refusing to index"):
        build_zero_config(target)


def test_build_zero_config_accepts_a_project_inside_home(tmp_path, monkeypatch):
    home = tmp_path / "me"
    project = home / "code" / "app"
    project.mkdir(parents=True)
    (project / "app.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))

    assert "app" in build_zero_config(project, storage_path=tmp_path / "store").sources


def test_build_zero_config_empty_dir_falls_back_to_default_extensions(tmp_path):
    empty = tmp_path / "fresh"
    empty.mkdir()

    cfg = build_zero_config(empty, graph_enabled=False)

    src = cfg.sources["fresh"]
    assert ".py" in src["supported_extensions"]
    assert ".gd" in src["supported_extensions"]
    assert src["git_integration"] == {"enabled": False}
    assert src["graph"] == {"enabled": False}


def test_build_zero_config_rejects_missing_or_file_path(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        build_zero_config(tmp_path / "nope")

    f = tmp_path / "file.py"
    f.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        build_zero_config(f)


def test_cli_serve_zero_config_passes_in_memory_config(tmp_path, monkeypatch):
    repo = tmp_path / "demo-app"
    repo.mkdir()
    (repo / "app.py").write_text("def run():\n    return 1\n", encoding="utf-8")

    captured = {}

    def _fake_run_server(config_path=None, profile=None, sources=None, *, config=None, http_port=None):
        captured["config_path"] = config_path
        captured["profile"] = profile
        captured["sources"] = sources
        captured["config"] = config

    import lynx.server as server_mod
    monkeypatch.setattr(server_mod, "run_server", _fake_run_server)

    rc = cli_main(["serve", str(repo), "--profile", "core"])
    assert rc == 0
    assert captured["config_path"] is None
    assert captured["profile"] == "core"
    assert captured["config"] is not None
    assert "demo_app" in captured["config"].sources
    assert captured["config"].sources["demo_app"]["graph"] == {"enabled": True}


def test_cli_serve_zero_config_no_graph_flag(tmp_path, monkeypatch):
    repo = tmp_path / "demo"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")

    captured = {}

    def _fake_run_server(config_path=None, profile=None, sources=None, *, config=None, http_port=None):
        captured["config"] = config

    import lynx.server as server_mod
    monkeypatch.setattr(server_mod, "run_server", _fake_run_server)

    rc = cli_main(["serve", str(repo), "--no-graph"])
    assert rc == 0
    assert captured["config"].sources["demo"]["graph"] == {"enabled": False}


def test_cli_serve_rejects_path_combined_with_config(tmp_path, capsys):
    repo = tmp_path / "demo"
    repo.mkdir()
    cfg = tmp_path / "config.json"
    cfg.write_text("{}", encoding="utf-8")

    rc = cli_main(["serve", str(repo), "--config", str(cfg)])
    assert rc == 2
    assert "--config cannot be combined" in capsys.readouterr().err


def test_cli_serve_rejects_missing_path(tmp_path, capsys):
    rc = cli_main(["serve", str(tmp_path / "missing")])
    assert rc == 2
    assert "does not exist" in capsys.readouterr().err


def test_main_mcp_falls_back_to_zero_config_when_no_config_file(tmp_path, monkeypatch):
    from lynx.cli import main_mcp

    repo = tmp_path / "demo-project"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.delenv("RAG_CONFIG_PATH", raising=False)

    captured = {}

    def _fake_run_server(config_path=None, profile=None, sources=None, *, config=None, http_port=None):
        captured["config_path"] = config_path
        captured["config"] = config

    import lynx.server as server_mod
    monkeypatch.setattr(server_mod, "run_server", _fake_run_server)

    rc = main_mcp([])
    assert rc == 0
    assert captured["config_path"] is None
    assert captured["config"] is not None
    assert "demo_project" in captured["config"].sources


def test_main_mcp_uses_existing_config_when_present(tmp_path, monkeypatch):
    from lynx.cli import main_mcp

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("RAG_CONFIG_PATH", str(cfg_file))

    captured = {}

    def _fake_run_server(config_path=None, profile=None, sources=None, *, config=None, http_port=None):
        captured["config_path"] = config_path
        captured["config"] = config

    import lynx.server as server_mod
    monkeypatch.setattr(server_mod, "run_server", _fake_run_server)

    rc = main_mcp([])
    assert rc == 0
    assert captured["config"] is None
    assert captured["config_path"] is None


def test_main_mcp_serves_a_cwd_config_json_only_if_it_is_lynx(tmp_path, monkeypatch):
    from lynx.cli import main_mcp

    repo = tmp_path / "web-app"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.chdir(repo)
    monkeypatch.delenv("RAG_CONFIG_PATH", raising=False)

    captured = {}

    def _fake_run_server(config_path=None, profile=None, sources=None, *, config=None, http_port=None):
        captured["config"] = config

    import lynx.server as server_mod
    monkeypatch.setattr(server_mod, "run_server", _fake_run_server)

    # The project's own config.json is not Lynx's: index the project.
    (repo / "config.json").write_text('{"port": 3000}', encoding="utf-8")
    assert main_mcp([]) == 0
    assert "web_app" in captured["config"].sources

    # A Lynx config.json in the folder is served as the config, also with
    # the BOM Notepad writes.
    for encoding in ("utf-8", "utf-8-sig"):
        captured.clear()
        (repo / "config.json").write_text('{"config_version": 2, "sources": {}}', encoding=encoding)
        assert main_mcp([]) == 0
        assert captured["config"] is None, encoding


def test_main_mcp_serves_the_config_rag_config_path_names_even_when_it_is_missing(tmp_path, monkeypatch):
    """The user asked for that config: `lynx serve` reports it missing,
    rather than the current folder being indexed in its place."""
    from lynx import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CONFIG_PATH", str(tmp_path / "nowhere" / "config.json"))
    calls = []
    monkeypatch.setattr(cli, "main", lambda argv: calls.append(argv) or 0)
    assert cli.main_mcp([]) == 0
    assert calls == [["serve"]]


def test_main_mcp_forwards_explicit_args(tmp_path, monkeypatch):
    from lynx.cli import main_mcp

    repo = tmp_path / "other"
    repo.mkdir()
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")

    captured = {}

    def _fake_run_server(config_path=None, profile=None, sources=None, *, config=None, http_port=None):
        captured["config"] = config

    import lynx.server as server_mod
    monkeypatch.setattr(server_mod, "run_server", _fake_run_server)

    rc = main_mcp(["serve", str(repo)])
    assert rc == 0
    assert "other" in captured["config"].sources


def test_pyproject_exposes_script_matching_server_json_identifier():
    import json
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        tomllib = None

    root = Path(__file__).resolve().parents[1]
    server_meta = json.loads((root / "server.json").read_text(encoding="utf-8"))
    pypi_id = server_meta["packages"][0]["identifier"]
    pyproject_text = (root / "pyproject.toml").read_text(encoding="utf-8")
    if tomllib is not None:
        scripts = tomllib.loads(pyproject_text)["project"]["scripts"]
        assert pypi_id in scripts
        assert "lynx" in scripts
    else:
        assert f"{pypi_id} =" in pyproject_text
