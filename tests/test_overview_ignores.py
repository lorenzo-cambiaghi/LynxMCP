"""repo_overview leaves out what the source leaves out of its index."""
from __future__ import annotations

from lynx.overview import build_overview


def _repo(tmp_path):
    files = {
        "pyproject.toml": "[project]\nname = 'x'\n",
        "src/app.py": "def run():\n    pass\n",
        "benchmarks/corpus/Corpus.csproj": "<Project/>\n",
        "benchmarks/corpus/A.java": "class A {}\n",
        "benchmarks/corpus/B.java": "class B {}\n",
    }
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    return tmp_path


def test_an_ignored_corpus_adds_no_language_and_no_command(tmp_path):
    root = _repo(tmp_path)
    everything = build_overview(root)
    assert {l["language"] for l in everything["languages"]} >= {"Java", "Python"}
    assert "dotnet build" in everything["commands"]["build"]
    own = build_overview(root, ignored_fragments=["benchmarks"])
    assert [l["language"] for l in own["languages"]] == ["Python"], own["languages"]
    assert own["commands"]["build"] == ["pip install -e .  (or: uv pip install -e .)"], own["commands"]


def test_an_ignored_glob_drops_the_files_it_names(tmp_path):
    root = _repo(tmp_path)
    own = build_overview(root, ignored_globs=["**/*.java"])
    assert "Java" not in {l["language"] for l in own["languages"]}, own["languages"]
