"""A chunker upgrade re-chunks the index in place instead of wiping it.

The SHA cache records which chunker version cut the stored chunks. When only
that version moved, the vectors live in the same space and stay usable until
each file is replaced, so the cache keeps every file, marked as changed. A
change of extensions keeps it too: they say which files are candidates, so a
file of an added one reads as added and one of a dropped one as removed. Any
other change (embedding model, collection) still means a clean rebuild:
vectors from two models must not mix.
"""
from __future__ import annotations

import json
from pathlib import Path

from lynx.chunking import CHUNKER_VERSION
from lynx.rag_manager import FILE_HASHES_SCHEMA_VERSION, CodebaseRAG


def _rag(tmp_path, snapshot_changes: dict) -> CodebaseRAG:
    rag = CodebaseRAG.__new__(CodebaseRAG)
    rag.embedding_model_name = "BAAI/bge-small-en-v1.5"
    rag.collection_name = "demo"
    rag.supported_extensions = frozenset({".py"})
    rag.file_hashes_file = Path(tmp_path) / "file_hashes.json"
    snapshot = {**rag._file_hashes_snapshot(), **snapshot_changes}
    rag.file_hashes_file.write_text(json.dumps({
        "schema_version": FILE_HASHES_SCHEMA_VERSION,
        "config_snapshot": snapshot,
        "files": {"/src/a.py": {"sha256": "abc", "chunks": 3},
                  "/src/b.py": {"sha256": "def", "chunks": 0}},
    }), encoding="utf-8")
    return rag


def test_a_new_chunker_keeps_every_file_as_changed(tmp_path):
    rag = _rag(tmp_path, {"chunker_version": CHUNKER_VERSION - 1})
    files = rag._load_file_hashes()
    assert set(files) == {"/src/a.py", "/src/b.py"}          # not {}: no wipe
    assert all(entry["sha256"] is None for entry in files.values())
    assert files["/src/a.py"]["chunks"] == 3


def test_a_new_embedding_model_still_rebuilds_from_scratch(tmp_path):
    rag = _rag(tmp_path, {"chunker_version": CHUNKER_VERSION - 1,
                          "embedding_model_name": "another/model"})
    assert rag._load_file_hashes() == {}


def test_a_new_extension_keeps_the_hashes(tmp_path):
    # `lynx serve PATH` picks the extensions at every start: 1.13.0 reads
    # .ps1, .slang, .xaml and .axaml too, and a source with one such file
    # was embedded again from scratch.
    rag = _rag(tmp_path, {"supported_extensions": [".md", ".py"]})
    files = rag._load_file_hashes()
    assert files["/src/a.py"]["sha256"] == "abc"
    assert files["/src/b.py"]["sha256"] == "def"


def test_new_extensions_and_a_new_chunker_keep_every_file_as_changed(tmp_path):
    rag = _rag(tmp_path, {"supported_extensions": [".md", ".py"],
                          "chunker_version": CHUNKER_VERSION - 1})
    files = rag._load_file_hashes()
    assert set(files) == {"/src/a.py", "/src/b.py"}
    assert all(entry["sha256"] is None for entry in files.values())


def test_new_extensions_and_a_new_model_still_rebuild_from_scratch(tmp_path):
    rag = _rag(tmp_path, {"supported_extensions": [".md", ".py"],
                          "embedding_model_name": "another/model"})
    assert rag._load_file_hashes() == {}


def test_an_unchanged_snapshot_keeps_the_hashes(tmp_path):
    rag = _rag(tmp_path, {})
    assert rag._load_file_hashes()["/src/a.py"]["sha256"] == "abc"


# A language gains a grammar (GDScript) or loses it (its wheel is missing on
# this platform): the files of that extension were cut the other way, though
# their content is the same. The cache records which extensions had a grammar,
# so those files, and only those, are re-chunked in place.

_FILES = {"/src/a.py": {"sha256": "abc", "chunks": 3},
          "/src/player.gd": {"sha256": "gd1", "chunks": 1},
          "/src/README.md": {"sha256": "md1", "chunks": 2}}


def _rag_with_grammars(tmp_path, monkeypatch, stored, live) -> CodebaseRAG:
    import lynx.rag_manager as rm
    monkeypatch.setattr(rm, "grammar_extensions", lambda: sorted(live))
    rag = CodebaseRAG.__new__(CodebaseRAG)
    rag.embedding_model_name = "BAAI/bge-small-en-v1.5"
    rag.collection_name = "demo"
    rag.supported_extensions = frozenset({".py", ".gd", ".md"})
    rag.file_hashes_file = Path(tmp_path) / "file_hashes.json"
    payload = {"schema_version": FILE_HASHES_SCHEMA_VERSION,
               "config_snapshot": rag._file_hashes_snapshot(),
               "files": _FILES}
    if stored is not None:
        payload["grammars"] = sorted(stored)
    rag.file_hashes_file.write_text(json.dumps(payload), encoding="utf-8")
    return rag


def _changed(files: dict) -> set:
    return {path for path, entry in files.items() if entry["sha256"] is None}


def test_a_new_grammar_rechunks_only_its_files(tmp_path, monkeypatch):
    rag = _rag_with_grammars(tmp_path, monkeypatch,
                             stored={".py"}, live={".py", ".gd"})
    files = rag._load_file_hashes()
    assert _changed(files) == {"/src/player.gd"}
    assert files["/src/a.py"]["sha256"] == "abc"


def test_a_grammar_that_went_away_rechunks_its_files(tmp_path, monkeypatch):
    rag = _rag_with_grammars(tmp_path, monkeypatch,
                             stored={".py", ".gd"}, live={".py"})
    assert _changed(rag._load_file_hashes()) == {"/src/player.gd"}


def test_a_cache_without_the_list_was_cut_without_gdscript(tmp_path, monkeypatch):
    with_gd = _rag_with_grammars(tmp_path, monkeypatch,
                                 stored=None, live={".py", ".gd"})
    assert _changed(with_gd._load_file_hashes()) == {"/src/player.gd"}
    without_gd = _rag_with_grammars(tmp_path, monkeypatch,
                                    stored=None, live={".py"})
    assert _changed(without_gd._load_file_hashes()) == set()


def test_a_new_revision_of_a_language_s_chunks_rechunks_only_its_files(tmp_path, monkeypatch):
    # The C and C++ chunks got their functions' names (chunking.LANGUAGE_REVISIONS):
    # a cache written before records `.cpp`, this install `.cpp@2`.
    import lynx.rag_manager as rm
    monkeypatch.setattr(rm, "grammar_extensions", lambda: [".cpp", ".h", ".py"])
    rag = CodebaseRAG.__new__(CodebaseRAG)
    rag.embedding_model_name = "BAAI/bge-small-en-v1.5"
    rag.collection_name = "demo"
    rag.supported_extensions = frozenset({".cpp", ".h", ".py"})
    rag.file_hashes_file = Path(tmp_path) / "file_hashes.json"
    files = {"/src/a.py": {"sha256": "abc"}, "/src/m.cpp": {"sha256": "c1"}, "/src/m.h": {"sha256": "h1"}}
    for stored in ([".cpp", ".h", ".py"], [".cpp@1", ".h@1", ".py"], None):
        payload = {"schema_version": FILE_HASHES_SCHEMA_VERSION, "config_snapshot": rag._file_hashes_snapshot(),
                   "files": files, **({"grammars": stored} if stored else {})}
        rag.file_hashes_file.write_text(json.dumps(payload), encoding="utf-8")
        assert _changed(rag._load_file_hashes()) == {"/src/m.cpp", "/src/m.h"}, stored
    rag._file_hashes = {p: dict(e) for p, e in files.items()}
    rag._save_file_hashes()
    assert _changed(rag._load_file_hashes()) == set(), "saved with the revision, read back as is"


def test_a_saved_cache_reads_back_unchanged(tmp_path, monkeypatch):
    rag = _rag_with_grammars(tmp_path, monkeypatch,
                             stored={".py"}, live={".py", ".gd"})
    rag._file_hashes = {p: dict(e) for p, e in _FILES.items()}
    rag._save_file_hashes()
    assert _changed(rag._load_file_hashes()) == set()
