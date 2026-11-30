"""The graph build steps aside while a measurement runs (lynx/pause.py): with
the file LYNX_PAUSE_FILE names present it waits at its next step, and the
graph stays whole for the queries a server answers meanwhile.

A shared server restarted after an extractor change rebuilds the graph of a
1.4-million-line library from scratch: only the embeddings used to wait, and
the graph build ran through the measurement turns of the machine."""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from lynx import pause
from lynx.graph import GraphLayer

FILES = {"a.py": "def a():\n    return b()\n", "b.py": "def b():\n    return 1\n"}


def _layer(tmp_path: Path) -> GraphLayer:
    code = tmp_path / "code"
    for rel, text in FILES.items():
        (code / rel).parent.mkdir(parents=True, exist_ok=True)
        (code / rel).write_text(text, encoding="utf-8")
    return GraphLayer(storage_dir=tmp_path / "graph", codebase_path=code, supported_extensions=[".py"])


def test_a_build_waits_while_the_file_is_there_and_the_graph_stays_whole(tmp_path, monkeypatch):
    layer = _layer(tmp_path)
    layer.rebuild(force=True)
    nodes = layer.graph.number_of_nodes()
    flag = tmp_path / "measuring.txt"
    flag.write_text("x", encoding="utf-8")
    monkeypatch.setenv("LYNX_PAUSE_FILE", str(flag))
    monkeypatch.setattr(pause, "PAUSE_POLL_SECONDS", 0.02)
    done = []
    th = threading.Thread(target=lambda: done.append(layer.rebuild(force=True)))
    th.start()
    time.sleep(0.3)
    try:
        assert not done, "the build went on while the file was there"
        with layer.reading(timeout=1) as G:         # it waits before taking the graph
            assert G.number_of_nodes() == nodes
    finally:
        flag.unlink()
        th.join(timeout=10)
    assert done, "the build did not resume once the file was gone"


def test_a_full_build_waits_everywhere_an_incremental_one_not_in_its_resolution(tmp_path, monkeypatch):
    layer = _layer(tmp_path)
    seen: list = []
    monkeypatch.setattr(layer, "_pause_point", lambda: seen.append(sys._getframe(1).f_code.co_name))

    layer.rebuild(force=True)
    # once before it takes the graph, then once per file, and in its resolution
    assert seen.count("rebuild") == 1 + len(FILES) and "_resolve_raw_calls" in seen, seen

    # one file changed: its build waits, its resolution starts from no
    # cross-file edge and must not leave the graph so for a whole turn
    seen.clear()
    (tmp_path / "code" / "b.py").write_text("def b():\n    return 2\n", encoding="utf-8")
    layer.rebuild()
    assert "rebuild" in seen and not {"_resolve_raw_calls", "_resolve_raw_inherits"} & set(seen), seen

    # the watcher's update waits before it takes the graph, and only there
    seen.clear()
    (tmp_path / "code" / "b.py").write_text("def b():\n    return 3\n", encoding="utf-8")
    assert layer.update_file(str(tmp_path / "code" / "b.py"))
    assert seen == ["update_file"], seen
