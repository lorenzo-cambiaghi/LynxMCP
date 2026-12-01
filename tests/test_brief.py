"""The codebase map for agents' instruction files (lynx/brief.py)."""
from __future__ import annotations

import os

import networkx as nx

from lynx.brief import BEGIN, END, build, root_commands, write


def _graph(root, sizes: dict, refs: list) -> nx.DiGraph:
    """sizes: rel file -> lines; refs: (from rel, to rel) calls between them."""
    G = nx.DiGraph()
    for rel, n in sizes.items():
        path = os.path.normpath(os.path.join(str(root), rel))
        G.add_node(f"F:{rel}", kind="file", file=path, start_line=1, end_line=n, lang_key="python")
        G.add_node(f"f:{rel}", kind="function", label=f"f_{len(G)}", file=path, start_line=1, end_line=2)
    for a, b in refs:
        G.add_edge(f"f:{a}", f"f:{b}", relation="calls")
    return G


def test_the_brief_goes_between_its_markers_and_leaves_the_rest_alone(tmp_path):
    f = tmp_path / "CLAUDE.md"
    assert write(f, f"{BEGIN}\nfirst\n{END}\n") == "created"
    f.write_text("# Rules\nKeep it short.\n", encoding="utf-8")
    assert write(f, f"{BEGIN}\nfirst\n{END}\n") == "added"
    f.write_text(f.read_text(encoding="utf-8") + "\n## Mine\nafter\n", encoding="utf-8")
    assert write(f, f"{BEGIN}\nsecond\n{END}\n") == "updated"
    text = f.read_text(encoding="utf-8")
    assert text.startswith("# Rules\nKeep it short.\n") and text.endswith("## Mine\nafter\n")
    assert "second" in text and "first" not in text and text.count(BEGIN) == 1


def test_commands_come_from_the_manifests_at_the_root_only(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    (tmp_path / "bench" / "x").mkdir(parents=True)
    (tmp_path / "bench" / "x" / "X.csproj").write_text("<Project/>\n", encoding="utf-8")
    assert root_commands(tmp_path) == {"build": ["pip install -e ."], "test": ["pytest"]}


def test_parts_run_from_the_foundations_up_and_the_big_one_is_opened(tmp_path):
    sizes = {"src/core/a.py": 900, "src/core/b.py": 100, "src/app/m.py": 400, "src/util/u.py": 300,
             "src/web/w.py": 100, "tests/t.py": 50, "tools/x.py": 10}
    refs = [("src/app/m.py", "src/core/a.py"), ("src/core/a.py", "src/util/u.py"),
            ("src/app/m.py", "src/util/u.py"), ("src/core/b.py", "src/util/u.py"),
            ("src/web/w.py", "src/util/u.py"), ("tests/t.py", "src/app/m.py")]
    text = build(str(tmp_path), _graph(tmp_path, sizes, refs))
    inner = text.split("Inside `src`", 1)[1]
    assert inner.index("`util`") < inner.index("`core`") < inner.index("`app`"), inner
    assert "`util`: 1 files, 300 lines, used by 3 parts (a hub" in inner
    assert "Languages: Python (7 files)." in text
    assert "`lynx distill -- <command>`" in text


def test_the_decisions_in_force_go_in_the_brief(tmp_path):
    (tmp_path / "decisions").mkdir()
    (tmp_path / "decisions" / "0001-one-pool.md").write_text(
        "# One pool per thread\n\nStatus: accepted\nPinned: yes\n", encoding="utf-8")
    (tmp_path / "decisions" / "0002-old.md").write_text("# Old way\n\nStatus: superseded\n", encoding="utf-8")
    text = build(str(tmp_path), _graph(tmp_path, {"src/a.py": 10}, []))
    assert "- One pool per thread (`decisions/0001-one-pool.md`, pinned)" in text
    assert "Old way" not in text
    assert "Decisions in force" not in build(str(tmp_path / "src"), _graph(tmp_path, {"src/a.py": 10}, []))
