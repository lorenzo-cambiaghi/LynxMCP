"""Docs that name what the code no longer has (lynx/doc_drift.py)."""
from __future__ import annotations

from lynx.doc_drift import doc_drift_of

GUIDE = """# Guide

See [the main module](../src/app.py), [the old one](../src/old.py) and [the site](https://example.com/x.md).
The other repository has [its notes](../../elsewhere/notes.md).
Code lives in `src/app.py` and `src/gone.py`; the package one is `pkg/util.py`.
Routes like `/api/v1/openapi.json` and repos like `owner/Thing.Json` are not files.
The workflow is `.github/workflows/ci.yml`.
Call `known_func()` or `gone_func()`, with `GITHUB_TOKEN` set.
A link is written `[text](nowhere/example.py)`; from the root, [the app](/src/app.py) and [the lost](/src/lost.py).
The header is `src/Missing.PY`.
<img src="img/gone.png" alt="a picture renamed since"> <a href="../src/app.py">the app</a>

```bash
cat src/fenced_away.py
`also_fenced_away()`
```

````markdown
```python
`src/fenced_too.py`, still inside: the inner fence opens nothing
```
````
"""


def _source(tmp_path):
    root = tmp_path / "repo"
    files = {
        "src/app.py": "def known_func():\n    return 1\n",
        "src/pkg/util.py": "X = 1\n",
        ".github/workflows/ci.yml": "on: push\n",
        "docs/guide.md": GUIDE,
        "CHANGELOG.md": "Removed [the old module](src/old.py) and `src/old.py`.\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    return {"path": str(root), "supported_extensions": [".py", ".md"]}


def test_a_missing_link_is_certain_and_a_missing_path_likely(tmp_path, monkeypatch):
    import lynx.dead_code

    def no_read(files):
        raise AssertionError("the code was read for names nobody asked for")

    monkeypatch.setattr(lynx.dead_code, "word_counts", no_read)
    out = doc_drift_of(_source(tmp_path))
    got = [(f["doc"], f["line"], f["ref"], f["level"]) for f in out["findings"]]
    assert got == [("docs/guide.md", 3, "../src/old.py", "certain"),
                   ("docs/guide.md", 9, "/src/lost.py", "certain"),
                   ("docs/guide.md", 11, "img/gone.png", "certain"),
                   ("docs/guide.md", 5, "src/gone.py", "likely"),
                   ("docs/guide.md", 10, "src/Missing.PY", "likely")], got
    assert out["counts"] == {"certain": 3, "likely": 2}


def test_a_name_no_code_file_writes_is_possible_and_listed_only_when_asked(tmp_path):
    out = doc_drift_of(_source(tmp_path), include_possible=True)
    possible = [f["ref"] for f in out["findings"] if f["level"] == "possible"]
    assert possible == ["gone_func()"], possible
