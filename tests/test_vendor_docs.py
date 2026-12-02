"""The docs of outside APIs tied to the code (lynx/vendor_docs.py): what a
page describes and whether it calls it deprecated, how a line's reference
finds its page, and where it shows: the file hook, describe_symbol,
doc_drift."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from lynx import vendor_docs as vd


def _page(folder: Path, name: str, url: str, body: str):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(f"---\nurl: {url}\nfetched_at: x\n---\n\n{body}\n", encoding="utf-8")


def _docs(root: Path) -> Path:
    dump = root / "unity" / "_dump"
    _page(dump, "raycast.md", "https://docs.example/ScriptReference/Physics.Raycast.html",
          "# Physics.Raycast\n\nCasts a ray against all colliders in the Scene.")
    _page(dump, "find.md", "https://docs.example/ScriptReference/Object.FindObjectOfType.html",
          "# Object.FindObjectOfType\n\nObsolete: Object.FindObjectOfType has been deprecated. "
          "Use Object.FindFirstObjectByType instead.\n\nReturns the first active loaded object.")
    _page(dump, "force.md", "https://docs.example/ScriptReference/Rigidbody.AddForce.html",
          "# Rigidbody.AddForce\n\nAdds a force to the Rigidbody.")
    _page(root / "py" / "_dump", "api.md", "https://docs.example/api.html",
          "# Developer Interface\n\n## Main Interface\n\nrequests.get(url, params=None)\n\nSends a GET request.")
    return root


CODE = """using UnityEngine;
class Car : MonoBehaviour {
    void Start() {
        var hit = Physics.Raycast(transform.position, Vector3.down);
        var other = Object.FindObjectOfType<Car>();
        rb.AddForce(Vector3.up);
        // Physics.Raycast in a comment is no call
        Debug.Log("Object.FindObjectOfType in a string is none either");
        this.Raycast();
    }
}
"""


def test_a_page_says_what_it_describes_and_whether_it_is_deprecated(tmp_path):
    pages = {p["url"].rsplit("/", 1)[-1]: p for p in vd.read_pages(_docs(tmp_path) / "unity" / "_dump")}
    assert "Physics.Raycast" in pages["Physics.Raycast.html"]["names"]
    assert not pages["Physics.Raycast.html"]["deprecated"]
    find = pages["Object.FindObjectOfType.html"]
    assert find["deprecated"] and "deprecated" in find["note"]
    py = vd.read_pages(tmp_path / "py" / "_dump")[0]
    assert "requests.get" in py["names"], "a dotted name opening a line of the page"
    _page(tmp_path / "more", "by.md", "https://docs.example/ScriptReference/Object.FindObjectsByType.html",
          "# Object.FindObjectsByType\n\n**Obsolete**: These overloads are obsolete because they take a sort mode.")
    partly = vd.read_pages(tmp_path / "more")[0]
    assert not partly["deprecated"] and partly["partly"], "some of its forms, not the API"


def test_the_lines_of_code_find_the_pages_of_what_they_call(tmp_path):
    index = vd.index_for(vd.dump_dirs(_docs(tmp_path)))
    found = {x["api"]: x for x in vd.links(CODE, index)}
    assert set(found) == {"Physics.Raycast", "Object.FindObjectOfType", "AddForce"}, \
        "comments, strings and this.x are no calls"
    assert found["Object.FindObjectOfType"]["deprecated"] and found["Object.FindObjectOfType"]["lines"] == [5]
    assert found["AddForce"]["how"] == "member", "rb names no type: one page alone has AddForce"
    assert found["Physics.Raycast"]["lines"] == [4], "not the comment of line 7, not this.Raycast of line 9"
    other = vd.links("Feedback.AddForce(x);\nvar y = rb.addforce(1);\n", index)
    assert other == [], "a type's own AddForce, and another spelling, are not Rigidbody.AddForce"
    _page(tmp_path / "unity" / "_dump", "force2d.md", "https://docs.example/ScriptReference/Rigidbody2D.AddForce.html",
          "# Rigidbody2D.AddForce\n\nAdds a force to the Rigidbody2D.")
    two = vd.index_for(vd.dump_dirs(tmp_path))
    assert vd.links("rb.AddForce(up);\n", two) == [], "two pages have AddForce: rb names neither"
    assert vd.links(CODE, index, first=4, last=4)[0]["api"] == "Physics.Raycast", "a symbol's own lines"
    lines = vd.line_for(vd.links(CODE, index))
    assert lines[0].startswith("Deprecated by its vendor's docs: Object.FindObjectOfType (line 5)")
    assert "Physics.Raycast https://docs.example/ScriptReference/Physics.Raycast.html" in lines[1]
    _page(tmp_path / "unity" / "_dump", "lerp.md", "https://docs.example/ScriptReference/Mathf.Lerp.html",
          "# Mathf.Lerp\n\nLinearly interpolates.")
    assert vd.index_for(vd.dump_dirs(tmp_path)) is not index, "a page more: the index is read again"


def test_doc_drift_lists_the_calls_their_vendor_s_docs_deprecate(tmp_path, capsys):
    from lynx import cli
    storage = tmp_path / "storage"
    _docs(storage)
    code = tmp_path / "game"
    (code / "Assets").mkdir(parents=True)
    (code / "Assets" / "Car.cs").write_text(CODE, encoding="utf-8")
    (code / "README.md").write_text("# Game\n", encoding="utf-8")
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"config_version": 2, "storage_path": str(storage), "sources": {
        "game": {"type": "codebase", "path": str(code), "supported_extensions": [".cs", ".md"]}}}),
        encoding="utf-8")
    assert cli.main(["doc-drift", "--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "vendor's docs call deprecated" in out and "Assets/Car.cs:5  Object.FindObjectOfType" in out
    assert "Physics.Raycast" not in out, "a call its docs do not deprecate is no drift"


def test_the_file_hook_and_describe_symbol_name_the_docs(tmp_path):
    from lynx._format import _format_describe_symbol
    from lynx.file_context import read_lines
    index = vd.index_for(vd.dump_dirs(_docs(tmp_path)))
    found = vd.links(CODE, index)
    assert any(line.startswith("Deprecated by its vendor's docs") for line in read_lines({"vendor_docs": found}))
    text = _format_describe_symbol("Car.Start", {"definition": [{"symbol": "Car.Start", "file": "Car.cs",
                                                                 "start_line": 3, "end_line": 10}],
                                                 "vendor_docs": found})
    assert "OUTSIDE APIS IT CALLS, WITH THEIR DOCS:" in text and "DEPRECATED" in text


@pytest.mark.parametrize("url, body, deprecated", [
    ("https://d.example/Object.FindFirstObjectByType.html",
     "# Object.FindFirstObjectByType\n\nReplaces the deprecated Object.FindObjectOfType.", False),
    ("https://d.example/system.net.http.httpclient",
     "# HttpClient\n\nUnlike the obsolete WebClient, HttpClient is async.", False),
    ("https://d.example/Grid.Bake.html", "# Grid.Bake\n\nThe parameter `mode` is deprecated.", False),
    ("https://d.example/Object.FindFirstObjectByType.html",
     "# Object.FindFirstObjectByType\n\nObject.FindObjectOfType is deprecated: call this one.", False),
    ("https://d.example/Grid.Build.html", "# Grid.Build\n\nThis replaces Grid.Bake, which is deprecated.", False),
    ("https://d.example/Grid.Bake.html", "# Grid.Bake\n\nThis method is deprecated; use Grid.Build.", True),
    ("https://d.example/system.net.webclient",
     "# WebClient\n\n```\n[System.Obsolete(\"Use HttpClient\")]\npublic class WebClient\n```", True),
    ("https://d.example/os.html", "# os\n\n" + "".join(f"os.f{i}(x)\n\n" for i in range(8))
     + "os.f3 is deprecated.", False),
    ("https://d.example/system.net.webclient", "# WebClient Class\n\nThe WebRequest, HttpWebRequest, ServicePoint, "
     "and WebClient classes are obsolete. Use HttpClient instead.", True),
    ("https://d.example/optparse.html", "# optparse\n\nDeprecated since version 3.2: The optparse module is "
     "deprecated.\n\n" + "".join(f"optparse.f{i}(x)\n\n" for i in range(8)), True),
    ("https://d.example/Grid.Bake.html", "# Grid.Bake\n\nThis method is obsolete. Some overloads were removed earlier.",
     True),
    ("https://d.example/Grid.Bake.html", "# Grid.Bake\n\nMarked obsolete in Unity 2018.3.", True),
    ("https://d.example/Rigidbody.velocity.html", "# Rigidbody.velocity\n\nRigidbody2D.velocity.x is deprecated.",
     False),
])
def test_only_the_page_s_own_api_is_deprecated_by_its_words(tmp_path, url, body, deprecated):
    _page(tmp_path / "d", "p.md", url, body)
    assert vd.read_pages(tmp_path / "d")[0]["deprecated"] is deprecated


def test_mdn_names_other_languages_references_and_guesses(tmp_path):
    _page(tmp_path / "mdn", "qs.md", "https://developer.mozilla.org/en-US/docs/Web/API/Document/querySelector",
          "# querySelector\n\nReturns the first Element.")
    _page(tmp_path / "mdn", "ts.md", "https://d.example/elements", "# Element: toggleAttribute() method\n\nToggles.")
    assert [p["names"] for p in vd.read_pages(tmp_path / "mdn")] == [["Document.querySelector"],
                                                                      ["Element.toggleAttribute"]]
    got = [r for _l, r in vd.refs_in("std::regex_match(s); ptr->Foo(); $db->query(); x = 1  # Physics.Raycast\n")]
    assert got == ["std.regex_match", "ptr.Foo", "db.query"]
    index = vd.Index(vd.read_pages(_docs(tmp_path) / "unity" / "_dump"))
    (tmp_path / "a.cs").write_text("var o = Object.FindObjectOfType<Car>();\nvar p = helper.FindObjectOfType();\n",
                                   encoding="utf-8")
    uses = vd.deprecated_uses(str(tmp_path), ["a.cs"], index)
    assert [(u["line"], u["uses"]) for u in uses] == [(1, 1)], "a use tied by its member's name alone is no claim"
