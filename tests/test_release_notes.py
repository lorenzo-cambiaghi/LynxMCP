"""Tests for release notes extraction and desktop installer upgrade scripts."""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load_release_notes_module():
    spec = importlib.util.spec_from_file_location("release_notes", REPO / "scripts" / "release_notes.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_changelog_section_reads_real_changelog():
    mod = _load_release_notes_module()
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")

    section = mod.extract_changelog_section(changelog, "v1.15.0")
    assert "Upgrading from 1.14.0" in section
    assert "### Added" in section
    assert "## 1.14.0" not in section

    body = mod.build_release_body("v1.15.0", changelog)
    assert "Lynx-1.15.0-macos.dmg" in body
    assert "Lynx-Setup-1.15.0.exe" in body
    assert "lynx update" in body
    # The install steps come before a changelog section hundreds of lines long.
    assert body.index("Lynx-Setup-1.15.0.exe") < body.index("## What's new in v1.15.0\n\n")
    assert section in body


def test_extract_changelog_section_handles_missing_and_formats():
    mod = _load_release_notes_module()
    sample = (
        "# Changelog\n\n"
        "## Unreleased\n\nStuff\n\n"
        "## [2.0.0] — 2027-01-01\n\nBig release.\n\n"
        "## 1.9.0 - 2026-12-01\n\nOlder release.\n"
    )
    assert mod.extract_changelog_section(sample, "2.0.0") == "Big release."
    assert mod.extract_changelog_section(sample, "1.9.0") == "Older release."
    assert mod.extract_changelog_section(sample, "9.9.9") == ""

    fallback = mod.build_release_body("9.9.9", sample)
    assert "What's new" not in fallback
    assert "Lynx-9.9.9-macos.dmg" in fallback


def test_release_workflow_and_installers_support_upgrades():
    workflow = (REPO / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "scripts/release_notes.py" in workflow
    assert "body_path: release-body.md" in workflow
    assert r"installer\windows\VERSION" in workflow

    # The bundled version exactly: `uv tool upgrade` exits 0 when PyPI has
    # nothing newer, and the stamp would then name a version not installed.
    bat = (REPO / "installer" / "windows" / "bootstrap.bat").read_text(encoding="utf-8")
    assert ".installer_version" in bat
    assert 'set "LYNX_SPEC=%LYNX_PKG%==!BUNDLED_VERSION!"' in bat
    assert 'tool install --force "!LYNX_SPEC!"' in bat
    assert "tool upgrade" not in bat
    assert "Get-Process" in bat, "Windows does not replace files a running Lynx holds open"

    sh = (REPO / "installer" / "macos" / "bootstrap.sh").read_text(encoding="utf-8")
    assert ".installer_version" in sh
    assert 'LYNX_SPEC="$LYNX_PKG==$BUNDLED_VERSION"' in sh
    assert 'tool install --force "$LYNX_SPEC"' in sh
    assert "tool upgrade" not in sh
    assert r"\b" not in sh, "macOS BSD grep does not treat \\b as a word boundary"
