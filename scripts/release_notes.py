#!/usr/bin/env python3
"""Build a GitHub Release body: how to install, then the release's section
of CHANGELOG.md.

Pure stdlib so the GitHub Actions release job can run it with the runner's
system Python without installing Lynx or any dependencies.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# First, for whoever came for the download and reads nothing else.
INSTALL_BLOCK = """\
## ⬇️ Install Lynx: just download and open

**No terminal. No Python. Nothing to read.**

### 1. Download the file for your computer (in **Assets** below)
- 🍎 **Mac** → `Lynx-{version}-macos.dmg`
- 🪟 **Windows** → `Lynx-Setup-{version}.exe`

### 2. Open it and install
- 🍎 **Mac:** double-click the file, then drag **Lynx** into **Applications**.
- 🪟 **Windows:** double-click the file and click **Next / Install**.

### 3. Launch Lynx
- 🍎 **Mac:** open **Applications** → double-click **Lynx**.
- 🪟 **Windows:** click **Lynx** in the Start Menu (or desktop icon).

The first launch sets everything up by itself (a few minutes, just leave
the window open). When it's done, Lynx opens in your browser. 🎉 Already
have Lynx? Install the new file over it, and the next launch updates it.

> **😮 Did your computer show a warning?** It's normal and safe. Do this once:
> - 🍎 **Mac:** *right-click* **Lynx** → **Open** → **Open**.
> - 🪟 **Windows:** **More info** → **Run anyway**.

From a terminal instead: `uv tool install lynx-mcp` the first time, `lynx update` after.
"""


def normalize_version(raw: str) -> str:
    return (raw or "").strip().lstrip("vV")


def extract_changelog_section(changelog_text: str, version: str) -> str:
    """Return the markdown body under `## <version> ...` up to the next `## `."""
    ver = normalize_version(version)
    if not ver:
        return ""
    # Match `## 1.15.0`, `## 1.15.0 - 2026-12-03`, `## 1.15.0 — 2026-12-03`, `## [1.15.0]`.
    header_re = re.compile(
        rf"^##\s+\[?{re.escape(ver)}\]?(?:\s+[-–—].*|\s*)$"
    )
    lines = changelog_text.splitlines()
    start: int | None = None
    for idx, line in enumerate(lines):
        if header_re.match(line.strip()):
            start = idx + 1
            break
    if start is None:
        return ""

    body: list[str] = []
    for line in lines[start:]:
        if line.startswith("## "):
            break
        body.append(line)
    return "\n".join(body).strip()


def build_release_body(version: str, changelog_text: str) -> str:
    """Compose the GitHub Release body for `version`: the install steps,
    then what changed, so a long changelog never pushes them out of sight."""
    ver = normalize_version(version)
    parts = [INSTALL_BLOCK.format(version=ver or "latest").rstrip()]
    section = extract_changelog_section(changelog_text, ver)
    if section:
        parts.append(f"## What's new in v{ver}\n\n{section}")
    return "\n\n---\n\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build GitHub Release notes from CHANGELOG.md.")
    parser.add_argument("--version", required=True, help="Release version (with or without leading 'v').")
    parser.add_argument("--changelog", default="CHANGELOG.md", help="Path to CHANGELOG.md.")
    parser.add_argument("--output", default="", help="Write output to this file instead of stdout.")
    args = parser.parse_args(argv)

    changelog_path = Path(args.changelog)
    changelog_text = changelog_path.read_text(encoding="utf-8") if changelog_path.is_file() else ""
    body = build_release_body(args.version, changelog_text)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(body, encoding="utf-8")
    else:
        sys.stdout.write(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
