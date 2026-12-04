#!/usr/bin/env bash
# bootstrap.sh — first-run installer + UI launcher for the macOS Lynx.app.
#
# Lives in Lynx.app/Contents/Resources/. Run inside Terminal.app by the
# bundle's MacOS/Lynx launcher, so the user sees the one-time ~1 GB
# download and can Ctrl+C the UI server.
#
# Everything is kept inside a private per-user data dir so we never touch
# the system Python or PATH. Uninstall = drag Lynx.app to the Trash and
# delete ~/Library/Application Support/Lynx.

set -euo pipefail

# --- where this script lives (Contents/Resources) ---------------------------
RES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- private, self-contained data dir ---------------------------------------
DATA_DIR="$HOME/Library/Application Support/Lynx"
mkdir -p "$DATA_DIR"

# Isolate uv: tools + their bin shims live under DATA_DIR, not ~/.local.
export UV_TOOL_DIR="$DATA_DIR/uv/tools"
export UV_TOOL_BIN_DIR="$DATA_DIR/uv/bin"
# Keep uv's own cache local too, so a clean uninstall removes everything.
export UV_CACHE_DIR="$DATA_DIR/uv/cache"
mkdir -p "$UV_TOOL_DIR" "$UV_TOOL_BIN_DIR" "$UV_CACHE_DIR"

# Stable config location (an app launched from Finder has an unpredictable cwd).
export RAG_CONFIG_PATH="$DATA_DIR/config.json"

# --- pick the bundled uv binary for this Mac's architecture -----------------
ARCH="$(uname -m)"
case "$ARCH" in
    arm64)  UV_BIN="$RES_DIR/uv-arm64" ;;
    x86_64) UV_BIN="$RES_DIR/uv-x86_64" ;;
    *)      echo "❌ Unsupported architecture: $ARCH"; UV_BIN="$RES_DIR/uv-x86_64" ;;
esac

if [ ! -x "$UV_BIN" ]; then
    # Fallback: whichever single bundled binary exists, or uv on PATH.
    if [ -x "$RES_DIR/uv-arm64" ]; then UV_BIN="$RES_DIR/uv-arm64"
    elif [ -x "$RES_DIR/uv-x86_64" ]; then UV_BIN="$RES_DIR/uv-x86_64"
    elif command -v uv >/dev/null 2>&1; then UV_BIN="$(command -v uv)"
    else
        echo "❌ No bundled 'uv' binary found in $RES_DIR and none on PATH."
        echo "   Press Enter to close this window."
        read -r _
        exit 1
    fi
fi

LYNX_BIN="$UV_TOOL_BIN_DIR/lynx"

# Published on PyPI as lynx-mcp (the import package and CLI are `lynx`).
LYNX_PKG="lynx-mcp"

cat <<'BANNER'
   /\     /\
  {  `---'  }   LynxMCP
  {  O   O  }   100% local semantic code search for your AI coding assistant
  ~~>  V  <~~
   \  \|/  /
    `-----'
BANNER
echo

# --- read bundled installer version (if present) ----------------------------
BUNDLED_VERSION=""
if [ -f "$RES_DIR/VERSION" ]; then
    BUNDLED_VERSION="$(tr -d '[:space:]' < "$RES_DIR/VERSION")"
fi
STAMP_FILE="$DATA_DIR/.installer_version"
INSTALLED_VERSION=""
if [ -f "$STAMP_FILE" ]; then
    INSTALLED_VERSION="$(tr -d '[:space:]' < "$STAMP_FILE")"
fi

# The exact version this app brings, so the stamp says what is installed: an
# upgrade that finds nothing newer on PyPI succeeds as well. A build with no
# release version (0.0.0-dev) takes the latest.
LYNX_SPEC="$LYNX_PKG"
case "$BUNDLED_VERSION" in
    ''|*[!0-9.]*) ;;
    *) LYNX_SPEC="$LYNX_PKG==$BUNDLED_VERSION" ;;
esac

# --- first run: install lynx via uv (downloads ~1 GB once) ------------------
if [ ! -x "$LYNX_BIN" ] || ! "$UV_BIN" tool list 2>/dev/null | grep -Eq '^lynx(-mcp)?([[:space:]]|$)'; then
    echo "[Lynx] First launch — setting up (this downloads ~1 GB once and"
    echo "       can take several minutes on a slow connection). Subsequent"
    echo "       launches are instant."
    echo
    if "$UV_BIN" tool install --force "$LYNX_SPEC"; then
        if [ -n "$BUNDLED_VERSION" ]; then
            printf '%s' "$BUNDLED_VERSION" > "$STAMP_FILE"
        fi
    elif [ "$LYNX_SPEC" != "$LYNX_PKG" ]; then
        # Not on PyPI's mirrors yet: the latest will do, unstamped, and the
        # next launch tries this version again.
        echo "[Lynx] v$BUNDLED_VERSION is not available yet; installing the latest release."
        "$UV_BIN" tool install --force "$LYNX_PKG"
    else
        echo
        echo "X  Setup failed. Check your internet connection and try again."
        exit 1
    fi
    echo
    echo "[Lynx] Core install complete."
elif [ -n "$BUNDLED_VERSION" ] && [ "$BUNDLED_VERSION" != "$INSTALLED_VERSION" ]; then
    echo "[Lynx] Updating Lynx environment to v$BUNDLED_VERSION..."
    echo
    if "$UV_BIN" tool install --force "$LYNX_SPEC"; then
        printf '%s' "$BUNDLED_VERSION" > "$STAMP_FILE"
        echo
        echo "[Lynx] Update complete."
    else
        echo
        echo "[Lynx] Warning: could not update right now (offline?); launching existing install."
        echo
    fi
fi

if [ ! -x "$LYNX_BIN" ]; then
    echo "❌ Install finished but '$LYNX_BIN' is missing. Press Enter to close."
    read -r _
    exit 1
fi

# --- write a default config + pre-download the embedding model (once) -------
if [ ! -f "$RAG_CONFIG_PATH" ]; then
    echo "[Lynx] Writing default config + downloading embedding model (~130 MB)..."
    "$LYNX_BIN" manager init --non-interactive --output "$RAG_CONFIG_PATH"
    echo "[Lynx] Setup done."
    echo
fi

# --- launch the web UI (opens the browser; Ctrl+C here to stop) -------------
echo "[Lynx] Starting LynxManager — your browser will open shortly."
echo "[Lynx] Press Ctrl+C in this window to stop the server."
echo
exec "$LYNX_BIN" manager ui
