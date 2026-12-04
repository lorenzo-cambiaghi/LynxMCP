@echo off
REM ===========================================================================
REM  bootstrap.bat - first-run installer + UI launcher for the Windows build.
REM
REM  Installed to %LOCALAPPDATA%\Lynx alongside uv.exe by the Inno Setup
REM  installer. The Start Menu / desktop shortcut points here, so a console
REM  window opens showing the one-time ~1 GB download, then the UI starts.
REM
REM  Everything is kept under %LOCALAPPDATA%\Lynx so we never touch the
REM  system Python or PATH. Uninstall removes the program; you can also
REM  delete %LOCALAPPDATA%\Lynx to reclaim the downloaded environment.
REM ===========================================================================

setlocal EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
set "DATA_DIR=%LOCALAPPDATA%\Lynx"
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%"

REM Isolate uv: tools, shims and cache all live under the data dir.
set "UV_TOOL_DIR=%DATA_DIR%\uv\tools"
set "UV_TOOL_BIN_DIR=%DATA_DIR%\uv\bin"
set "UV_CACHE_DIR=%DATA_DIR%\uv\cache"
if not exist "%UV_TOOL_DIR%"     mkdir "%UV_TOOL_DIR%"
if not exist "%UV_TOOL_BIN_DIR%" mkdir "%UV_TOOL_BIN_DIR%"
if not exist "%UV_CACHE_DIR%"    mkdir "%UV_CACHE_DIR%"

REM Stable config path (a shortcut-launched process has an unpredictable cwd).
set "RAG_CONFIG_PATH=%DATA_DIR%\config.json"

set "UV_BIN=%SCRIPT_DIR%uv.exe"
set "LYNX_BIN=%UV_TOOL_BIN_DIR%\lynx.exe"

REM Published on PyPI as lynx-mcp (the import package and CLI are `lynx`).
set "LYNX_PKG=lynx-mcp"

echo.
echo    /\     /\
echo   {  `---'  }   LynxMCP
echo   {  O   O  }   100%% local semantic code search for your AI coding assistant
echo   ~~^>  V  ^<~~
echo    \  \^|/  /
echo     `-----'
echo.

if not exist "%UV_BIN%" (
    echo X  Bundled uv.exe not found at "%UV_BIN%".
    echo    Try reinstalling Lynx. Press any key to close.
    pause >nul
    exit /b 1
)

REM --- read bundled installer version (if present) ---------------------------
set "BUNDLED_VERSION="
if exist "%SCRIPT_DIR%VERSION" (
    set /p BUNDLED_VERSION=<"%SCRIPT_DIR%VERSION"
)
set "STAMP_FILE=%DATA_DIR%\.installer_version"
set "INSTALLED_VERSION="
if exist "%STAMP_FILE%" (
    set /p INSTALLED_VERSION=<"%STAMP_FILE%"
)

REM --- first run: install lynx via uv (downloads ~1 GB once) ---------------
set "NEED_INSTALL=0"
if not exist "%LYNX_BIN%" set "NEED_INSTALL=1"
"%UV_BIN%" tool list 2>nul | findstr /b /c:"lynx-mcp" >nul
if errorlevel 1 set "NEED_INSTALL=1"

if "!NEED_INSTALL!"=="1" (
    echo [Lynx] First launch -- setting up. This downloads ~1 GB once and can
    echo        take several minutes. Subsequent launches are instant.
    echo.
    "%UV_BIN%" tool install --force "%LYNX_PKG%"
    if errorlevel 1 (
        echo.
        echo X  Setup failed. Check your internet connection and try again.
        pause >nul
        exit /b 1
    )
    if defined BUNDLED_VERSION (
        >"%STAMP_FILE%" echo !BUNDLED_VERSION!
    )
    echo.
    echo [Lynx] Core install complete.
) else if defined BUNDLED_VERSION if not "!BUNDLED_VERSION!"=="!INSTALLED_VERSION!" (
    echo [Lynx] Updating Lynx environment to v!BUNDLED_VERSION!...
    echo.
    "%UV_BIN%" tool upgrade "%LYNX_PKG%"
    if errorlevel 1 (
        echo.
        echo [Lynx] Warning: could not upgrade right now ^(offline?^); launching existing install.
        echo.
    ) else (
        >"%STAMP_FILE%" echo !BUNDLED_VERSION!
        echo.
        echo [Lynx] Update complete.
    )
)

if not exist "%LYNX_BIN%" (
    echo X  Install finished but "%LYNX_BIN%" is missing. Press any key to close.
    pause >nul
    exit /b 1
)

REM --- write default config + pre-download embedding model (once) ----------
if not exist "%RAG_CONFIG_PATH%" (
    echo [Lynx] Writing default config + downloading embedding model ^(~130 MB^)...
    "%LYNX_BIN%" manager init --non-interactive --output "%RAG_CONFIG_PATH%"
    echo [Lynx] Setup done.
    echo.
)

REM --- launch the web UI (opens the browser; Ctrl+C here to stop) ----------
echo [Lynx] Starting LynxManager -- your browser will open shortly.
echo [Lynx] Press Ctrl+C in this window to stop the server.
echo.
"%LYNX_BIN%" manager ui

echo.
echo [Lynx] Server stopped. Press any key to close this window.
pause >nul
endlocal
