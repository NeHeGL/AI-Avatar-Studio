@echo off
rem build_windows.bat - builds the Release version of AI Avatar Studio: dist\AI-Avatar-Studio.exe.
rem Needs uv (https://docs.astral.sh/uv/). Optional argument: the version stamped into the build (e.g. v1.2.0).
rem The GitHub "Release" workflow runs this same script, then zips the .exe with README.md and app_image.jpg.
cd /d "%~dp0"
rem -- uv: if it is missing, offer to install it with winget --
where uv >nul 2>&1
if errorlevel 1 if not defined CI (
    echo uv was not found - see https://docs.astral.sh/uv/
    choice /m "Install uv now with winget"
    if not errorlevel 2 winget install -e --id astral-sh.uv --accept-package-agreements --accept-source-agreements
    set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
)

uv run --no-project --python 3.11 build_standalone.py %1
set "RC=%errorlevel%"
if not defined CI pause
exit /b %RC%
