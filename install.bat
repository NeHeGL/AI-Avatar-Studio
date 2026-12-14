@echo off
rem Installs everything AI Avatar Studio needs: Python 3.11 and three environments, the models (about 32 GB) and FFmpeg.
rem Safe to run again: finished steps are skipped and an interrupted download carries on. Needs an NVIDIA card and the internet.
setlocal
title AI Avatar Studio - Installer
cd /d "%~dp0"

rem -- uv builds the environments (and fetches Python). If it is not on this PC, a copy is put in tools\uv.
set "UVX=uv"
where uv >nul 2>&1
if errorlevel 1 set "UVX=%~dp0tools\uv\uv.exe"
if not "%UVX%"=="uv" if not exist "%UVX%" (
    echo Getting uv...
    powershell -NoProfile -Command "$ErrorActionPreference='Stop'; New-Item -ItemType Directory -Force tools\uv | Out-Null; Invoke-WebRequest https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip -OutFile tools\uv\uv.zip; Expand-Archive -Force tools\uv\uv.zip tools\uv"
    if errorlevel 1 ( echo [ERROR] Could not download uv. Check your internet connection. & pause & exit /b 1 )
)

"%UVX%" run --no-project --python 3.11 installer.py
set "RC=%errorlevel%"
if not "%RC%"=="0" echo [ERROR] Not everything was installed. Run install.bat again to carry on.
if not defined AVATAR_AUTO_INSTALL pause
exit /b %RC%
