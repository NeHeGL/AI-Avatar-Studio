@echo off
rem Closes the app, the live face and the video renderer.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\stop.ps1"
echo AI Avatar Studio stopped.
timeout /t 2 /nobreak >nul
