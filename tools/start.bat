@echo off
setlocal
title AI Avatar Studio
cd /d "%~dp0.."

:: Shared by the six "Start AI Avatar Studio ..." launchers:  start.bat  app^|web  16^|8^|4
:: app = its own window, web = a browser tab. The number is how MiniCPM is loaded (16 = as downloaded, 8 or 4 = compressed: less graphics memory).
set AVATAR_WINDOW=%~1
set AVATAR_MINICPM_BITS=%~2
if not defined AVATAR_MINICPM_BITS set AVATAR_MINICPM_BITS=8
set AVATAR_LLM_MODE=relaxed

:: the face model compressed to 4-bit: about 2 GB less graphics memory
set AVATAR_FACE_BITS=4

:: -- Not installed yet? Set up the three Python environments. (Missing models are then downloaded by the app, with progress on its start screen.)
set "NEED="
for %%E in (ml ml\minicpm ml\voice) do if not exist "%%E\.venv\Scripts\python.exe" set NEED=1
if defined NEED (
    echo  [INFO] AI Avatar Studio is not installed yet. Running the installer...
    echo.
    set AVATAR_AUTO_INSTALL=1
    call "%~dp0..\install.bat"
    set AVATAR_AUTO_INSTALL=
)

echo Closing any old AI Avatar Studio servers first...
powershell -NoProfile -Command "foreach($p in 8765,8770,8771,8772,8773,8774){Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }}"
timeout /t 2 /nobreak >nul
echo Starting AI Avatar Studio (it opens in a moment)...
rem The server runs hidden (no console window); its log is data\_server.log. Use "Stop AI Avatar Studio.bat" to close it.
powershell -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath 'ml\.venv\Scripts\python.exe' -ArgumentList 'start_all.py' -WindowStyle Hidden -RedirectStandardOutput 'data\_server.log' -RedirectStandardError 'data\_server.err'"
