@echo off
setlocal
title AI Avatar Studio
cd /d "%~dp0.."

:: Shared by the six "Start AI Avatar Studio ..." launchers:  start.bat  app^|web  16^|8^|4
:: app = its own window, web = a browser tab. The number is how MiniCPM is loaded (16 = as downloaded, 8 or 4 = compressed: less graphics memory).
set AVATAR_WINDOW=%~1
set AVATAR_MINICPM_BITS=%~2
set AVATAR_LLM_MODE=relaxed

:: MiniCPM-o 4.5 hears, sees and replies; Qwen3-TTS speaks (set AVATAR_MINICPM_VOICE=minicpm to let MiniCPM speak instead)
set AVATAR_ENGINE=minicpm
set AVATAR_MINICPM_VOICE=
:: the face model compressed to 4-bit: about 2 GB less graphics memory
set AVATAR_FACE_BITS=4

:: -- Python environment missing? Set it up first. (The chat brain, video renderer and models are then downloaded by the app itself, with progress on its start screen.)
set "NEED="
if not exist "ml\.venv\Scripts\python.exe" set NEED=1
if not defined NEED "ml\.venv\Scripts\python.exe" -c "import importlib.util as u,sys;sys.exit(0 if all(u.find_spec(m) for m in ('fastapi','torch','qwen_tts','transformers')) else 1)" >nul 2>&1
if not defined NEED if errorlevel 1 set NEED=1
if defined NEED (
    echo  [INFO] AI Avatar Studio is not fully installed yet. Running the installer...
    echo.
    set AVATAR_AUTO_INSTALL=1
    set AVATAR_BASE_ONLY=1
    call "%~dp0..\install.bat"
    set AVATAR_AUTO_INSTALL=
    set AVATAR_BASE_ONLY=
    if errorlevel 1 (
        echo  [ERROR] Installation failed. Fix the errors above and try again.
        pause
        exit /b 1
    )
)

echo Closing any old AI Avatar Studio servers first...
powershell -NoProfile -Command "foreach($p in 8765,8770,8771,8772,8773,8774){Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }}"
timeout /t 2 /nobreak >nul
echo Starting AI Avatar Studio (it opens in a moment)...
rem The server runs hidden (no console window); its log is data\_server.log. Use "Stop AI Avatar Studio.bat" to close it.
powershell -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath 'ml\.venv\Scripts\python.exe' -ArgumentList 'start_all.py' -WindowStyle Hidden -RedirectStandardOutput 'data\_server.log' -RedirectStandardError 'data\_server.err'"
