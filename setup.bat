@echo off
rem AI Avatar Studio: setup for Windows. Double-click for the menu, or name what you want: setup.bat app | web | app-max | web-max | stop | install | build | shortcuts
rem It prepares what is needed the first time. The GitHub release is built with: setup.bat build
setlocal
cd /d "%~dp0"
set "DO=%~1"
if defined DO goto :go
echo.
echo   AI Avatar Studio
echo.
echo     1. Start app
echo     2. Start web
echo     3. Start app ^(Max Quality^)
echo     4. Start web ^(Max Quality^)
echo     5. Stop
echo     6. Install or repair
echo     7. Build .exe
echo     8. Add to Start menu and desktop
echo.
choice /c 12345678Q /n /m "  Pick a number, or Q to quit: "
if errorlevel 9 exit /b 0
if errorlevel 8 set "DO=shortcuts" & goto :go
if errorlevel 7 set "DO=build" & goto :go
if errorlevel 6 set "DO=install" & goto :go
if errorlevel 5 set "DO=stop" & goto :go
if errorlevel 4 set "DO=web_max" & goto :go
if errorlevel 3 set "DO=app_max" & goto :go
if errorlevel 2 set "DO=web" & goto :go
if errorlevel 1 set "DO=app" & goto :go
:go
call :dispatch %2
set RC=%errorlevel%
rem a double-clicked window must not vanish before the problem can be read
if not "%RC%"=="0" if "%~1"=="" if not defined CI (
    echo.
    echo Something did not work. The messages above say why.
    pause
)
exit /b %RC%

:dispatch
set "DO=%DO:-=_%"
if /i "%DO%"=="app" goto :do_app
if /i "%DO%"=="web" goto :do_web
if /i "%DO%"=="app_max" goto :do_app_max
if /i "%DO%"=="web_max" goto :do_web_max
if /i "%DO%"=="stop" goto :do_stop
if /i "%DO%"=="install" goto :do_install
if /i "%DO%"=="build" goto :do_build
if /i "%DO%"=="shortcuts" goto :do_shortcuts
echo Use: setup.bat app | web | app-max | web-max | stop | install | build | shortcuts
exit /b 2

:do_app
call "tools\start.bat" app 8
exit /b %errorlevel%

:do_web
call "tools\start.bat" web 8
exit /b %errorlevel%

:do_app_max
call "tools\start.bat" app 16
exit /b %errorlevel%

:do_web_max
call "tools\start.bat" web 16
exit /b %errorlevel%

:do_stop
call "tools\stop.bat"
exit /b %errorlevel%

:do_install
call install.bat
exit /b %errorlevel%

:do_build
call :build %1
set RC=%errorlevel%
exit /b %RC%

:do_shortcuts
goto :shortcuts

:shortcuts
if not exist "dist\AI-Avatar-Studio.exe" call :build
if not exist "dist\AI-Avatar-Studio.exe" exit /b 1
set "TARGET=%~dp0dist\AI-Avatar-Studio.exe"
set "ARGS="
powershell -NoProfile -Command "$w = New-Object -ComObject WScript.Shell; $to = if ($env:SETUP_SHORTCUT_DIR) { $env:SETUP_SHORTCUT_DIR } else { $null }; foreach ($p in 'Programs','Desktop') { $f = if ($to) { $to } else { [Environment]::GetFolderPath($p) }; $l = $w.CreateShortcut((Join-Path $f 'AI Avatar Studio.lnk')); $l.TargetPath = $env:TARGET; $l.Arguments = $env:ARGS; $l.WorkingDirectory = (Get-Location).Path; $l.Save() }; 'Shortcuts added: Start menu and desktop'"
if not defined CI pause
exit /b 0

rem ---- build the program ----
:build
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
exit /b %errorlevel%
