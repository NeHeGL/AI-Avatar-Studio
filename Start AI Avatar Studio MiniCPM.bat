@echo off
rem The same app, with MiniCPM-o 4.5 hearing you, seeing you, replying and speaking (needs ml\minicpm).
rem Remove the AVATAR_MINICPM_VOICE line to speak with the usual voice instead.
set AVATAR_ENGINE=minicpm
set AVATAR_MINICPM_VOICE=minicpm
call "%~dp0Start AI Avatar Studio App.bat"
