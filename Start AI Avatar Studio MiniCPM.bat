@echo off
rem The same app, with MiniCPM-o 4.5 hearing you, seeing you, replying and speaking (needs ml\minicpm).
rem Remove the AVATAR_MINICPM_VOICE line to speak with the usual voice instead.
set AVATAR_ENGINE=minicpm
set AVATAR_MINICPM_VOICE=minicpm
rem 4-bit takes about 12 GB of graphics memory instead of 21. Set 16 for the model as downloaded.
set AVATAR_MINICPM_BITS=4
rem The face model in 4-bit too: about 2 GB less. Remove the line for 16-bit.
set AVATAR_FACE_BITS=4
call "%~dp0Start AI Avatar Studio App.bat"
