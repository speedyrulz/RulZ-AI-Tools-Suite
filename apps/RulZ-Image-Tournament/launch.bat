@echo off
rem Starts RulZ Image Tournament from this folder, building it first if needed.
rem Images or folders dropped onto this file open in the app.
setlocal
set "EXE=%~dp0bin\RulZ Image Tournament.exe"

rem Explorer puts no quotes around a dropped path without spaces, so cmd cuts it at an "&": %* loses the rest of the
rem paths. The full list is still in the command line Explorer started (cmd /c ""...\launch.bat" paths"). A plain "exit"
rem then ends this cmd, also after a failed build, so what came after the "&" isn't run as a command.
set "NAME=%~nx0"
set "DROP="
setlocal EnableDelayedExpansion
set "LINE=!cmdcmdline!"
set "REST=!LINE:*%NAME%" =!"
if "!REST!"=="!LINE!" goto :typed
if not "!REST:~-1!"==^"^"^" goto :typed
endlocal
set "DROP=1"
goto :build

:typed
endlocal

:build
if exist "%EXE%" goto :start
echo Building RulZ Image Tournament...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build.ps1"
rem Not "if errorlevel 1": PowerShell ends with a negative number when the script file is missing.
if not "%errorlevel%"=="0" goto :build_failed

:start
if defined DROP goto :dropped
start "" "%EXE%" %*
exit /b

:dropped
setlocal EnableDelayedExpansion
set "LINE=!cmdcmdline!"
set "REST=!LINE:*%NAME%" =!"
set "REST=!REST:~0,-1!"
start "" "!EXE!" !REST!
exit

:build_failed
echo Build failed.
pause
if defined DROP exit 1
exit /b 1
