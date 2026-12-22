@echo off
rem Starts RulZ Image Tournament from this folder, building it first if needed.
rem Images or folders dropped onto this file open in the app.
setlocal
set "EXE=%~dp0bin\RulZ Image Tournament.exe"

if not exist "%EXE%" (
    echo Building RulZ Image Tournament...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build.ps1"
    if errorlevel 1 (
        echo Build failed.
        pause
        exit /b 1
    )
)

rem Explorer puts no quotes around a dropped path without spaces, so cmd cuts it at an "&": %* loses the rest of the
rem paths. The full list is still in the command line Explorer started (cmd /c ""...\launch.bat" paths"). "exit" then ends
rem this cmd, so what came after the "&" isn't run as a command.
set "NAME=%~nx0"
setlocal EnableDelayedExpansion
set "LINE=!cmdcmdline!"
set "REST=!LINE:*%NAME%" =!"
if "!REST!"=="!LINE!" goto :typed
if not "!REST:~-1!"==^"^"^" goto :typed
set "REST=!REST:~0,-1!"
start "" "!EXE!" !REST!
exit

:typed
endlocal
start "" "%EXE%" %*
