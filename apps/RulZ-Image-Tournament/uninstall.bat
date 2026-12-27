@echo off
rem Removes what install.bat added. Your images and Losers folders are never touched.
setlocal
set "APP=RulZ Image Tournament"

rem The RULZ_* locations can be preset to match a custom install (used for testing).
if not defined RULZ_INSTALL_DIR set "RULZ_INSTALL_DIR=%LOCALAPPDATA%\Programs\%APP%"
rem RULZ_START_MENU, RULZ_DESKTOP and RULZ_SENDTO are read by tools\shortcuts.ps1.
if not defined RULZ_DATA_DIR set "RULZ_DATA_DIR=%APPDATA%\%APP%"

set "LEFT="
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\shortcuts.ps1" -Do Remove <nul
rem Not "if errorlevel 1": PowerShell ends with a negative number when the script file is missing.
if not "%errorlevel%"=="0" set "LEFT=1"

rem Delete only the files install.bat copied, then the folder if it's empty.
del "%RULZ_INSTALL_DIR%\%APP%.exe" 2>nul
del "%RULZ_INSTALL_DIR%\README.md" 2>nul
rmdir "%RULZ_INSTALL_DIR%" 2>nul
if exist "%RULZ_INSTALL_DIR%\%APP%.exe" (
    echo Couldn't remove the app. If %APP% is open, close it and run uninstall.bat again.
    pause
    exit /b 1
)
if defined LEFT (
    echo Removed %APP%, but not every shortcut. Delete the ones that are left yourself.
) else (
    echo Removed %APP% and its shortcuts.
)

if exist "%RULZ_DATA_DIR%" (
    echo.
    set "WIPE="
    set /p "WIPE=Also delete saved settings and tournament progress? [y/N] "
    call :maybe_wipe
)
echo.
pause
exit /b 0

:maybe_wipe
if /i "%WIPE%"=="y" (
    del "%RULZ_DATA_DIR%\settings.ini" "%RULZ_DATA_DIR%\settings.ini.tmp" "%RULZ_DATA_DIR%\tournament.txt" "%RULZ_DATA_DIR%\tournament.txt.tmp" 2>nul
    del "%RULZ_DATA_DIR%\picks.txt" "%RULZ_DATA_DIR%\picks.txt.tmp" "%RULZ_DATA_DIR%\launches.txt" "%RULZ_DATA_DIR%\startup.profile" "%RULZ_DATA_DIR%\tournament.txt.unreadable-*" 2>nul
    del "%RULZ_DATA_DIR%\results-*.txt" "%RULZ_DATA_DIR%\results-*.txt.tmp" 2>nul
    rmdir "%RULZ_DATA_DIR%" 2>nul
    echo Settings deleted.
)
exit /b 0
