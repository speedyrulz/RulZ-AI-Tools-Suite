@echo off
rem Installs RulZ Image Tournament for the current user (no admin rights needed).
rem Builds the app, copies it to %LOCALAPPDATA%\Programs\RulZ Image Tournament, and adds
rem Start Menu, Desktop and "Send to" shortcuts. Run it again to update after changing the code.
setlocal
set "APP=RulZ Image Tournament"
set "SRC=%~dp0"

rem The RULZ_* locations can be preset to install somewhere else (used for testing).
if not defined RULZ_INSTALL_DIR set "RULZ_INSTALL_DIR=%LOCALAPPDATA%\Programs\%APP%"
rem RULZ_START_MENU, RULZ_DESKTOP and RULZ_SENDTO are read by tools\shortcuts.ps1.

echo Building %APP%...
powershell -NoProfile -ExecutionPolicy Bypass -File "%SRC%build.ps1"
rem Not "if errorlevel 1": PowerShell ends with a negative number when the script file is missing.
if not "%errorlevel%"=="0" goto :failed

echo Installing to "%RULZ_INSTALL_DIR%"
if not exist "%RULZ_INSTALL_DIR%" mkdir "%RULZ_INSTALL_DIR%"
copy /y "%SRC%bin\%APP%.exe" "%RULZ_INSTALL_DIR%\" >nul
if errorlevel 1 (
    echo Couldn't copy the app. If %APP% is open, close it and run install.bat again.
    goto :failed
)
copy /y "%SRC%README.md" "%RULZ_INSTALL_DIR%\" >nul

powershell -NoProfile -ExecutionPolicy Bypass -File "%SRC%tools\shortcuts.ps1" -Do Add <nul
if not "%errorlevel%"=="0" goto :failed

echo.
echo Installed. Start it from the Start Menu or the Desktop shortcut.
echo You can also right-click images or a folder and choose Send to ^> %APP%.
echo To remove it, run uninstall.bat.
echo.
pause
exit /b 0

:failed
echo.
echo Install failed.
pause
exit /b 1
