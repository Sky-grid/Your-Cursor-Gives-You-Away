@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -u desktop_menu.py
) else (
    py -3.13 -u desktop_menu.py
)
if errorlevel 1 echo Please see README_KO.md for setup and troubleshooting.
pause
endlocal
