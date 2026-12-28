@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist "logs" mkdir "logs"

for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd"') do set TODAY=%%i
set "LOG=logs\daily_%TODAY%.log"

echo [start] %DATE% %TIME% >> "%LOG%"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"

"%PY%" "run.py" daily --trading-day-only >> "%LOG%" 2>&1
set "CODE=%ERRORLEVEL%"
echo [done] exit=%CODE% %DATE% %TIME% >> "%LOG%"
exit /b %CODE%