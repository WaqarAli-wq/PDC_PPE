@echo off
cd /d "%~dp0"
set "PY=%USERPROFILE%\.venvs\fyp\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" app.py
if errorlevel 1 (
  echo.
  echo The app could not start. On a new PC, install Python 3.12 and run:  pip install -r requirements.txt
  pause
)
