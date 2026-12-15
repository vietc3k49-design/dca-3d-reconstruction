@echo off
setlocal
title DCA Studio
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHON=%LocalAppData%\Programs\Python\Python311\python.exe"
if not exist "%PYTHON%" set "PYTHON=python"
if exist "..\.venv\Scripts\python.exe" set "PYTHON=..\.venv\Scripts\python.exe"
"%PYTHON%" -X utf8 -B server.py
if errorlevel 1 pause
