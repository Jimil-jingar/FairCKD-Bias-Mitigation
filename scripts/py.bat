@echo off
REM Picks the project Python: .venv (made by setup_new_laptop.bat) if present, else the system python.
if exist "%~dp0..\.venv\Scripts\python.exe" ( "%~dp0..\.venv\Scripts\python.exe" %* ) else ( python %* )
