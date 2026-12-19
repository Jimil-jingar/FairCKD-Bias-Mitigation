@echo off
cd /d "%~dp0"
call scripts\py.bat -m pytest tests -q
pause
