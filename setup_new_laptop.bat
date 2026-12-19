@echo off
REM ============================================================================
REM  FairCKD - one-time setup on a NEW laptop (double-click this file).
REM  1 finds Python 3.13   2 makes a private environment (.venv) in this folder
REM  3 installs the EXACT tested library versions (offline from ..\wheelhouse if present)
REM  4 checks every saved model and retrains any that do not load
REM  5 creates the database   6 installs VS Code extensions   7 runs the key tests
REM ============================================================================
setlocal
cd /d "%~dp0"
title FairCKD setup
echo.
echo ===== FairCKD setup on this laptop =====
echo.
echo [1/7] Looking for Python 3.13...
set "PYEXE="
py -3.13 -c "import sys" >nul 2>&1 && set "PYEXE=py -3.13"
if not defined PYEXE python -c "import sys; sys.exit(0 if sys.version_info[:2]==(3,13) else 1)" >nul 2>&1 && set "PYEXE=python"
if not defined PYEXE (
  echo   Python 3.13 was not found.
  echo   Install it from the pendrive: Installers\python-3.13*.exe
  echo   IMPORTANT: tick "Add python.exe to PATH" on the first screen. Then run this file again.
  goto fail
)
echo   found: %PYEXE%

echo [2/7] Creating the project environment (.venv)...
if not exist ".venv\Scripts\python.exe" %PYEXE% -m venv .venv
if not exist ".venv\Scripts\python.exe" goto fail
set "VPY=%~dp0.venv\Scripts\python.exe"

echo [3/7] Installing libraries (exact versions, can take 5-10 minutes)...
set "WH=%~dp0..\wheelhouse"
if exist "%WH%\" (
  echo   offline install from %WH%
  "%VPY%" -m pip install --no-index --find-links "%WH%" -r requirements-lock.txt
) else (
  echo   online install - internet needed
  "%VPY%" -m pip install -r requirements-lock.txt
)
if errorlevel 1 goto fail
"%VPY%" -m ipykernel install --user --name fairckd --display-name "FairCKD (.venv)" >nul

echo [4/7] Checking the saved models (retrains any that do not load)...
"%VPY%" scripts\check_models.py
if errorlevel 1 goto fail

echo [5/7] Creating the prediction database...
"%VPY%" -c "import sys; sys.path.insert(0,'.'); from api.db import make_engine; print('  database:', make_engine().url)"
if errorlevel 1 goto fail

echo [6/7] VS Code extensions...
set "CODE=%LOCALAPPDATA%\Programs\Microsoft VS Code\bin\code.cmd"
if not exist "%CODE%" set "CODE=%ProgramFiles%\Microsoft VS Code\bin\code.cmd"
if exist "%CODE%" (
  for %%e in (ms-python.python ms-python.vscode-pylance ms-toolsai.jupyter eamodio.gitlens qwtel.sqlite-viewer) do (
    if exist "%~dp0..\vscode-extensions\%%e.vsix" (
      call "%CODE%" --install-extension "%~dp0..\vscode-extensions\%%e.vsix" --force >nul 2>&1
    ) else (
      call "%CODE%" --install-extension %%e --force >nul 2>&1
    )
    echo   %%e
  )
) else (
  echo   VS Code not found - install it from the pendrive Installers folder, then run this file again.
)

echo [7/7] Running the key tests (about 2 minutes)...
"%VPY%" -m pytest tests\test_saved_artifacts.py tests\test_api.py tests\test_nhanes2021.py -q -p no:cacheprovider
if errorlevel 1 goto fail

echo.
echo ============================================================
echo   SETUP COMPLETE.  Next: double-click start.bat
echo   VS Code: File - Open Folder - this FairCKD folder
echo ============================================================
pause
exit /b 0

:fail
echo.
echo ************************************************************
echo   SETUP STOPPED - read the message above.
echo   Guide: docs\PENDRIVE_SETUP.md (section "Agar error aaye")
echo ************************************************************
pause
exit /b 1
