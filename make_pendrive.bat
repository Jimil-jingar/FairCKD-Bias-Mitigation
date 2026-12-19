@echo off
REM ============================================================================
REM  FairCKD - copy everything for Jimil's laptop onto a pendrive.
REM  Usage: double-click, then type the pendrive drive letter (e.g. E).
REM  Copies: FairCKD project (with Git history, data, models, results, notebooks),
REM          the Q1 paper folder, and - if prepared - wheelhouse, installers, vscode-extensions.
REM  Never deletes anything on this laptop.
REM ============================================================================
setlocal
cd /d "%~dp0"
set /p DRIVE=Pendrive drive letter (e.g. E): 
set "DST=%DRIVE%:\FairCKD_for_Jimil"
if not exist "%DRIVE%:\" ( echo Drive %DRIVE%: not found. & pause & exit /b 1 )
echo Copying to %DST% ...
robocopy "%~dp0." "%DST%\FairCKD" /E /XD .venv __pycache__ .pytest_cache notebook_demo /XF fairckd.db /NFL /NDL /NJH /NP
robocopy "%~dp0..\..\..\..\Q1 Paper (upgrade-10)" "%DST%\Q1 Paper (upgrade-10)" /E /NFL /NDL /NJH /NP
for %%d in (wheelhouse Installers vscode-extensions) do (
  if exist "%~dp0..\pendrive_extras\%%d\" robocopy "%~dp0..\pendrive_extras\%%d" "%DST%\%%d" /E /NFL /NDL /NJH /NP
)
copy /y "%~dp0docs\PENDRIVE_SETUP.md" "%DST%\READ_ME_FIRST.md" >nul
echo.
echo Done: %DST%
dir "%DST%"
pause
