@echo off
REM FairCKD - start everything together (Windows): database + REST API + Streamlit app + PWA.
REM   Database : data\fairckd.db (SQLite, created automatically; open it in DBeaver - see docs\DBEAVER.md)
REM              For PostgreSQL instead:  set DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/fairckd
REM   API      : http://localhost:8000/docs
REM   PWA      : http://localhost:8000/app/
REM   App      : http://localhost:8501
REM   Website  : http://localhost:8000/website/  (offline copy of docs\index.html)
cd /d "%~dp0"
call scripts\py.bat -c "import fastapi, sqlalchemy, streamlit, xgboost" 2>nul || call scripts\py.bat -m pip install -q -r requirements-upgrade.txt
echo Initialising the prediction database...
call scripts\py.bat -c "import sys; sys.path.insert(0,'.'); from api.db import make_engine; e=make_engine(); print('  database:', e.url)"
start "FairCKD API" cmd /k scripts\py.bat -m uvicorn api.main:app --host 127.0.0.1 --port 8000
start "FairCKD App" cmd /k scripts\py.bat -m streamlit run app/Home.py --server.port 8501
echo Waiting for the API...
:wait
timeout /t 2 /nobreak >nul
call scripts\py.bat -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>nul || goto wait
start "" http://localhost:8000/app/
start "" http://localhost:8501
echo.
echo FairCKD is running:  API http://localhost:8000/docs   PWA http://localhost:8000/app/   App http://localhost:8501   Website http://localhost:8000/website/
echo Close the two FairCKD windows to stop.
pause
