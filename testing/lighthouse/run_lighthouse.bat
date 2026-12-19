@echo off
REM Lighthouse audit of the FairCKD PWA (needs Node.js: https://nodejs.org). Start the API first (start.bat).
REM Report: testing\lighthouse\fairckd_lighthouse.html
cd /d "%~dp0\..\.."
call npx --yes lighthouse http://localhost:8000/app/ --preset=desktop --output=html --output=json ^
  --output-path=testing/lighthouse/fairckd_lighthouse --chrome-flags="--headless=new" ^
  --only-categories=performance,accessibility,best-practices,seo
echo Report written to testing\lighthouse\fairckd_lighthouse.report.html
pause
