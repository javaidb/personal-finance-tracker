@echo off
REM Fast dev launcher: no pip install, live reload enabled.
REM Template / CSS / JS edits refresh the browser on their own - no restart needed.
REM Python edits restart the server automatically and the page reloads after it comes back.

echo.
echo ====================================================
echo    Personal Finance Tracker - Dev Server
echo ====================================================
echo.

if exist .venv\Scripts\activate (
  call .venv\Scripts\activate
) else (
  echo Virtual environment not found. Run run_webapp.bat once to create it.
  exit /b 1
)

set FLASK_ENV=development
set PORT=8000

echo Live reload is ON. Edit templates and the browser refreshes itself.
echo Web app: http://127.0.0.1:%PORT%/
echo.

python src/run.py

call .venv\Scripts\deactivate
