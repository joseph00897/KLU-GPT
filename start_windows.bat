@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Create the Python 3.12 virtual environment first. See README.md.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app.py
pause
