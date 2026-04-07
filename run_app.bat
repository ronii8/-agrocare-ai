@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  py -3 -m venv .venv 2>nul || python -m venv .venv
)

echo Installing dependencies...
".\.venv\Scripts\python.exe" -m pip install -r requirements.txt

echo Launching Streamlit...
".\.venv\Scripts\python.exe" -m streamlit run app.py
