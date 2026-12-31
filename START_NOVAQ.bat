@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo NOVAQ virtual environment was not found.
  echo Open PowerShell in this folder and run:
  echo   py -3.11 -m venv .venv
  echo   .\.venv\Scripts\Activate.ps1
  echo   python -m pip install -r requirements.txt
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
where ollama >nul 2>nul
if errorlevel 1 echo WARNING: Ollama was not found on PATH. Install Ollama and reopen this window.
ollama list
streamlit run app.py
pause
