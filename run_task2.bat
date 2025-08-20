@echo off
setlocal

where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
  echo Python is not installed or not on PATH.
  echo Install Python 3.11+ from https://www.python.org/downloads/ and check "Add python.exe to PATH".
  exit /b 1
)

if not exist .venv (
  echo Creating virtual environment...
  python -m venv .venv
)

call .venv\Scripts\activate
python -m pip install --upgrade pip --disable-pip-version-check
python -m pip install -r requirements.txt --disable-pip-version-check

python src\unemployment_analysis.py --data data\unemployment.csv --out outputs

echo.
echo Analysis complete. Open the outputs folder to see images and the markdown report.
endlocal 