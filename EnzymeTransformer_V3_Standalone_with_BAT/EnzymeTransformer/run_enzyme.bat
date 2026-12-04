@echo off
setlocal
cd /d "%~dp0"
title EnzymeTransformer V3 Launcher

set "PY=%~dp0.venv\Scripts\python.exe"
set "APP=%~dp0web_v3.py"
set "REQ=%~dp0requirements-esm.txt"
set "URL=http://127.0.0.1:8503/"

echo ================================================
echo EnzymeTransformer V3 - Launcher
echo ================================================
echo Project folder: %~dp0
echo.

if not exist "%PY%" (
  echo ERROR: Project virtual environment not found:
  echo %PY%
  echo.
  pause
  exit /b 1
)

if not exist "%APP%" (
  echo ERROR: web_v3.py not found:
  echo %APP%
  echo.
  pause
  exit /b 1
)

echo Checking PyTorch...
"%PY%" -c "import torch; print('PyTorch', torch.__version__)"
if errorlevel 1 (
  echo ERROR: PyTorch cannot be imported in .venv.
  echo.
  pause
  exit /b 1
)

echo.
echo Checking Hugging Face Transformers...
"%PY%" -c "import transformers; print('Transformers', transformers.__version__)"
if errorlevel 1 (
  if exist "%REQ%" (
    echo Installing optional ESM-2 dependencies. This may take a while...
    "%PY%" -m pip install -r "%REQ%"
    if errorlevel 1 (
      echo ERROR: Optional dependency installation failed.
      echo.
      pause
      exit /b 1
    )
  ) else (
    echo WARNING: requirements-esm.txt not found. ESM-2 functions may be unavailable.
  )
)

echo.
echo Starting the V3 web server in a separate visible window...
echo If startup fails, read the error in the server window.
start "EnzymeTransformer V3 Server" cmd.exe /k ""%PY%" -u "%APP%""

echo Waiting 8 seconds for the server to initialize...
timeout /t 8 /nobreak
echo.
echo Opening %URL%
start "" "%URL%"
echo.
echo Launcher finished. Keep the server window open while using the website.
echo Close the server with Ctrl+C in the server window.
timeout /t 3 /nobreak
exit /b 0
