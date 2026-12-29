@echo off
REM One-command runner for Windows.  Usage:  run.bat            (quick run)
REM                                          run.bat --mode full
REM                                          run.bat --mode smoke
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating virtual environment .venv ...
  py -3 -m venv .venv || python -m venv .venv || goto :error
  .venv\Scripts\python -m pip install --upgrade pip
  echo Installing PyTorch with CUDA 12.6 ...
  .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 || goto :error
  .venv\Scripts\python -m pip install -r requirements.txt || goto :error
  .venv\Scripts\python -m pip install -r requirements-ai.txt || goto :error
)
.venv\Scripts\python run_all.py %*
goto :eof
:error
echo Something failed. Scroll up for the first red error message.
exit /b 1
