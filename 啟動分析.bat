@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "YOLO_CONFIG_DIR=%CD%\.cache"
set "MPLCONFIGDIR=%CD%\.cache\mpl"
set "PYTHONUTF8=1"
where ffmpeg >nul 2>nul || (
  echo 需要 FFmpeg。可用 winget install Gyan.FFmpeg 安裝。
  pause & exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || (echo 需要 Python 3.12。可用 winget install Python.Python.3.12 安裝。& pause & exit /b 1)
)
set "PY=.venv\Scripts\python.exe"
if not exist ".venv\.ready" (
  "%PY%" -m pip install -r requirements.txt || (pause & exit /b 1)
  type nul > ".venv\.ready"
)
"%PY%" src\server.py
pause
