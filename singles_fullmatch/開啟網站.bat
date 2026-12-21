@echo off
chcp 65001 >nul
REM 用本機伺服器打開網站：沒有比賽影片時會自動改播 YouTube（需要網路）
set PY=python
where python >nul 2>nul || set PY=py
%PY% "%~dp0serve.py" "%~dp0.." singles_fullmatch/web/detector.html
pause
