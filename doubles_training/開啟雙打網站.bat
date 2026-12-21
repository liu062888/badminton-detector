@echo off
chcp 65001 >nul
REM 打開雙打網站（影片從 YouTube 播放，需要網路）
set PY=python
where python >nul 2>nul || set PY=py
%PY% "%~dp0..\singles_fullmatch\serve.py" "%~dp0.." doubles_training/web/index.html
pause
