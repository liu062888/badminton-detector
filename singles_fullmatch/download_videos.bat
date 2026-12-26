@echo off
REM 需要先安裝 yt-dlp：在命令提示字元輸入  pip install -U yt-dlp
REM 照順序下載，前 4 支最重要（9、31 是 demo／測試比賽）
if not exist "%~dp0videos" mkdir "%~dp0videos"
cd /d "%~dp0videos"
for %%P in (9:8E98Gpk-fOM 31:gJ_KHu0EC6I 3:eugfCRwSBJo 13:boQC4J4E1ZQ 26:RRI_k2KZgOM 2:-aOI9_JxoWc 4:y6QbtrTV-K0 16:5kS_a7vS5xI 20:4e3JJ4rvT3Q 8:32j2Tg64Zbg) do (
  for /f "tokens=1,2 delims=:" %%a in ("%%P") do (
    if not exist "%%a.mp4" yt-dlp -f "bv*[height<=720][ext=mp4]/b[height<=720][ext=mp4]" -o "%%a.mp4" "https://www.youtube.com/watch?v=%%b"
  )
)
echo 完成
pause
