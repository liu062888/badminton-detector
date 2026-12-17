#!/bin/zsh
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin:$PATH"
export YOLO_CONFIG_DIR="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/mpl"
if ! command -v ffmpeg >/dev/null; then
  echo '需要 FFmpeg。可用 brew install ffmpeg 安裝。'; exit 1
fi
if [[ ! -x .venv/bin/python ]]; then python3.12 -m venv .venv; fi
interp=.venv/bin/python
if [[ ! -f .venv/.ready || requirements.txt -nt .venv/.ready ]]; then
  "$interp" -m pip install -r requirements.txt
  touch .venv/.ready
fi
"$interp" src/server.py
