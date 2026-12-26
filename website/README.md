# 網站（website）

線上網址：https://badminton-match-video-analysis.web.app

這個資料夾就是線上網站的程式碼。`web/` 是原始檔，`build_site.py` 把它和雙打頁（`../doubles_training/web/index.html`）組成可以部署的 `site/`（`site/` 不進 Git，每次重新產生）。

## 頁面

| 頁面 | 原始檔 | 內容 |
|---|---|---|
| 單打、實驗結果 | `web/detector.html` | 8 場單打整場回放；每一場都用另外 7 場訓練的模型分析 |
| 雙打 | `../doubles_training/web/index.html`（由 `build_site.py` 組進外框） | DShuttleNet 兩場雙打回放 |
| 上傳影片分析 | `web/upload.html` | 在瀏覽器裡分析使用者自己的單打影片，影片不會上傳 |
| 新手教學 | `web/guide.js` | 標題旁的「?」按鈕，三個頁面共用 |
| 比賽資料 | `web/matches/` | 單打 8 場的分析結果（`../singles_fullmatch/experiments/gen_site.py` 產生） |

## 在自己電腦打開

需要 Python 3。直接雙擊 html 檔（`file://`）時 YouTube 影片和上傳分析不能用，所以要開本機伺服器：

```bash
cd website
python build_site.py          # 產生 site/
cd site
python -m http.server 8000    # 用瀏覽器打開 http://localhost:8000
```

## 部署到 Firebase

需要 Node.js，以及 Firebase 專案 `badminton-match-video-analysis` 的權限：

```bash
cd website
python build_site.py
npx -y firebase-tools@latest login
npx -y firebase-tools@latest deploy --only hosting --project badminton-match-video-analysis
```

## 上傳影片分析怎麼運作

| 步驟 | 在哪裡跑 | 檔案 |
|---|---|---|
| 1. 每 2 幀抽一次球員姿勢 | 瀏覽器（onnxruntime-web，有 WebGPU 用顯示卡，否則用 CPU） | `web/upload/pose_w16.onnx`：YOLO11m-pose，輸入 544×960，權重存成 float16 |
| 2. 使用者確認球場四角 | 瀏覽器 | `web/upload.html` |
| 3. 找擊球、判斷球種、預測下一拍 | 瀏覽器裡的 Python（Pyodide） | `web/upload/analyze.py`，特徵程式直接沿用 `hitdet.py`、`feats.py`、`common.py` |
| 4. 模型 | — | `web/upload/web_models.json`：用全部 8 場訓練的樹模型（`../singles_fullmatch/experiments/export_models.py` 產生，預測和 sklearn 完全相同） |

重新產生模型檔：姿勢模型見 `tools/to_fp16w.py` 開頭的說明；`tools/ref_pose.py` 是同一套前後處理的 Python 版本，可以和 Ultralytics 的輸出比對。`web/upload/selftest.json` 是一段第 31 場的姿勢資料，用來檢查瀏覽器裡的分析結果和 Python 一致（應為 1 個回合、6 拍）。
