# 單打整場分析（singles_fullmatch）

> Team 13 的第二套實作：不追蹤羽球、只用姿勢就能找出整場比賽的每一次擊球，並把單打整場、跨比賽測試和雙打逐拍整合成一個回放網站。
> 這個資料夾是新增的，不會改到 repo 裡原本的任何檔案；雙打回放直接讀 repo 根目錄的 `assets/match.js` 與 `assets/court.mp4`。

## 成果

| 項目 | 結果 |
|---|---|
| 整場擊球偵測（第 9 場，529 拍） | F1 0.745、擊球者 96.7%、時間誤差 72 ms |
| 跨比賽（只用第 9 場訓練，測第 31 場） | F1 0.615（±0.24 秒）、擊球者 93.7% |
| 球種分類（姿勢＋位置融合） | 準確率 84.9%、Macro-F1 0.826 |
| 下一拍預測（前 3 拍＋站位） | Top-1 48.7%、Top-3 96.4% |

完整結果與兩套實作的對照見 `report/report_integrated.md`。

## 打開網站

| 網站 | 檔案 | 說明 |
|---|---|---|
| **Badminton Detector（主要網站）** | `web/detector.html` | 單打整場／雙打逐拍／實驗結果三個分頁 |
| 霓虹風格版（舊版） | `web/index.html` | 同樣的資料，另一種美術風格，中英切換 |

建議雙擊 `開啟網站.bat` 打開（需要 Python，會用 `serve.py` 開一個本機伺服器並打開瀏覽器）。

單打影片不放進 Git（太大、有版權），網站找影片的順序：

| 情況 | 網站怎麼做 |
|---|---|
| `singles_fullmatch/videos/9.mp4`、`31.mp4` 存在 | 播本機影片（可用 `download_videos.bat` 下載） |
| 沒有影片，用 `開啟網站.bat` 打開 | 自動改播 YouTube 上的同一場比賽，偵測標記照常疊在畫面上（需要網路） |
| 沒有影片，直接雙擊 html 打開 | YouTube 不允許從本機檔案嵌入，畫面會出現「選擇影片檔」和「到 YouTube 觀看」按鈕 |

沒有影片時，俯視圖和逐拍紀錄仍可使用。

## 資料夾

| 位置 | 內容 |
|---|---|
| `code/` | 01～09 的 Python 程式（依序執行） |
| `colab/` | `badminton_colab.ipynb`：擊球前後姿勢；`badminton_pose_full.ipynb`：整場姿勢 |
| `colab_results/results/` | Colab 跑出的姿勢資料（`pose_strokes/`、`pose_full/9.npz`、`31.npz`） |
| `outputs/` | 實驗結果 JSON、訓練好的模型（擊球偵測、球種、下一拍） |
| `web/` | 兩個網站與每場比賽的資料 `web/matches/` |
| `tools/corner_picker.html` | 新影片用：點球場四角、填球員名字 |
| `report/` | 整合報告與圖 |

## 重現

需要 Python 3、`numpy pandas scikit-learn opencv-python matplotlib`，第 4 步另需 `torch`。先把 ShuttleSet 放到 `singles_fullmatch/data/shuttleset`：

```bash
git clone https://github.com/wywyWang/CoachAI-Projects.git tmp_coachai
# 把 tmp_coachai/ShuttleSet/set 裡的 match.csv、homography.csv 和各場資料夾放到 data/shuttleset/
```

| 步驟 | 指令 | 產出 |
|---|---|---|
| 1 | `python code/01_build_strokes.py` | `outputs/strokes.csv` |
| 2 | `python code/02_traj_classifier.py` | 軌跡球種模型 |
| 3 | `python code/03_next_shot.py` | 下一拍模型 |
| 4 | `python code/04_pose_models.py` | 姿勢／軌跡／融合比較 |
| 5 | `python code/05_build_web_data.py 31` | 標註位置版網站資料 |
| 6 | `python code/06_demo_pipeline.py 9` | 第 9 場整場偵測＋網站資料 |
| 7 | `python code/07_figures.py` | 報告圖 |
| 8 | `python code/08_train_hit_detector.py` | `outputs/hit_detector.pkl` |
| 9 | `python code/09_analyze_match.py --match 31` | 第 31 場跨比賽驗證＋網站資料 |

`outputs/` 已附上訓練好的模型與結果，只想看網站可以跳過重現。

## 加一場新的轉播比賽

| 步驟 | 做法 |
|---|---|
| 1 | Colab 跑 `colab/badminton_pose_full.ipynb`，得到 `<名字>.npz`，放進 `colab_results/results/pose_full/` |
| 2 | 打開 `tools/corner_picker.html`，點球場四角、填球員，下載 `corners.json` |
| 3 | `python code/09_analyze_match.py --pose ../colab_results/results/pose_full/<名字>.npz --corners ../tools/corners.json --video ../videos/<名字>.mp4 --key <名字>` |
| 4 | 重新整理網站，比賽選單就會多出這場 |

限制：單打、固定的轉播主鏡頭。
