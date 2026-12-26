# 單打整場分析（singles_fullmatch）

> Team 13 的第二套實作：不追蹤羽球、只用姿勢就能找出整場比賽的每一次擊球，並把單打整場、跨比賽測試和雙打逐拍整合成一個回放網站。
> 這個資料夾是新增的，不會改到 repo 裡原本的任何檔案；雙打回放直接讀 repo 根目錄的 `assets/match.js` 與 `assets/court.mp4`。

## 成果（期末報告的最終數字）

8 場整場比賽，每次留一場當測試、另外 7 場訓練，輪流 8 次；數字為 8 折的平均，括號為 95% 信賴區間（以比賽為單位重抽）。

| 項目 | 結果 |
|---|---|
| 找擊球 F1 | 0.710（0.655–0.763），Precision 0.681、Recall 0.762 |
| 擊球者正確率 | 96.5% |
| 球種準確率：賽後（可用下一拍資訊） | 70.6%（68.1–73.2%），Macro-F1 0.662 |
| 球種準確率：即時（只用當下資訊） | 56.5%，Macro-F1 0.510 |
| 多數類基準線 | 34.2% |

產生這些數字的程式和每一折的結果在 `experiments/`，彙整結果在 `experiments/final_summary.json`。

## 打開網站

| 網站 | 檔案 | 說明 |
|---|---|---|
| 回放網站（霓虹風格） | `web/index.html` | 回放／實驗結果／雙打逐拍三個分頁，中英切換 |
| 組員風格版 | `web/detector.html` | 同樣內容，Badminton Detector 的美術風格 |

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
| `colab_results/results/` | Colab 跑出的姿勢資料（`pose_strokes/`；`pose_full/` 有 8 場整場姿勢：2、3、4、8、9、16、20、31） |
| `experiments/` | 期末報告的實驗程式與每一折的結果 JSON（見下方「重現期末報告的數字」） |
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

## 重現期末報告的數字（`experiments/`）

先完成上面「重現」的第 1 步（`outputs/strokes.csv`），並確認 `colab_results/results/pose_full/` 有 8 場的 npz（或用 `colab/badminton_pose_full.ipynb` 在 Colab 重新抽取：YOLO11m-pose、輸入 960、每 2 幀）。以下都在 `experiments/` 資料夾裡執行，只需要 CPU。

| 步驟 | 指令 | 產出 |
|---|---|---|
| 1 對齊影片與標註 | `python offset.py 2 3 4 8 16 20` | `offsets.json`（影片幀與標註幀的位移） |
| 2 快取每場的特徵 | `python s1cache.py 2 3 4 8 9 16 20 31` 與 `python kpcache.py 2 3 4 8 9 16 20 31` | `c_<場>.pkl`、`kp_<場>.pkl` |
| 3 找擊球（巢狀選參數） | `TE="2 3 4 8 9 16 20 31" python s1fix.py` | `f1fix_<場>.json` |
| 4 找擊球學習曲線 | `TE="2 3 4 8 9 16 20 31" python s1lc.py` | `lc_<場>.json` |
| 5 球種：內層選特徵 | 每個測試場 `TE=<場> VA="0 1 2" python s3final.py inner` | `in_<場>_g<組>.json` |
| 6 球種：外層測試 | 每個測試場 `TE=<場> python s3final.py outer` | `s3f_<場>.json` |
| 7 神經網路對照、球種學習曲線 | `TE=<場> python s3extra.py inner`、`outer`、`lc` | `inm_*`、`s3m_*`、`s3lc_*.json` |
| 8 特徵交叉測試 | `TE="2 3 4 8 9 16 20 31" python s3c.py` | `s3c_<場>.json` |
| 9 標註位置 vs 追蹤位置 | `TE=... python s3.py`、`python s3b.py`、`python s3sum.py` | `s3_*`、`s3b_*`、`s3_summary.json` |
| 10 彙整 | `python summarize.py` | `final_summary.json`（報告表 1 的數字） |
| 11 網站資料（可選） | `python gen_site.py 2 3 4 8 9 16 20 31` | `web/matches/` |

所有選擇（門檻、回合間隔、最少擊球數、特徵組合、模型種類）都只在訓練比賽內挑，測試比賽只在最後用一次。雙打的特徵交叉測試在 `doubles_training/feature_test.py`。
