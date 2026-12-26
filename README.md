# Badminton Detector

**Team 13 · Machine Learning**　羽球雙打逐拍分析

在雙打影片中找到每次擊球的時間、球員和球種，再用場地俯視圖回看兩隊的站位。這份專案比較了三個在單打資料上訓練的球種分類器，也用一場雙打的四段影片檢查追蹤和分類各自可能出錯的地方。

[英文展示](demo/Demo_EN.mp4) · [中文展示](demo/Demo_ZH.mp4) · [英文簡報](presentation/Badminton_Detector_EN.pptx) · [實驗報告](docs/Report_ZH.pdf) · [操作與重現指南](docs/Guide_ZH.md)

![原片 30.67 秒，近場 A2 跳殺，遠場兩名防守者左右站位。](assets/preview.jpg)

## 第一次使用

1. 把整個儲存庫下載並解壓縮，或用下方指令複製到本機。
2. 用瀏覽器開啟根目錄的 `index.html`，保留旁邊的 `assets` 目錄。內建回放可離線使用。
3. 選「回合 03」第 2 拍看 A2 跳殺，再回到第 1 拍切換「逐格複核」與「自動偵測」，比較擊球者判斷。

```bash
git clone https://github.com/liu062888/badminton-detector.git
cd badminton-detector
```

分析自己的影片需要 Python 3.12 與 FFmpeg。Mac 可在安裝這兩項工具後雙擊 `啟動分析.command`，其他平台請參考[本機分析說明](docs/Guide_ZH.md)。分析在本機執行，個人影片的分析結果留在 `sessions/`，不納入 Git。

## 五分鐘雙人報告

| 講者 | 投影片 | 預計時間 | 主題 |
|---|---|---|---|
| A | 1–8 | 0:00–2:23 | 展示、追蹤方法、資料切分、Transformer 與驗證集 |
| B | 9–15 | 2:23–4:45 | 消融實驗、下一拍預測、雙打誤差與限制 |

第 2 頁內嵌 11.8 秒的無聲影片，放映時點一下播放，邊播邊講。最後預留 15 秒。

| 用途 | 檔案 |
|---|---|
| 上台放映 | [PowerPoint 與中文備忘稿](presentation/Badminton_Detector_EN.pptx) · [靜態 PDF](presentation/Badminton_Detector_EN.pdf) · [第 2 頁備用影片](presentation/Slide02_Replay.mp4) |
| 排練列印 | [中文逐字稿](presentation/Script_ZH.pdf) · [英文逐字稿](presentation/Script_EN.pdf) |
| 線上共同修改 | [中文講稿](presentation/Script_ZH.md) · [英文講稿](presentation/Script_EN.md) · [報告原始碼](src/report.py) |

## 實驗結果

球種分類使用 37 場單打的 27,426 拍。訓練、驗證、測試各有 25、5、7 場，沒有重複場次。下表在已知擊球時間和場側的 6,002 拍上評估，同樣的六類球種各自計算 F1 再平均。

| 模型輸入 | 單打準確率 | Macro-F1 |
|---|---:|---:|
| 球員姿勢 | 64.88% | 0.662 |
| 羽球軌跡 | 79.87% | 0.767 |
| 姿勢與軌跡 | **85.59%** | **0.843** |

雙打四段影片中，14 個參考擊球有 11 拍符合時間要求、10 拍也找對擊球者、6 拍連球種都正確。給定時間和人選後，分類器有 8 拍判對。這些參考由 AI 協助判讀，未經獨立複核，無法推估其他雙打比賽的準確率。

[實驗指標](results/metrics.json) · [逐場分數](results/by_match.csv) · [混淆矩陣](results/fusion_confusion.csv) · [雙打逐拍比較](results/doubles.csv) · [資料與模型來源](SOURCES.md)

## 協作與測試

請從最新的 `main` 開分支，完成後用 Pull Request 討論。講稿可以先改 Markdown。定稿後，再將改動同步到 PowerPoint 備忘稿與列印版。編輯同一份 PowerPoint 前先和組員協調，以免兩份檔案難以合併。

```bash
git switch main
git pull --ff-only
git switch -c update-script
```

在已安裝 [Python 套件](requirements.txt) 的環境中，從專案根目錄執行測試。

```bash
python -m unittest discover -s tests -v
```

本專案供課堂小組使用。原始桌面與手機錄影未納入儲存庫。展示短片與簡報包含比賽轉播片段，對外分享前請先確認[片源、資料和權重的使用條件](SOURCES.md)。

## 線上網站

https://badminton-match-video-analysis.web.app （單打 8 場、雙打 2 場回放，以及上傳自己的影片分析）。網站程式碼與部署方式在 [`website/`](website/README.md)。
