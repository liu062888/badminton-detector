# 資料、模型與片源

## 單打訓練與評估

1. Wang et al., *ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for Badminton Tactical Analysis*, KDD 2023. [論文](https://arxiv.org/abs/2306.04948) · [ShuttleSet 資料夾](https://github.com/wywyWang/CoachAI-Projects/tree/45517f7d4cb936b03f3eabf939cc7959d39226fe/ShuttleSet) · [使用的 CoachAI 快照](https://codeload.github.com/wywyWang/CoachAI-Projects/zip/45517f7d4cb936b03f3eabf939cc7959d39226fe)。保留資料庫原有的 MIT 聲明於 data/ShuttleSet-LICENSE。索引與原始逐拍資料的派生檔為 match.csv、sequence.csv、windows.csv。說明文件的 36,492 拍與本次實際讀到的 36,484 列有差異，報告採實際檔案列數。
2. [raneeng / Adapted-HitNet](https://github.com/raneeng/Adapted-HitNet/blob/936c2f84c5f285803ae494084d06110ebad54623/README.md) 的 [data_pad15.zip](https://github.com/raneeng/Adapted-HitNet/releases/download/data-2026-11-19/data_pad15.zip) 提供已提取的球員關節與球跡。SHA-256 為 `4dcc81ebda5960333660eb36fb09d27ed9e0e87a60b0ca9027056facd1c997c9`。只使用能與上述 ShuttleSet 場次及回合對齊、具有有效軌跡的部分，並不採用該儲存庫的分類權重或報告分數。依該版本的命名規則，player_top 是畫面近端，player_bottom 是遠端。使用原始官方標註計算每拍相對首拍的幀差。data/windows.npz 儲存轉為半精度的局部時間窗。

## 本機雙打推論

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [yolo11s-pose.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt)。取得 17 個人體關節。SHA-256 為 `1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba`。[原專案授權說明](https://www.ultralytics.com/license)。
- Chen & Wang, *TrackNetV3: Enhancing ShuttleCock Tracking with Augmentations and Trajectory Rectification*, ACM MMAsia 2023. [原專案](https://github.com/qaz812345/TrackNetV3) · [ONNX 模型說明](https://huggingface.co/jinergenkai/badminton-analysis-web) · [本次權重](https://huggingface.co/jinergenkai/badminton-analysis-web/resolve/a291e883f3d384f1f6ed4a63c683d9ea25a519b4/tracknet3_fp32.onnx)。SHA-256 為 `c0a4248e4626cb14c90375d8304d710caff0ef039590db9e3f515908fb19c513`。每組使用中位背景、8 幀 RGB 與 5 個零填充通道。使用熱圖峰值及短缺口補點，沒有另跑 InpaintNet。
- pose.pt、ball.pt、fusion.pt、contact.pt 與 next.json 均由本作的訓練程式產生。單打模型的輸入來自公開提取特徵，雙打的 YOLO11s-Pose 與 TrackNetV3 由本機執行。

## 影片、標註與限制

- 展示使用所附「螢幕錄影 2026-12-17 晚上8.59.28.mov」的比賽視窗。畫面顯示 BWF TV 的 Gideon / Sukamuljo 對 Endo / Watanabe 轉播。電影、選手影像與轉播圖卡的權利歸原權利人。作品限本地課堂分析用途，對外分享前應確認片源及各項模型、資料的使用條件。
- 「ScreenRecording_12-17-2026 18-56-32_1.mp4」只作介面參考，沒有擷取其數據，也沒有使用該片作為本案的分析結果。
- data/review.csv 和 visible_points.csv 由 AI 對所附轉播逐格判讀。建立參考時已看過追蹤輸出，未執行盲測或獨立雙人標註。拍時、球種、腳點及站位都有判讀誤差，尤其不能把腳點的投影距離當成精確三維接觸位置。
- 檔案對應依據為 Team 13 的 proposal.pptx 與所附課程回饋截圖。實驗分數皆由本地執行所得，提案中的預期結果未納入計分。
