"""共用設定：路徑、球種併類、座標轉換。"""
import json, glob, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "shuttleset")
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

# 18 類 -> 6 類（發球另外處理：每個 rally 第一拍一定是發球，用規則判斷即可）
CLASS_MAP = {
    "放小球": "net", "擋小球": "net", "勾球": "net",
    "殺球": "smash", "點扣": "smash",
    "挑球": "lift", "防守回挑": "lift",
    "長球": "clear",
    "切球": "drop", "過度切球": "drop",
    "平球": "drive", "小平球": "drive", "後場抽平球": "drive", "防守回抽": "drive",
    "推球": "drive", "撲球": "drive",
    "發短球": "serve", "發長球": "serve",
}
CLASSES = ["net", "smash", "lift", "clear", "drop", "drive"]
CLASS_ZH = {"net": "網前小球", "smash": "殺球", "lift": "挑球", "clear": "長球",
            "drop": "切球", "drive": "平抽/推撲", "serve": "發球"}
CLASS_EN = {"net": "Net shot", "smash": "Smash", "lift": "Lift", "clear": "Clear",
            "drop": "Drop", "drive": "Drive / push", "serve": "Serve"}

def web_meta():
    """網站共用：雙語球種名稱＋實驗結果摘要（outputs/*.json）。"""
    import json as _j
    classes = {c: {"zh": CLASS_ZH[c], "en": CLASS_EN[c]} for c in CLASSES + ["serve"]}
    res = {}
    for k, f in [("traj", "exp_traj_only.json"), ("next", "exp_next_shot.json"), ("pose", "exp_pose_compare.json")]:
        p = os.path.join(OUT, f)
        if os.path.exists(p): res[k] = _j.load(open(p))
    ev = {}
    for p in glob.glob(os.path.join(OUT, "pipeline_eval_*.json")):
        d = _j.load(open(p))
        if d.get("cross_match") is False: continue        # 偵測器訓練過的比賽，不算跨比賽結果
        ev[os.path.basename(p)[14:-5]] = d
    res["pipeline"] = ev
    return classes, res

# 測試比賽（依比賽切分，避免同一場的球員/轉播角度同時出現在 train 和 test）
TEST_MATCHES = [9, 31, 40, 18, 22, 34, 42, 43, 21]   # 約 20% 的比賽
DEMO_MATCH = 9
# 我們下載的 YouTube 版本和 ShuttleSet 標註的影片開頭不一樣長：影片幀 = 標註幀 + offset
# （用整場姿勢偵測和標註球員位置對齊找出來：match 9 兩局都是 +12000 幀 = 8 分鐘）
FRAME_OFFSET = {9: 12000}

# ShuttleSet homography 把畫面像素轉到「球場平面」單位：雙打外框 x:25~325, y:150~810
COURT_W_M, COURT_L_M = 6.1, 13.4
def world_to_m(wx, wy):
    return (np.asarray(wx) - 25) * COURT_W_M / 300.0, (np.asarray(wy) - 150) * COURT_L_M / 660.0

def load_matches():
    m = pd.read_csv(os.path.join(DATA, "match.csv"))
    h = pd.read_csv(os.path.join(DATA, "homography.csv"))
    H = {r.id: np.array(json.loads(r.homography_matrix)) for r in h.itertuples()}
    return m, H

def px_to_m(H, x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    p = np.stack([x, y, np.ones_like(x)], 0)
    w = H @ p.reshape(3, -1)
    wx, wy = w[0] / w[2], w[1] / w[2]
    mx, my = world_to_m(wx, wy)
    return mx.reshape(x.shape), my.reshape(x.shape)


def short_name(n):
    w = n.split(); up = [x for x in w if x.isupper() and len(x) > 1]
    return up[0] if up else w[-1]

def px_from_m_matrix(H):
    """公尺座標 → 1280×720 畫面像素的 3×3 矩陣（H 是像素 → ShuttleSet 球場單位）。網站用它把偵測結果畫回影片上。"""
    T = np.array([[300.0 / COURT_W_M, 0, 25], [0, 660.0 / COURT_L_M, 150], [0, 0, 1]])
    M = np.linalg.inv(np.asarray(H, float)) @ T
    return (M / M[2, 2]).round(8).tolist()

def write_match_js(out, key, label_zh, label_en, H=None):
    """把一場比賽的網站資料存成 web/matches/<key>.js，並更新 web/matches/index.js 的比賽清單。"""
    wd = os.path.join(ROOT, "web", "matches"); os.makedirs(wd, exist_ok=True)
    if H is None and str(key).isdigit():
        H = load_matches()[1].get(int(key))
    if H is not None:
        out["match"]["px_from_m"] = px_from_m_matrix(H); out["match"]["px_size"] = [1280, 720]
    with open(os.path.join(wd, f"{key}.js"), "w", encoding="utf-8") as f:
        f.write("window.MATCH_DATA = " + json.dumps(out, ensure_ascii=False) + ";\n")
    lp = os.path.join(wd, "list.json")
    lst = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else []
    lst = [m for m in lst if m["key"] != str(key)] + [{"key": str(key), "zh": label_zh, "en": label_en}]
    order = {"9": 0}
    lst.sort(key=lambda m: (order.get(m["key"], 1), m["key"]))
    json.dump(lst, open(lp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(wd, "index.js"), "w", encoding="utf-8") as f:
        f.write("window.MATCH_LIST = " + json.dumps(lst, ensure_ascii=False) + ";\n")
