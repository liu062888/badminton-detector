"""網站「上傳影片分析」用：瀏覽器裡（Pyodide）跑的分析流程。
輸入：瀏覽器用 ONNX 姿勢模型（YOLO11m-pose，每 2 幀）得到的人框與關節、使用者確認的球場四角。
輸出：和網站單打頁相同格式的資料（MATCH_DATA）。

特徵與規則直接沿用實驗用的程式（hitdet.py、feats.py、posefeat 與 s3c.py 相同），
模型是 experiments_v2/export_models.py 用全部 8 場訓練、存成 JSON 的樹（和 sklearn 的預測完全一樣）。"""
import json
import numpy as np, pandas as pd
import hitdet
from common import CLASSES, COURT_L_M, COURT_W_M
from feats import traj_features

WORLD = np.float64([[25, 150], [325, 150], [25, 810], [325, 810]])   # 雙打外框：左上、右上、左下、右下（ShuttleSet 球場單位）

def homography(src, dst):
    """四點求 3×3 單應性矩陣（和 cv2.getPerspectiveTransform 相同）。"""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]; b += [u, v]
    h = np.linalg.solve(np.array(A, float), np.array(b, float)); return np.append(h, 1).reshape(3, 3)

# ---------- 樹模型（JSON）----------
class Trees:
    def __init__(self, m):
        self.base = np.array(m["baseline"], float); self.classes = m["classes"]
        self.trees = [[{k: np.array(t[k]) for k in t} for t in it] for it in m["trees"]]
    def proba(self, X):
        X = np.asarray(X, float); n = len(X); K = len(self.base)
        raw = np.tile(self.base, (n, 1)); rows = np.arange(n)
        for it in self.trees:
            for k, t in enumerate(it):
                nd = np.zeros(n, int); leaf = t["is_leaf"].astype(bool)
                for _ in range(64):
                    lf = leaf[nd]
                    if lf.all(): break
                    xv = X[rows, t["feature_idx"][nd]]
                    goL = np.where(np.isnan(xv), t["missing_go_to_left"][nd].astype(bool), xv <= t["num_threshold"][nd])
                    nd = np.where(lf, nd, np.where(goL, t["left"][nd], t["right"][nd]))
                raw[:, k] += t["value"][nd]
        if K == 1: p = 1 / (1 + np.exp(-raw[:, 0])); return np.c_[1 - p, p]
        e = np.exp(raw - raw.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

# ---------- 每位球員每個取樣點的關節（選人規則和 hitdet.player_tracks 相同，見 kpcache.py）----------
def keypoints_by_side(z, H):
    fr, box, kp = z["frame"], z["box"].copy(), z["kp"].copy(); W, Hh = z["wh"]; SX, SY = W / 1280.0, Hh / 720.0
    box[:, [0, 2]] /= SX; box[:, [1, 3]] /= SY; kp[..., 0] /= SX; kp[..., 1] /= SY; NF = int(z["n_frames"])
    fmx, fmy = hitdet.px_to_m_H(H, (box[:, 0] + box[:, 2]) / 2, box[:, 3]); area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    side = np.where(fmy < COURT_L_M / 2, 0, 1); inside = (fmx > -0.8) & (fmx < 6.9) & (fmy > -1.2) & (fmy < 14.6)
    pick = {0: np.full(NF, -1), 1: np.full(NF, -1)}
    dfp = pd.DataFrame({"f": fr, "s": side, "a": area, "mx": fmx, "my": fmy, "i": np.arange(len(fr))})[inside]
    for s in (0, 1):
        last = None
        for f, g in dfp[dfp.s == s].groupby("f"):
            if last is None or len(g) == 1: r = g.loc[g.a.idxmax()]
            else: r = g.loc[(np.hypot(g.mx - last[0], g.my - last[1]) - 1e-4 * g.a).idxmin()]
            last = (r.mx, r.my); pick[s][int(f)] = int(r.i)
    FS = np.arange(0, NF, 2); out = {}
    for s in (0, 1):
        ii = pick[s][FS]; ok = ii >= 0; K = np.full((len(FS), 17, 3), np.nan, np.float32); B = np.full((len(FS), 4), np.nan, np.float32)
        K[ok] = kp[ii[ok]]; B[ok] = box[ii[ok]]; out[s] = (K, B)
    return out

# ---------- 姿勢形狀特徵（和 s3c.py 的 posefeat 相同）----------
def ang(a, b, c):
    v1, v2 = a - b, c - b; return np.degrees(np.arccos(np.clip((v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6), -1, 1)))
def posefeat(KP, s, k):
    K, Bx = KP[s]; N = len(K); ks = np.clip(np.arange(k - 2, k + 3), 0, N - 1); P = K[ks]; B = Bx[ks]
    h = (B[:, 3] - B[:, 1]); cx = (B[:, 0] + B[:, 2]) / 2; foot = B[:, 3]; sgn = -1 if s == 0 else 1
    out = np.full(13, np.nan)
    if np.all(np.isnan(h)): return out
    hm = np.nanmedian(h); v = lambda j: P[:, j, :2]
    up = lambda j, ref: np.nanmax((v(ref)[:, 1] - v(j)[:, 1]) / hm)
    hiL, hiR = up(9, 5), up(10, 6); arm = (9, 7, 5) if hiL >= hiR else (10, 8, 6)
    w = v(arm[0])
    out[0] = max(hiL, hiR); out[1] = np.nanmax((v(0)[:, 1] - w[:, 1]) / hm)
    out[2] = np.nanmean(sgn * (w[:, 0] - cx) / hm); out[3] = np.nanmean(np.abs(w[:, 0] - cx) / hm)
    out[4] = np.nanmean(ang(v(arm[0]), v(arm[1]), v(arm[2])))
    shc = (v(5) + v(6)) / 2; hpc = (v(11) + v(12)) / 2
    out[5] = np.nanmean(sgn * (shc[:, 0] - hpc[:, 0]) / hm); out[6] = np.nanmean((hpc[:, 1] - shc[:, 1]) / hm)
    an = (v(15) + v(16)) / 2; out[7] = np.nanmean((an[:, 1] - hpc[:, 1]) / hm)
    out[8] = np.nanmean((B[:, 2] - B[:, 0]) / h); out[9] = np.nanmean(np.abs(v(15)[:, 0] - v(16)[:, 0]) / hm)
    out[10] = np.nanmean(sgn * (w[:, 0] - cx) / hm); out[11] = np.nanmean((foot - w[:, 1]) / hm); out[12] = np.nanmax((foot - w[:, 1]) / hm)
    return out

def keep_near_court(z, H):
    """和 Colab 抽姿勢時一樣：只留腳在球場附近的人（去掉裁判、觀眾）。"""
    b = z["box"]; W, Hh = z["wh"]; sx, sy = W / 1280.0, Hh / 720.0
    feet = np.stack([(b[:, 0] + b[:, 2]) / 2 / sx, b[:, 3] / sy, np.ones(len(b))], 0); w = H @ feet
    keep = (w[0] / w[2] > -25) & (w[0] / w[2] < 375) & (w[1] / w[2] > 100) & (w[1] / w[2] < 860)
    return {**z, "frame": z["frame"][keep], "box": z["box"][keep], "kp": z["kp"][keep]}

def px_from_m(H):
    T = np.array([[300.0 / COURT_W_M, 0, 25], [0, 660.0 / COURT_L_M, 150], [0, 0, 1]])
    M = np.linalg.inv(np.asarray(H, float)) @ T; return (M / M[2, 2]).round(8).tolist()

CLASS_ZH = {"net": "網前小球", "smash": "殺球", "lift": "挑球", "clear": "長球", "drop": "切球", "drive": "平抽/推撲", "serve": "發球"}
CLASS_EN = {"net": "Net shot", "smash": "Smash", "lift": "Lift", "clear": "Clear", "drop": "Drop", "drive": "Drive / push", "serve": "Serve"}

def analyze(z, corners, models, title="上傳的影片", video="", names=("上方球員", "下方球員"), progress=None):
    """z：dict(frame, box, kp, wh, fps, n_frames)，box/kp 用影片原始像素；corners：1280×720 座標的球場四角（左上、右上、左下、右下）。"""
    H = homography(np.asarray(corners, float), WORLD)
    z = keep_near_court(z, H)
    FPS = float(z["fps"]) if float(z["fps"]) > 0 else 25.0
    hit, stroke = Trees(models["hit"]), Trees(models["stroke"]); NT = np.array(models["next_table"]); pr = models["params"]
    if progress: progress("找球員")
    T = hitdet.player_tracks(z, H); KP = keypoints_by_side(z, H); N = T["N"]
    if progress: progress("找擊球")
    X = hitdet.features(T); bb = np.r_[T["BOTH"], T["BOTH"]]
    P = np.zeros(len(X))
    if bb.any(): P[bb] = hit.proba(X[bb])[:, 1]
    rallies = hitdet.detect(T, P, FPS, pr["thr"], pr["gap_s"], pr["min_hits"])
    if progress: progress("判斷球種")
    ALL = CLASSES + ["serve"]
    def posm(s, f):
        k = min(N - 1, f // 2); return T["POS"][s][0][k], T["POS"][s][1][k]
    r2 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)
    swaps, prev_end, flip = {}, None, False
    for i, r in enumerate(rallies):                     # 長休息（> 75 秒，換局）就換邊
        if prev_end is not None and r[0][0] - prev_end > FPS * 75: flip = not flip
        swaps[i] = flip; prev_end = r[-1][0]
    web, setno, last_flip, nstroke = [], 1, False, 0
    for ri, hits in enumerate(rallies):
        if swaps[ri] != last_flip: setno += 1; last_flip = swaps[ri]
        nm = {0: "B", 1: "A"} if swaps[ri] else {0: "A", 1: "B"}
        rows, PF, WI = [], [], []
        for k, (f, s, v) in enumerate(hits):
            o = 1 - s; p = posm(s, f); q = posm(o, f)
            if k + 1 < len(hits): f2 = hits[k + 1][0]; land = posm(o, f2); flight = (f2 - f) / FPS
            else: land = posm(o, int(f + FPS * 0.8)); flight = 0.8
            rows.append({"frame": f, "side": s, "p_mx": p[0], "p_my": p[1], "o_mx": q[0], "o_my": q[1], "land_mx": land[0], "land_my": land[1], "flight_s": flight, "conf": v})
            kk = min(N - 1, f // 2); WI.append(s * N + kk); PF.append(posefeat(KP, s, kk))
        S = pd.DataFrame(rows)
        F = traj_features(S.fillna({"p_mx": 3, "p_my": 3, "o_mx": 3, "o_my": 10, "land_mx": 3, "land_my": 10}))
        parts = {"B": F.values, "W": X[np.array(WI)], "P": np.array(PF)[:, models["pcol"]]}
        PR = stroke.proba(np.hstack([parts[c] for c in models["stroke_features"]]))
        tp = ["serve" if i == 0 else CLASSES[int(PR[i].argmax())] for i in range(len(S))]
        t = [ALL.index(x) for x in tp]; PN = np.array([NT[t[i - 1] if i else 7, t[i]] for i in range(len(t))])
        strokes = []
        for i, row in S.iterrows():
            strokes.append({"n": i + 1, "frame": int(row.frame), "t": round(row.frame / FPS, 2), "hitter": nm[int(row.side)],
                            "type_pred": tp[i], "type_prob": ({"serve": 1.0} if i == 0 else dict(zip(CLASSES, PR[i].round(3).tolist()))), "type_gt": None,
                            "hit": [r2(row.p_mx), r2(row.p_my)], "opp": [r2(row.o_mx), r2(row.o_my)], "land": [r2(row.land_mx), r2(row.land_my)],
                            "next_pred": ([{"cls": CLASSES[c], "p": round(float(PN[i, c]), 3)} for c in np.argsort(-PN[i])[:3]] if i + 1 < len(S) else []),
                            "next_gt": None, "hit_conf": round(float(row.conf), 3)})
        nstroke += len(strokes)
        start, end = max(0, hits[0][0] / FPS - 1.2), hits[-1][0] / FPS + 1.5
        fs = np.arange(int(start * FPS), int(end * FPS), 4); track = {"t": [round(f / FPS, 2) for f in fs]}
        for s in (0, 1): track[nm[s]] = [[r2(posm(s, int(f))[0]), r2(posm(s, int(f))[1])] for f in fs]
        web.append({"id": ri + 1, "set": setno, "rally": ri + 1, "score": "", "winner": None, "matched": False,
                    "start": round(start, 2), "end": round(end, 2), "strokes": strokes, "track": track})
    classes = {c: {"zh": CLASS_ZH[c], "en": CLASS_EN[c]} for c in ALL}
    return {"match": {"id": "upload", "title": title, "tournament": "上傳的影片・系統偵測", "players": {"A": names[0], "B": names[1]}, "fps": int(round(FPS)),
                      "video": video, "source": "tracking", "upload": True, "court": {"w": COURT_W_M, "l": COURT_L_M},
                      "px_from_m": px_from_m(H), "px_size": [1280, 720], "eval": None},
            "classes": classes, "results": {}, "rallies": web,
            "summary": {"rallies": len(web), "strokes": nstroke, "samples": int(N), "detections": int(len(z["frame"]))}}

def _py(x):
    return x.to_py() if hasattr(x, "to_py") else x
def run_from_js(frame, box, kp, wh, fps, n_frames, corners, models_json, title, video, names=None):
    """Pyodide 入口：frame / box / kp 是 JS 的 Int32Array / Float32Array，其餘是一般的 list 與字串。"""
    fr = np.array(_py(frame), dtype=np.int32).astype(int); bx = np.array(_py(box), dtype=np.float32); k = np.array(_py(kp), dtype=np.float32)
    z = {"frame": fr, "box": bx.reshape(-1, 4), "kp": k.reshape(-1, 17, 3), "wh": np.asarray(_py(wh), float), "fps": float(fps), "n_frames": int(n_frames)}
    nm = tuple(_py(names)) if names is not None else ("上方球員", "下方球員")
    out = analyze(z, [list(c) for c in _py(corners)], MODELS if models_json is None else json.loads(models_json), title=title, video=video, names=nm)
    return json.dumps(out, ensure_ascii=False)
MODELS = None
