"""擊球偵測共用模組：整場姿勢 → 近端/遠端球員 → 手腕速度 → 特徵 → 偵測擊球與 rally。
06_demo_pipeline.py（同一場內以局交叉驗證）和 09_analyze_match.py（任何一場轉播比賽）都用這裡的函式。"""
import json, os
import numpy as np, pandas as pd
from common import COURT_L_M, world_to_m

# ---------- 球場座標 ----------
WORLD_CORNERS = np.float32([[25, 150], [325, 150], [25, 810], [325, 810]])   # 左上、右上、左下、右下（ShuttleSet 的球場單位）

def homography_from_corners(corners_px):
    """畫面上球場外框四角（左上、右上、左下、右下，1280x720 座標）→ 畫面轉球場的 homography。"""
    import cv2
    return cv2.getPerspectiveTransform(np.float32(corners_px), WORLD_CORNERS)

def px_to_m_H(H, x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    w = H @ np.stack([x, y, np.ones_like(x)], 0).reshape(3, -1)
    mx, my = world_to_m(w[0] / w[2], w[1] / w[2])
    return mx.reshape(x.shape), my.reshape(x.shape)

# ---------- 球員序列 ----------
def player_tracks(z, H):
    """回傳 dict：FS（取樣幀）、N、SP[side]（手腕速度/身高）、OK[side]、POS[side]=(mx,my)。side 0 = 畫面上方（遠端）。"""
    fr, box, kp = z["frame"], z["box"].copy(), z["kp"].copy()
    W, Hh = z["wh"]; SX, SY = W / 1280.0, Hh / 720.0
    box[:, [0, 2]] /= SX; box[:, [1, 3]] /= SY; kp[..., 0] /= SX; kp[..., 1] /= SY
    NF = int(z["n_frames"])
    fmx, fmy = px_to_m_H(H, (box[:, 0] + box[:, 2]) / 2, box[:, 3])
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    side = np.where(fmy < COURT_L_M / 2, 0, 1)
    inside = (fmx > -0.8) & (fmx < 6.9) & (fmy > -1.2) & (fmy < 14.6)
    pick = {0: np.full(NF, -1), 1: np.full(NF, -1)}
    dfp = pd.DataFrame({"f": fr, "s": side, "a": area, "mx": fmx, "my": fmy, "i": np.arange(len(fr))})[inside]
    for s in (0, 1):
        last = None
        for f, g in dfp[dfp.s == s].groupby("f"):
            if last is None or len(g) == 1: r = g.loc[g.a.idxmax()]
            else: r = g.loc[(np.hypot(g.mx - last[0], g.my - last[1]) - 1e-4 * g.a).idxmin()]   # 同側有線審時選最連續的
            last = (r.mx, r.my); pick[s][int(f)] = int(r.i)
    FS = np.arange(0, NF, 2); N = len(FS)
    SP, OK, POS = {}, {}, {}
    for s in (0, 1):
        ii = pick[s][FS]; ok = ii >= 0
        wr = np.full((N, 2, 2), np.nan); c = np.zeros((N, 2)); h = np.full(N, np.nan)
        wr[ok] = kp[ii[ok]][:, [9, 10], :2]; c[ok] = kp[ii[ok]][:, [9, 10], 2]; wr[c < 0.3] = np.nan
        h[ok] = box[ii[ok], 3] - box[ii[ok], 1]
        v = np.linalg.norm(np.diff(wr, axis=0, prepend=wr[:1]), axis=2)
        v = np.where(np.isnan(v), -1, v).max(1); v[v < 0] = np.nan
        SP[s] = pd.Series(v / h).rolling(3, center=True, min_periods=1).mean().values
        OK[s] = ok
        mxs, mys = np.full(N, np.nan), np.full(N, np.nan); mxs[ok] = fmx[ii[ok]]; mys[ok] = fmy[ii[ok]]
        POS[s] = (pd.Series(mxs).interpolate(limit=15, limit_area="inside").values,
                  pd.Series(mys).interpolate(limit=15, limit_area="inside").values)
    return {"FS": FS, "N": N, "SP": SP, "OK": OK, "POS": POS, "BOTH": OK[0] & OK[1], "NF": NF}

def features(T):
    """每個取樣點、每位球員一列：自己與對手前後 ±5 個取樣點的手腕速度。前 N 列是 side 0，後 N 列是 side 1。"""
    N, SP = T["N"], T["SP"]
    def one(s):
        a, o = np.nan_to_num(SP[s]), np.nan_to_num(SP[1 - s]); cols = []
        for k in range(-5, 6): cols += [np.roll(a, -k), np.roll(o, -k)]
        return np.c_[np.stack(cols, 1), np.full(N, s), a - np.maximum(np.roll(a, 1), np.roll(a, -1))]
    return np.r_[one(0), one(1)]

def labels(T, gt):
    """gt 需要欄位 vf（影片幀）、side。擊球幀前後 1 個取樣點都算正例。"""
    N = T["N"]; lab = np.zeros(2 * N)
    for _, r in gt.iterrows():
        k = int(r.vf) // 2
        for d in (-1, 0, 1):
            if 0 <= k + d < N: lab[int(r.side) * N + k + d] = 1
    return lab

def detect(T, P, fps, thr=0.4, gap=2.5, minhits=3):
    """P：每列的擊球機率（長度 2N）。擊球者必須輪流；兩拍間隔超過 gap 秒就切成下一個 rally。"""
    FS, N = T["FS"], T["N"]; cands = []
    for s in (0, 1):
        p = P[s * N:(s + 1) * N]
        for i in range(2, N - 2):
            if p[i] >= thr and p[i] == p[i - 2:i + 3].max(): cands.append((int(FS[i]), s, float(p[i])))
    cands.sort(); hits = []
    for f, s, v in cands:
        if hits and ((hits[-1][1] == s and f - hits[-1][0] < fps * 0.7) or f - hits[-1][0] < fps * 0.35):
            if v > hits[-1][2]: hits[-1] = (f, s, v)
            continue
        hits.append((f, s, v))
    rallies, cur = [], []
    for h in hits:
        if cur and h[0] - cur[-1][0] > gap * fps: rallies.append(cur); cur = []
        cur.append(h)
    if cur: rallies.append(cur)
    return [r for r in rallies if len(r) >= minhits]

def evaluate(T, rallies, gt, fps, tol=6):
    """和標註比對：擊球 precision/recall/F1、時間誤差、擊球者正確率、擊球位置誤差、rally 切分（IoU ≥ 0.5）。"""
    G = gt.reset_index(drop=True)
    lo, hi = G.vf.min() - 200, G.vf.max() + 200
    rallies = [r for r in rallies if lo <= r[0][0] <= hi]
    hits = [h for r in rallies for h in r]; gf = G.vf.values
    used, tp, err, sok, pos = set(), 0, [], 0, []
    for f, s, v in hits:
        dd = np.abs(gf - f)
        for j in np.argsort(dd):
            if dd[j] > tol: break
            if j not in used:
                used.add(j); tp += 1; err.append(int(f - gf[j])); sok += int(s == G.side[j])
                k = min(T["N"] - 1, f // 2); px, py = T["POS"][s][0][k], T["POS"][s][1][k]
                if not np.isnan(G.p_mx[j]) and not np.isnan(px): pos.append(float(np.hypot(px - G.p_mx[j], py - G.p_my[j])))
                break
    GR = G.groupby(["set", "rally"]).vf.agg(["min", "max"]).values; mt, ur = 0, set()
    for r in rallies:
        a, b = r[0][0], r[-1][0]; best, bj = 0, None
        for j, (c, e) in enumerate(GR):
            if j in ur: continue
            inter = max(0, min(b, e) - max(a, c)); uni = max(b, e) - min(a, c); v = inter / uni if uni > 0 else 0
            if v > best: best, bj = v, j
        if best >= 0.5: mt += 1; ur.add(bj)
    Pp, Rr = tp / max(len(hits), 1), tp / len(gf)
    return {"hit": {"tp": tp, "detected": len(hits), "gt": len(gf), "precision": Pp, "recall": Rr, "f1": 2 * Pp * Rr / max(Pp + Rr, 1e-9),
                    "mean_abs_frame_err": float(np.mean(np.abs(err))) if err else None,
                    "mean_abs_time_err_ms": float(np.mean(np.abs(err)) / fps * 1000) if err else None, "tolerance_frames": tol},
            "hitter_accuracy": sok / max(tp, 1),
            "hit_point_error_m": {"mean": float(np.mean(pos)) if pos else None, "median": float(np.median(pos)) if pos else None},
            "rally": {"detected": len(rallies), "gt": len(GR), "matched": mt, "precision": mt / max(len(rallies), 1), "recall": mt / len(GR)}}
