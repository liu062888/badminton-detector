"""完整 pipeline（demo 比賽，不需要追到羽球）：
整場球員姿勢（YOLO11-Pose）→ 每位球員的手腕速度 → 學出來的「擊球幀」偵測器 → 擊球與擊球者
→ 依擊球間隔切 rally → 球員俯視座標（homography）→ 球種分類 → 下一拍預測 → 網站資料，並對照標註評估。

擊球偵測器用 GBDT：輸入每位球員前後 ±5 個取樣點（每點 2 幀）的手腕速度（除以身高）與對手的手腕速度，
輸出「這一刻是不是這位球員的擊球」。用 2-fold（以「局」為單位）交叉：第 1 局訓練→預測第 2 局，第 2 局訓練→預測第 1 局，
所以每一局的結果都來自沒看過那一局的模型。

（若之後有 TrackNetV3 的 colab_results/results/tracknet/{mid}_ball.csv，可再加入球的方向反轉當額外特徵。）
需要：colab_results/results/pose_full/{mid}.npz
用法：python 06_demo_pipeline.py [match_id]
"""
import json, os, pickle, sys, itertools
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from common import *
from feats import traj_features

MID = int(sys.argv[1]) if len(sys.argv) > 1 else DEMO_MATCH
OFF = FRAME_OFFSET.get(MID, 0)
RES = os.path.join(ROOT, "colab_results", "results")
st_all = pd.read_csv(os.path.join(OUT, "strokes.csv"))
gt = st_all[st_all.match_id == MID].reset_index(drop=True)
gt["vf"] = (gt.frame_num + OFF).astype(int)                       # 影片上的幀
gt["side"] = np.where(gt.p_my < COURT_L_M / 2, 0, 1)              # 0 = 畫面上方（遠端）
FPS = float(gt.fps.iloc[0])
m, Hs = load_matches(); H = Hs[MID]; mi = m[m.id == MID].iloc[0]

# ---------------- 1. 每一幀的近端 / 遠端球員 ----------------
z = np.load(os.path.join(RES, "pose_full", f"{MID}.npz"))
fr, box, kp = z["frame"], z["box"].copy(), z["kp"]
W, Hh = z["wh"]; SX, SY = W / 1280.0, Hh / 720.0
box[:, [0, 2]] /= SX; box[:, [1, 3]] /= SY; kp = kp.copy(); kp[..., 0] /= SX; kp[..., 1] /= SY
NF = int(z["n_frames"])
fmx, fmy = px_to_m(H, (box[:, 0] + box[:, 2]) / 2, box[:, 3])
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

FS = np.arange(0, NF, 2); N = len(FS)           # Colab 每 2 幀偵測一次
def player_series(s):
    ii = pick[s][FS]; ok = ii >= 0
    wr = np.full((N, 2, 2), np.nan); c = np.zeros((N, 2)); h = np.full(N, np.nan)
    wr[ok] = kp[ii[ok]][:, [9, 10], :2]; c[ok] = kp[ii[ok]][:, [9, 10], 2]; wr[c < 0.3] = np.nan
    h[ok] = box[ii[ok], 3] - box[ii[ok], 1]
    v = np.linalg.norm(np.diff(wr, axis=0, prepend=wr[:1]), axis=2)
    v = np.where(np.isnan(v), -1, v).max(1); v[v < 0] = np.nan
    v = pd.Series(v / h).rolling(3, center=True, min_periods=1).mean().values
    mxs, mys = np.full(N, np.nan), np.full(N, np.nan); mxs[ok] = fmx[ii[ok]]; mys[ok] = fmy[ii[ok]]
    return v, ok, mxs, mys
S0, S1 = player_series(0), player_series(1)
SP, OK = [S0[0], S1[0]], [S0[1], S1[1]]
POS = {s: (pd.Series(S[2]).interpolate(limit=15, limit_area="inside").values,
           pd.Series(S[3]).interpolate(limit=15, limit_area="inside").values) for s, S in ((0, S0), (1, S1))}
BOTH = OK[0] & OK[1]                             # 主轉播視角：兩位球員都在場上

# ---------------- 2. 擊球幀偵測器（GBDT，以局做 2-fold 交叉） ----------------
def feats(s):
    a, o = np.nan_to_num(SP[s]), np.nan_to_num(SP[1 - s]); cols = []
    for k in range(-5, 6): cols += [np.roll(a, -k), np.roll(o, -k)]
    return np.c_[np.stack(cols, 1), np.full(N, s), a - np.maximum(np.roll(a, 1), np.roll(a, -1))]
X = np.r_[feats(0), feats(1)]
lab = np.zeros(2 * N)
for _, r in gt.iterrows():
    k = int(r.vf) // 2
    for d in (-1, 0, 1):
        if 0 <= k + d < N: lab[int(r.side) * N + k + d] = 1
frm = np.r_[FS, FS]; setid = np.zeros(2 * N, int)
for s_, g in gt.groupby("set"): setid[(frm >= g.vf.min() - 300) & (frm <= g.vf.max() + 300)] = s_
bb = np.r_[BOTH, BOTH]
P = np.zeros(2 * N)
sets = sorted(gt.set.unique())
for s_ in sets:                                  # 每一局都用「沒看過這一局」的模型預測
    trn = bb & (setid > 0) & (setid != s_); tst = bb & (setid == s_)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(X[trn], lab[trn])
    P[tst] = clf.predict_proba(X[tst])[:, 1]

def detect(thr=0.7, gap=2.5, minhits=2):
    cands = []
    for s in (0, 1):
        p = P[s * N:(s + 1) * N]
        for i in range(2, N - 2):
            if p[i] >= thr and p[i] == p[i - 2:i + 3].max(): cands.append((int(FS[i]), s, float(p[i])))
    cands.sort(); hits = []
    for f, s, v in cands:                        # 擊球者必須輪流；同一人 0.7 秒內、或任何人 0.35 秒內只留最強的
        if hits and ((hits[-1][1] == s and f - hits[-1][0] < FPS * 0.7) or f - hits[-1][0] < FPS * 0.35):
            if v > hits[-1][2]: hits[-1] = (f, s, v)
            continue
        hits.append((f, s, v))
    rallies, cur = [], []
    for h in hits:                               # 兩拍間隔超過 gap 秒就切成下一個 rally
        if cur and h[0] - cur[-1][0] > gap * FPS: rallies.append(cur); cur = []
        cur.append(h)
    if cur: rallies.append(cur)
    return [r for r in rallies if len(r) >= minhits]

TOL = 6   # 容許 ±6 幀（0.24 秒）
def evaluate(rallies, use_sets):
    G = gt[gt.set.isin(use_sets)].reset_index(drop=True)
    lo, hi = G.vf.min() - 200, G.vf.max() + 200
    rallies = [r for r in rallies if lo <= r[0][0] <= hi]
    hits = [h for r in rallies for h in r]; gf = G.vf.values
    used, tp, err, sok, pos = set(), 0, [], 0, []
    for f, s, v in hits:
        dd = np.abs(gf - f)
        for j in np.argsort(dd):
            if dd[j] > TOL: break
            if j not in used:
                used.add(j); tp += 1; err.append(int(f - gf[j])); sok += int(s == G.side[j])
                k = f // 2
                if not np.isnan(G.p_mx[j]) and not np.isnan(POS[s][0][k]): pos.append(float(np.hypot(POS[s][0][k] - G.p_mx[j], POS[s][1][k] - G.p_my[j])))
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
                    "mean_abs_time_err_ms": float(np.mean(np.abs(err)) / FPS * 1000) if err else None, "tolerance_frames": TOL},
            "hitter_accuracy": sok / max(tp, 1),
            "hit_point_error_m": {"mean": float(np.mean(pos)) if pos else None, "median": float(np.median(pos)) if pos else None},
            "rally": {"detected": len(rallies), "gt": len(GR), "matched": mt, "precision": mt / max(len(rallies), 1), "recall": mt / len(GR)}}

# 參數只看第 1 局挑（第 2 局完全沒參與任何選擇），報告兩局的結果
best = None
for thr, gap, mh in itertools.product([0.4, 0.5, 0.6, 0.7, 0.8], [1.6, 2.0, 2.5], [2, 3]):
    e = evaluate(detect(thr, gap, mh), [sets[0]])
    sc = e["hit"]["f1"] + 0.5 * 2 * e["rally"]["precision"] * e["rally"]["recall"] / max(e["rally"]["precision"] + e["rally"]["recall"], 1e-9)
    if best is None or sc > best[0]: best = (sc, (thr, gap, mh))
PARAM = best[1]
rallies = detect(*PARAM)
np.savez_compressed(os.path.join(OUT, f"hit_signal_{MID}.npz"), fs=FS, sp0=SP[0], sp1=SP[1], p0=P[:N], p1=P[N:], gt_vf=gt.vf.values, gt_side=gt.side.values,
                    det=np.array([(h[0], h[1]) for r in rallies for h in r]))
summary = {"match": MID, "method": "pose-based hit detector (GBDT on wrist speed, 2-fold by set)", "params": dict(zip(["thr", "gap_s", "min_hits"], PARAM)),
           "all_sets": evaluate(rallies, sets), "per_set": {int(s): evaluate(rallies, [s]) for s in sets}}
summary.update(summary["all_sets"])
json.dump(summary, open(os.path.join(OUT, f"pipeline_eval_{MID}.json"), "w"), indent=1)
print(json.dumps({k: summary[k] for k in ["params", "hit", "hitter_accuracy", "hit_point_error_m", "rally"]}, indent=1))

# ---------------- 3. 每一拍：位置、球種、下一拍 → 網站 ----------------
traj = pickle.load(open(os.path.join(OUT, "traj_gbdt.pkl"), "rb"))
nxt = pickle.load(open(os.path.join(OUT, "next_shot_gbdt.pkl"), "rb"))
gt_r = gt.groupby(["set", "rally"]).agg(f0=("vf", "min"), f1=("vf", "max")).reset_index()
def posm(s, f):
    k = min(N - 1, f // 2); return POS[s][0][k], POS[s][1][k]
r2 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)
ALL = CLASSES + ["serve"]
web_rallies = []
for ri, hits in enumerate(rallies):
    a, b = hits[0][0], hits[-1][0]
    # 對應到標註的 rally（只用來評估、比分、以及「哪位球員在哪一邊」——實際使用時由使用者每局指定一次）
    best, gi = 0, None
    for j, r in gt_r.iterrows():
        inter = max(0, min(b, r.f1) - max(a, r.f0)); uni = max(b, r.f1) - min(a, r.f0); v = inter / uni if uni > 0 else 0
        if v > best: best, gi = v, j
    g = None
    if gi is not None and best >= 0.3:
        rr = gt_r.loc[gi]; g = gt[(gt.set == rr.set) & (gt.rally == rr.rally)].reset_index(drop=True)
        name = g.groupby("side").player.agg(lambda x: x.mode().iloc[0]).to_dict()
    else:
        near = gt[(gt.vf - a).abs() < FPS * 600]
        name = near.groupby("side").player.agg(lambda x: x.mode().iloc[0]).to_dict() if len(near) else {0: "B", 1: "A"}
    rows = []
    for k, (f, s, v) in enumerate(hits):
        o = 1 - s; p = posm(s, f); q = posm(o, f)
        if k + 1 < len(hits): f2 = hits[k + 1][0]; land = posm(o, f2); flight = (f2 - f) / FPS
        else: land = posm(o, int(f + FPS * 0.8)); flight = 0.8
        rows.append({"frame": f, "side": s, "player": name.get(s, "A" if s else "B"), "p_mx": p[0], "p_my": p[1], "o_mx": q[0], "o_my": q[1],
                     "land_mx": land[0], "land_my": land[1], "flight_s": flight, "conf": v})
    S = pd.DataFrame(rows); S["ball_round"] = np.arange(1, len(S) + 1)
    F = traj_features(S.fillna({"p_mx": 3, "p_my": 3, "o_mx": 3, "o_my": 10, "land_mx": 3, "land_my": 10}))
    PR = traj.predict_proba(F)
    S["type_pred"] = ["serve" if i == 0 else CLASSES[int(PR[i].argmax())] for i in range(len(S))]
    hist = [ALL.index(t) for t in S.type_pred]
    Xn = F.copy().reset_index(drop=True)
    for j, c in enumerate(["h1", "h2", "h3"]): Xn[c] = [hist[i - j] if i - j >= 0 else 7 for i in range(len(S))]
    Xn["ball_round"] = S.ball_round.values
    PN = nxt.predict_proba(Xn)
    gm = {}
    if g is not None:
        used = set()
        for i, row in S.iterrows():
            d = (g.vf - row.frame).abs(); d[list(used)] = 10 ** 9; j = d.idxmin()
            if d[j] <= TOL: gm[i] = j; used.add(j)
    strokes = []
    for i, row in S.iterrows():
        j = gm.get(i)
        strokes.append({"n": int(row.ball_round), "frame": int(row.frame), "t": round(row.frame / FPS, 2), "hitter": row.player,
                        "type_pred": row.type_pred, "type_prob": ({"serve": 1.0} if i == 0 else dict(zip(CLASSES, PR[i].round(3).tolist()))),
                        "type_gt": (g.cls[j] if j is not None and isinstance(g.cls[j], str) else None),
                        "hit": [r2(row.p_mx), r2(row.p_my)], "opp": [r2(row.o_mx), r2(row.o_my)], "land": [r2(row.land_mx), r2(row.land_my)],
                        "next_pred": ([{"cls": CLASSES[c], "p": round(float(PN[i, c]), 3)} for c in np.argsort(-PN[i])[:3]] if i + 1 < len(S) else []),
                        "next_gt": (g.next_cls[j] if j is not None and isinstance(g.next_cls[j], str) else None),
                        "hit_conf": round(float(row.conf), 3)})
    start, end = a / FPS - 1.2, b / FPS + 1.5
    fs = np.arange(int(start * FPS), int(end * FPS), 4)
    track = {"t": [round(f / FPS, 2) for f in fs]}
    for s in (0, 1):
        track[name.get(s, "A" if s else "B")] = [[r2(posm(s, int(f))[0]), r2(posm(s, int(f))[1])] for f in fs]
    last = g.iloc[-1] if g is not None else None
    web_rallies.append({"id": len(web_rallies) + 1, "set": int(g.set[0]) if g is not None else 0, "rally": int(g.rally[0]) if g is not None else 0,
                        "score": f"{int(last.roundscore_A)}-{int(last.roundscore_B)}" if last is not None else "",
                        "winner": (last.getpoint_player if last is not None and isinstance(last.getpoint_player, str) else None),
                        "matched": g is not None, "start": round(start, 2), "end": round(end, 2), "strokes": strokes, "track": track})
# 沒對應到標註的偵測（多半是重播畫面）放在該局最後，編號用偵測順序
for r in web_rallies:
    if not r["matched"]:
        prev = [x for x in web_rallies if x["matched"] and x["start"] < r["start"]]
        r["set"] = prev[-1]["set"] if prev else int(sets[0]); r["rally"] = 0
acc = [s["type_pred"] == s["type_gt"] for r in web_rallies for s in r["strokes"] if s["type_gt"] in CLASSES and s["type_pred"] in CLASSES]
summary["type_accuracy_on_detected"] = float(np.mean(acc)) if acc else None; summary["type_n"] = len(acc)
json.dump(summary, open(os.path.join(OUT, f"pipeline_eval_{MID}.json"), "w"), indent=1)
classes, results = web_meta()
out = {"match": {"id": MID, "title": f"{mi.winner} vs {mi.loser}", "tournament": f"{mi.tournament} {mi['round']}",
                 "players": {"A": mi.winner, "B": mi.loser}, "fps": int(FPS), "video": f"../videos/{MID}.mp4", "source": "tracking",
                 "model": {"zh": "軌跡模型（系統偵測的位置與擊球時間）", "en": "trajectory model (detected positions & hit times)"},
                 "court": {"w": COURT_W_M, "l": COURT_L_M}, "eval": summary},
       "classes": classes, "results": results, "rallies": web_rallies}
with open(os.path.join(ROOT, "web", "data.js"), "w", encoding="utf-8") as f:
    f.write("window.MATCH_DATA = " + json.dumps(out, ensure_ascii=False) + ";\n")
write_match_js(out, MID, f"第 {MID} 場・{short_name(mi.winner)} vs {short_name(mi.loser)}（系統偵測）",
               f"Match {MID} · {short_name(mi.winner)} vs {short_name(mi.loser)} (detected)")
print("球種正確率（偵測到且對得上標註的拍）", summary["type_accuracy_on_detected"], "n", summary["type_n"])
print("web/data.js：", len(web_rallies), "個 rally（", sum(r["matched"] for r in web_rallies), "個對得上標註）")
