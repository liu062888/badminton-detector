"""分析任何一場轉播比賽（單打、固定主鏡頭），產生網站資料 web/matches/<key>.js。
需要：那場比賽的整場姿勢（Colab 的 pose_full/<id>.npz）＋ 08 訓練好的 outputs/hit_detector.pkl。

A. ShuttleSet 裡的比賽（球場四角和標註都有，會順便和標註比對、算準確率）：
     python 09_analyze_match.py --match 31
B. 任何其他轉播影片（先用 tools/corner_picker.html 點球場四角，存成 corners.json）：
     python 09_analyze_match.py --pose ../colab_results/results/pose_full/my_match.npz --corners ../tools/corners.json --video ../videos/my_match.mp4 --key my_match
"""
import argparse, json, os, pickle
import numpy as np, pandas as pd
from common import *
from feats import traj_features
import hitdet

ap = argparse.ArgumentParser()
ap.add_argument("--match", type=int); ap.add_argument("--pose"); ap.add_argument("--corners"); ap.add_argument("--video"); ap.add_argument("--key")
a = ap.parse_args()
det = pickle.load(open(os.path.join(OUT, "hit_detector.pkl"), "rb"))
traj = pickle.load(open(os.path.join(OUT, "traj_gbdt.pkl"), "rb"))
nxt = pickle.load(open(os.path.join(OUT, "next_shot_gbdt.pkl"), "rb"))

gt = None
if a.match is not None:                                     # A. ShuttleSet 比賽
    MID = a.match; key = str(MID)
    m, Hs = load_matches(); mi = m[m.id == MID].iloc[0]; H = Hs[MID]
    z = np.load(a.pose or os.path.join(ROOT, "colab_results", "results", "pose_full", f"{MID}.npz"))
    st = pd.read_csv(os.path.join(OUT, "strokes.csv")); gt = st[st.match_id == MID].copy()
    gt["vf"] = (gt.frame_num + FRAME_OFFSET.get(MID, 0)).astype(int); gt["side"] = np.where(gt.p_my < COURT_L_M / 2, 0, 1)
    names = {"A": mi.winner, "B": mi.loser}; title = f"{mi.winner} vs {mi.loser}"; tour = f"{mi.tournament} {mi['round']}"
    video = a.video or f"../videos/{MID}.mp4"
else:                                                       # B. 其他轉播影片
    cj = json.load(open(a.corners, encoding="utf-8"))
    H = hitdet.homography_from_corners(cj["corners"]); z = np.load(a.pose); key = a.key or "custom"; MID = key
    names = {"A": cj["players"]["top"], "B": cj["players"]["bottom"]}; title = f"{names['A']} vs {names['B']}"
    tour = cj.get("title", ""); video = a.video or ""
FPS = float(z["fps"]) if float(z["fps"]) > 0 else 25.0
IN_SAMPLE = gt is not None and int(MID) in det["trained_on"]
if IN_SAMPLE:
    print(f"注意：第 {MID} 場是偵測器的訓練資料，這裡的數字不是跨比賽的結果，也不會寫入網站（第 {MID} 場的網站資料請用 06_demo_pipeline.py）")

# ---------- 偵測 ----------
T = hitdet.player_tracks(z, H)
X = hitdet.features(T); bb = np.r_[T["BOTH"], T["BOTH"]]
P = np.zeros(len(X)); P[bb] = det["clf"].predict_proba(X[bb])[:, 1]
pr = det["params"]
rallies = hitdet.detect(T, P, FPS, pr["thr"], pr["gap_s"], pr["min_hits"])
print("偵測到", len(rallies), "個 rally，", sum(len(r) for r in rallies), "拍")

summary = None
if gt is not None:
    summary = hitdet.evaluate(T, rallies, gt, FPS)
    tol_t = int(round(6 / 25 * FPS))                         # 和第 9 場（25 fps、±6 幀）一樣的 ±0.24 秒
    if tol_t != 6: summary["hit_same_time_tolerance"] = dict(hitdet.evaluate(T, rallies, gt, FPS, tol=tol_t)["hit"], tolerance_s=0.24)
    summary.update({"match": int(MID), "method": f"pose-based hit detector trained on match {det['trained_on']}, applied to match {MID} (cross-match)",
                    "params": pr, "cross_match": int(MID) not in det["trained_on"]})
    print(json.dumps({k: summary[k] for k in ["hit", "hitter_accuracy", "hit_point_error_m", "rally"]}, indent=1))

# ---------- 球員名字對應：哪一邊是誰 ----------
def side_names(hits):
    """ShuttleSet：用該 rally 的標註（代表使用者每局指定一次）。其他影片：第一局 top=A，之後每次長休息（> 75 秒，換局）就換邊。"""
    if gt is not None:
        a0, b0 = hits[0][0], hits[-1][0]
        g = gt[(gt.vf >= a0 - FPS * 3) & (gt.vf <= b0 + FPS * 3)]
        if len(g): return g.groupby("side").player.agg(lambda x: x.mode().iloc[0]).to_dict(), g
        near = gt.iloc[(gt.vf - a0).abs().argsort()[:20]]
        return near.groupby("side").player.agg(lambda x: x.mode().iloc[0]).to_dict(), None
    return None, None
swaps, prev_end, flip = {}, None, False
for i, r in enumerate(rallies):
    if prev_end is not None and r[0][0] - prev_end > FPS * 75: flip = not flip
    swaps[i] = flip; prev_end = r[-1][0]

def posm(s, f):
    k = min(T["N"] - 1, f // 2); return T["POS"][s][0][k], T["POS"][s][1][k]
r2 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)
ALL = CLASSES + ["serve"]
web_rallies, accs = [], []
setno, last_flip = 1, False
for ri, hits in enumerate(rallies):
    nm, g = side_names(hits)
    if nm is None:
        if swaps[ri] != last_flip: setno += 1; last_flip = swaps[ri]
        nm = {0: "B", 1: "A"} if swaps[ri] else {0: "A", 1: "B"}
    rows = []
    for k, (f, s, v) in enumerate(hits):
        o = 1 - s; p = posm(s, f); q = posm(o, f)
        if k + 1 < len(hits): f2 = hits[k + 1][0]; land = posm(o, f2); flight = (f2 - f) / FPS
        else: land = posm(o, int(f + FPS * 0.8)); flight = 0.8
        rows.append({"frame": f, "player": nm.get(s, "A" if s else "B"), "p_mx": p[0], "p_my": p[1], "o_mx": q[0], "o_my": q[1],
                     "land_mx": land[0], "land_my": land[1], "flight_s": flight, "conf": v})
    S = pd.DataFrame(rows); S["ball_round"] = np.arange(1, len(S) + 1)
    F = traj_features(S.fillna({"p_mx": 3, "p_my": 3, "o_mx": 3, "o_my": 10, "land_mx": 3, "land_my": 10}))
    PR = traj.predict_proba(F)
    S["type_pred"] = ["serve" if i == 0 else CLASSES[int(PR[i].argmax())] for i in range(len(S))]
    hist = [ALL.index(t) for t in S.type_pred]; Xn = F.copy().reset_index(drop=True)
    for j, c in enumerate(["h1", "h2", "h3"]): Xn[c] = [hist[i - j] if i - j >= 0 else 7 for i in range(len(S))]
    Xn["ball_round"] = S.ball_round.values; PN = nxt.predict_proba(Xn)
    gm = {}
    if g is not None:
        g = g.reset_index(drop=True); used = set()
        for i, row in S.iterrows():
            d = (g.vf - row.frame).abs(); d[list(used)] = 10 ** 9; j = d.idxmin()
            if d[j] <= 6: gm[i] = j; used.add(j)
    strokes = []
    for i, row in S.iterrows():
        j = gm.get(i); tg = g.cls[j] if j is not None and isinstance(g.cls[j], str) else None
        if tg in CLASSES and row.type_pred in CLASSES: accs.append(tg == row.type_pred)
        strokes.append({"n": int(row.ball_round), "frame": int(row.frame), "t": round(row.frame / FPS, 2), "hitter": row.player,
                        "type_pred": row.type_pred, "type_prob": ({"serve": 1.0} if i == 0 else dict(zip(CLASSES, PR[i].round(3).tolist()))),
                        "type_gt": tg, "hit": [r2(row.p_mx), r2(row.p_my)], "opp": [r2(row.o_mx), r2(row.o_my)], "land": [r2(row.land_mx), r2(row.land_my)],
                        "next_pred": ([{"cls": CLASSES[c], "p": round(float(PN[i, c]), 3)} for c in np.argsort(-PN[i])[:3]] if i + 1 < len(S) else []),
                        "next_gt": (g.next_cls[j] if j is not None and isinstance(g.next_cls[j], str) else None), "hit_conf": round(float(row.conf), 3)})
    start, end = hits[0][0] / FPS - 1.2, hits[-1][0] / FPS + 1.5
    fs = np.arange(int(start * FPS), int(end * FPS), 4); track = {"t": [round(f / FPS, 2) for f in fs]}
    for s in (0, 1): track[nm.get(s, "A" if s else "B")] = [[r2(posm(s, int(f))[0]), r2(posm(s, int(f))[1])] for f in fs]
    if g is not None and len(g):
        last = g.iloc[-1]; setv, rallyv = int(last.set), int(last.rally)
        score = f"{int(last.roundscore_A)}-{int(last.roundscore_B)}"; win = last.getpoint_player if isinstance(last.getpoint_player, str) else None
    else:
        setv, rallyv, score, win = (setno if gt is None else 0), (ri + 1 if gt is None else 0), "", None
    web_rallies.append({"id": ri + 1, "set": setv, "rally": rallyv, "score": score, "winner": win, "matched": g is not None,
                        "start": round(start, 2), "end": round(end, 2), "strokes": strokes, "track": track})
for r in web_rallies:
    if r["set"] == 0:
        prev = [x for x in web_rallies if x["set"] and x["start"] < r["start"]]; r["set"] = prev[-1]["set"] if prev else 1
if summary is not None:
    summary["type_accuracy_on_detected"] = float(np.mean(accs)) if accs else None; summary["type_n"] = len(accs)
    if not IN_SAMPLE: json.dump(summary, open(os.path.join(OUT, f"pipeline_eval_{MID}_xmatch.json"), "w"), indent=1)
classes, results = web_meta()
out = {"match": {"id": MID, "title": title, "tournament": tour, "players": names, "fps": int(round(FPS)), "video": video, "source": "tracking",
                 "model": {"zh": "軌跡模型（系統偵測；擊球偵測器用其他比賽訓練）", "en": "trajectory model (detected; hit detector trained on other matches)"},
                 "court": {"w": COURT_W_M, "l": COURT_L_M}, "eval": summary},
       "classes": classes, "results": results, "rallies": web_rallies}
def short(n):
    w = n.split(); up = [x for x in w if x.isupper() and len(x) > 1]
    return up[0] if up else w[-1]
if IN_SAMPLE: raise SystemExit("（訓練過的比賽，略過網站資料）")
write_match_js(out, key, f"第 {MID} 場・{short(names['A'])} vs {short(names['B'])}（系統偵測・跨比賽）" if gt is not None else f"{title}（系統偵測）",
               f"Match {MID} · {short(names['A'])} vs {short(names['B'])} (detected, cross-match)" if gt is not None else f"{title} (detected)", H=H)
print("已寫入 web/matches/" + key + ".js")
