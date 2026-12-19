"""把 demo 比賽整理成網站要讀的 JSON。
來源：ShuttleSet 標註（位置、正確答案）＋我們模型的預測（球種、下一拍）。
有 Colab 的追蹤結果之後，改跑 06_demo_pipeline.py，網站就會換成系統自己偵測的位置與擊球時間。"""
import json, os, pickle, sys, numpy as np, pandas as pd
from common import *
from feats import traj_features

mid = int(sys.argv[1]) if len(sys.argv) > 1 else DEMO_MATCH
df = pd.read_csv(os.path.join(OUT, "strokes.csv"))
m, _ = load_matches(); mi = m[m.id == mid].iloc[0]
d = df[df.match_id == mid].copy().reset_index(drop=True)
d["frame_num"] = d.frame_num + FRAME_OFFSET.get(mid, 0)   # 換成影片上的幀
src = "annotation"
traj = pickle.load(open(os.path.join(OUT, "traj_gbdt.pkl"), "rb"))
nxt = pickle.load(open(os.path.join(OUT, "next_shot_gbdt.pkl"), "rb"))

ok = d[["p_mx", "o_mx", "land_mx"]].notna().all(1) & (d.cls != "serve")
F = traj_features(d[ok])
P = np.zeros((len(d), 6)); P[ok.values] = traj.predict_proba(F)

# 有姿勢＋軌跡模型的預測就用它（比只用軌跡準），沒有的拍才用軌跡模型
fp = os.path.join(OUT, f"fusion_pred_{mid}.csv")
model_name = {"zh": "軌跡模型", "en": "trajectory model"}
if os.path.exists(fp):
    fu = d[["set", "rally", "ball_round"]].merge(pd.read_csv(fp), on=["set", "rally", "ball_round"], how="left")
    has = fu[CLASSES].notna().all(1).values & ok.values
    P[has] = fu.loc[has, CLASSES].values
    model_name = {"zh": f"姿勢＋軌跡模型（{has.sum()} 拍）", "en": f"pose + trajectory model ({has.sum()} strokes)"}
ALL = CLASSES + ["serve"]
d["cls_i"] = d.cls.map({c: i for i, c in enumerate(ALL)})
g = d.groupby(["set", "rally"])
for k in (1, 2, 3): d[f"h{k}"] = g.cls_i.shift(k - 1)
okn = d[["p_mx", "o_mx", "land_mx"]].notna().all(1) & d.cls.notna()
Xn = pd.concat([traj_features(d[okn]).reset_index(drop=True),
                d.loc[okn, ["h1", "h2", "h3", "ball_round"]].reset_index(drop=True)], axis=1).fillna(-1)
Xn[["h1", "h2", "h3"]] = Xn[["h1", "h2", "h3"]].replace(-1, 7)
PN = np.zeros((len(d), 6)); PN[okn.values] = nxt.predict_proba(Xn)

def r2(v): return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 2)
names = {"A": mi.winner, "B": mi.loser}
rallies = []
for (s, r), gr in d.groupby(["set", "rally"]):
    strokes = []
    for i, row in gr.iterrows():
        if row.cls == "serve":
            pred, prob = "serve", {"serve": 1.0}
        elif ok[i]:
            prob = dict(zip(CLASSES, P[i].round(3).tolist())); pred = CLASSES[int(P[i].argmax())]
        else:
            pred, prob = None, {}
        top3 = [{"cls": CLASSES[j], "p": round(float(PN[i, j]), 3)} for j in np.argsort(-PN[i])[:3]] if okn[i] and not pd.isna(row.next_cls) else []
        strokes.append({
            "n": int(row.ball_round), "frame": int(row.frame_num), "t": round(row.frame_num / row.fps, 2),
            "hitter": row.player, "type_gt": row.cls if isinstance(row.cls, str) else None,
            "type_gt_raw": row.type, "type_pred": pred, "type_prob": prob,
            "hit": [r2(row.p_mx), r2(row.p_my)], "opp": [r2(row.o_mx), r2(row.o_my)],
            "land": [r2(row.land_mx), r2(row.land_my)],
            "next_pred": top3, "next_gt": row.next_cls if isinstance(row.next_cls, str) else None,
        })
    last = gr.iloc[-1]
    rallies.append({"id": len(rallies) + 1, "set": int(s), "rally": int(r),
                    "score": f"{int(last.roundscore_A)}-{int(last.roundscore_B)}",
                    "winner": last.getpoint_player if isinstance(last.getpoint_player, str) else None,
                    "start": round(gr.frame_num.min() / gr.fps.iloc[0] - 1.0, 2),
                    "end": round(gr.frame_num.max() / gr.fps.iloc[0] + 1.5, 2),
                    "strokes": strokes})
out = {"match": {"id": int(mid), "title": f"{mi.winner} vs {mi.loser}", "tournament": f"{mi.tournament} {mi['round']}",
                 "players": names, "fps": int(d.fps.iloc[0]), "video": f"../videos/{mid}.mp4",
                 "source": src, "model": model_name, "court": {"w": COURT_W_M, "l": COURT_L_M}},
       "classes": web_meta()[0], "results": web_meta()[1],
       "rallies": rallies}
write_match_js(out, mid, f"第 {mid} 場・{short_name(mi.winner)} vs {short_name(mi.loser)}（標註位置）",
               f"Match {mid} · {short_name(mi.winner)} vs {short_name(mi.loser)} (labelled positions)")
acc = np.mean([s["type_pred"] == s["type_gt"] for R in rallies for s in R["strokes"] if s["type_gt"] in CLASSES])
print(model_name["en"]); print("rallies", len(rallies), "strokes", sum(len(R["strokes"]) for R in rallies), "acc(non-serve)", round(acc, 3), "source", src)
