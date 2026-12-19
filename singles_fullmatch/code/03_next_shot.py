"""實驗 B：next-shot 預測。已知 rally 到目前這一拍（球種＋位置），預測對手下一拍會打什麼，報 top-1 / top-3。"""
import json, os, pickle, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from common import *
from feats import traj_features

df = pd.read_csv(os.path.join(OUT, "strokes.csv"))
ALL = CLASSES + ["serve"]
df["cls_i"] = df.cls.map({c: i for i, c in enumerate(ALL)})
g = df.groupby(["match_id", "set", "rally"])
for k in (1, 2, 3):
    df[f"h{k}"] = g.cls_i.shift(k - 1)      # h1 = 這一拍, h2 = 前一拍, h3 = 前兩拍
df = df[df.next_cls.isin(CLASSES) & df.cls.notna()].dropna(subset=["p_mx", "o_mx", "land_mx"]).copy()
F = traj_features(df)
X = pd.concat([F.reset_index(drop=True),
               df[["h1", "h2", "h3", "ball_round"]].reset_index(drop=True)], axis=1).fillna(-1)
y = df.next_cls.map({c: i for i, c in enumerate(CLASSES)}).values
tr, te = (df.split == "train").values, (df.split == "test").values

def topk(P, y, k): return float(np.mean([y[i] in np.argsort(-P[i])[:k] for i in range(len(y))]))
res = {}
# baseline 1：最常見的球
prior = np.bincount(y[tr], minlength=6) / tr.sum()
P0 = np.tile(prior, (te.sum(), 1))
# baseline 2：Markov（只看這一拍球種）
M = np.ones((len(ALL), 6))
for a, b in zip(df.h1[tr].astype(int), y[tr]): M[a, b] += 1
M /= M.sum(1, keepdims=True)
P1 = M[df.h1[te].astype(int).values]
# 模型：球種歷史 + 落點/位置
cat = [X.columns.get_loc(c) for c in ["h1", "h2", "h3"]]
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, categorical_features=cat, random_state=0)
Xc = X.copy(); Xc[["h1","h2","h3"]] = Xc[["h1","h2","h3"]].replace(-1, 7)
gb.fit(Xc[tr], y[tr]); P2 = gb.predict_proba(Xc[te])
for name, P in [("most_frequent", P0), ("markov_last_shot", P1), ("gbdt_history+position", P2)]:
    res[name] = {"top1": topk(P, y[te], 1), "top3": topk(P, y[te], 3),
                 "macro_f1": f1_score(y[te], P.argmax(1), average="macro")}
    print(f"{name:24s} top1={res[name]['top1']:.3f} top3={res[name]['top3']:.3f} macroF1={res[name]['macro_f1']:.3f}")
json.dump(res, open(os.path.join(OUT, "exp_next_shot.json"), "w"), indent=1)
pickle.dump(gb, open(os.path.join(OUT, "next_shot_gbdt.pkl"), "wb"))
print("n_test", te.sum())
