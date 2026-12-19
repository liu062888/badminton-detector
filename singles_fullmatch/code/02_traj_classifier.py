"""實驗 A：只用軌跡/位置特徵分類 6 種球（全部 44 場，不需要影片）。"""
import json, os, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from common import *
from feats import traj_features

df = pd.read_csv(os.path.join(OUT, "strokes.csv"))
df = df[df.cls.isin(CLASSES)].dropna(subset=["p_mx", "o_mx", "land_mx"])
X = traj_features(df); y = df.cls.map({c: i for i, c in enumerate(CLASSES)}).values
tr, te = (df.split == "train").values, (df.split == "test").values
print("train", tr.sum(), "test", te.sum())

models = {
    "majority": None,
    "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
    "random_forest": RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=0),
    "hist_gbdt": HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, class_weight="balanced", random_state=0),
}
res = {}
for name, mdl in models.items():
    if mdl is None:
        pred = np.full(te.sum(), np.bincount(y[tr]).argmax())
    else:
        mdl.fit(X[tr], y[tr]); pred = mdl.predict(X[te])
    res[name] = {"acc": accuracy_score(y[te], pred), "macro_f1": f1_score(y[te], pred, average="macro"),
                 "per_class_f1": dict(zip(CLASSES, f1_score(y[te], pred, average=None).round(3).tolist())),
                 "cm": confusion_matrix(y[te], pred).tolist()}
    print(f"{name:14s} acc={res[name]['acc']:.3f} macroF1={res[name]['macro_f1']:.3f}", res[name]["per_class_f1"])
gb = models["hist_gbdt"]
json.dump(res, open(os.path.join(OUT, "exp_traj_only.json"), "w"), indent=1)
import pickle; pickle.dump(gb, open(os.path.join(OUT, "traj_gbdt.pkl"), "wb"))
