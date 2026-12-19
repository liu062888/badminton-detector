"""把擊球偵測器訓練成「一個可以拿去用在任何轉播比賽」的模型。
用所有「有整場姿勢 + 有標註」的比賽訓練（目前是第 9 場），存成 outputs/hit_detector.pkl。
門檻等參數沿用 06_demo_pipeline.py 在第 9 場第 1 局挑出來的值。
用法：python 08_train_hit_detector.py"""
import glob, json, os, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from common import *
import hitdet

st = pd.read_csv(os.path.join(OUT, "strokes.csv"))
m, Hs = load_matches()
X, Y, used = [], [], []
for p in sorted(glob.glob(os.path.join(ROOT, "colab_results", "results", "pose_full", "*.npz"))):
    mid = int(os.path.basename(p)[:-4])
    gt = st[st.match_id == mid].copy()
    if gt.empty: continue
    gt["vf"] = (gt.frame_num + FRAME_OFFSET.get(mid, 0)).astype(int); gt["side"] = np.where(gt.p_my < COURT_L_M / 2, 0, 1)
    T = hitdet.player_tracks(np.load(p), Hs[mid])
    bb = np.r_[T["BOTH"], T["BOTH"]]
    X.append(hitdet.features(T)[bb]); Y.append(hitdet.labels(T, gt)[bb]); used.append(mid)
    print("match", mid, "frames", int(bb.sum()), "positives", int(Y[-1].sum()))
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(np.vstack(X), np.concatenate(Y))
ev = os.path.join(OUT, "pipeline_eval_9.json")
params = json.load(open(ev))["params"] if os.path.exists(ev) else {"thr": 0.4, "gap_s": 2.5, "min_hits": 3}
pickle.dump({"clf": clf, "params": params, "trained_on": used}, open(os.path.join(OUT, "hit_detector.pkl"), "wb"))
print("saved outputs/hit_detector.pkl  trained on", used, "params", params)
