"""估計影片與 ShuttleSet 標註的幀差：用另一場訓練的手腕偵測器找候選擊球，和標註擊球的時間差取眾數。"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")); os.chdir(os.path.dirname(os.path.abspath(__file__)))
from common import *
import hitdet
from sklearn.ensemble import HistGradientBoostingClassifier
st = pd.read_csv(os.path.join(OUT, "strokes.csv")); m, Hs = load_matches()
PF = os.path.join(ROOT, "colab_results", "results", "pose_full")
def load(mid, off):
    z = np.load(f"{PF}/{mid}.npz"); T = hitdet.player_tracks(z, Hs[mid])
    gt = st[st.match_id == mid].copy(); gt["vf"] = (gt.frame_num + off).astype(int); gt["side"] = np.where(gt.p_my < COURT_L_M / 2, 0, 1)
    return T, gt, float(z["fps"]) if float(z["fps"]) > 0 else 25.0
def train(mids):
    X, Y = [], []
    for mid in mids:
        T, gt, _ = load(mid, KNOWN[mid]); bb = np.r_[T["BOTH"], T["BOTH"]]
        X.append(hitdet.features(T)[bb]); Y.append(hitdet.labels(T, gt)[bb])
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=0).fit(np.vstack(X), np.concatenate(Y))
def estimate(clf, mid):
    T, gt, fps = load(mid, 0); X = hitdet.features(T); bb = np.r_[T["BOTH"], T["BOTH"]]
    P = np.zeros(len(X)); P[bb] = clf.predict_proba(X[bb])[:, 1]
    cand = np.array([h[0] for r in hitdet.detect(T, P, fps, 0.4, 2.5, 3) for h in r])
    lab = gt.frame_num.values.astype(int)
    d = (cand[None, :] - lab[:, None]).ravel(); d = d[np.abs(d) < 200000]
    h = np.bincount(((d + 200000) // 4).astype(int)); k = int(np.argmax(h))
    best = k * 4 - 200000 + 2
    # 細調：在 ±8 幀內找讓標註最常對到候選的值
    sc = [(np.sum(np.min(np.abs(cand[None, :] - (lab + o)[:, None]), 1) <= 6), o) for o in range(best - 8, best + 9)]
    s, o = max(sc); return o, int(s), len(lab), int(h[k])
KNOWN = {9: 12000, 31: 0}
if __name__ == "__main__":
    targets = [int(x) for x in sys.argv[1:]] or [9, 31]
    out = {}
    for mid in targets:
        src = [k for k in KNOWN if k != mid] if mid in KNOWN else list(KNOWN)
        o, s, n, peak = estimate(train(src), mid); out[mid] = o
        print(f"match {mid}: offset {o} frames (labels matched {s}/{n}, histogram peak {peak}); known {KNOWN.get(mid)}")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "offsets.json"), "w"))
