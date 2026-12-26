"""訓練雙打球種分類器。
python train.py          用訓練集訓練、用驗證集挑模型（不碰測試集）
python train.py --test   對挑好的模型做最後一次測試"""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from prepare import CLASSES, DATA, EVENTS, HERE, RESULTS, SEED, W

MODELS = HERE / "models"
K = len(CLASSES)
PLAYERS = [f"{n}_{a}" for n in ("hitter", "mate", "foe1", "foe2") for a in "xy"]
SHUTTLE = ["hit_x", "hit_y", "ret_x", "ret_y", "sec"]
INPUTS = {"只有球員位置": PLAYERS, "只有羽球": SHUTTLE, "球員＋羽球": PLAYERS + SHUTTLE}


def features(t, cols):
    x = t[cols].copy()
    if "hit_x" in cols:
        x["dist"] = np.hypot(t.ret_x - t.hit_x, t.ret_y - t.hit_y)
        x["speed"] = x.dist / t.sec
    if "hit_x" in cols and "hitter_x" in cols:
        x["reach_x"], x["reach_y"] = t.hit_x - t.hitter_x, t.hit_y - t.hitter_y
        for n in ("foe1", "foe2"):
            x[n + "_ret"] = np.hypot(t.ret_x - t[n + "_x"], t.ret_y - t[n + "_y"])
    return x.values.astype("float32")


def mirror(t):
    """左右鏡射的訓練資料（場地左右對稱，球種不變）。"""
    m = t.copy()
    for c in m.columns:
        if c.endswith("_x"):
            m[c] = W - m[c]
    return pd.concat([t, m], ignore_index=True)


def metrics(y, p):
    return {"accuracy": round(float(accuracy_score(y, p)), 4),
            "macro_f1": round(float(f1_score(y, p, average="macro", labels=range(K), zero_division=0)), 4),
            "n": len(y)}


class GBDT:
    def __init__(self, balanced):
        self.m = HistGradientBoostingClassifier(
            learning_rate=.08, max_iter=250, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1,
            early_stopping=False, class_weight="balanced" if balanced else None, random_state=SEED)

    def fit(self, x, y, xv, yv):
        self.m.fit(x, y)
        return self

    def predict_proba(self, x):
        return self.m.predict_proba(x)


class MLP:
    def fit(self, x, y, xv, yv):
        torch.manual_seed(SEED)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        self.net = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(128, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, K))
        opt = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-2)
        X, Y = torch.tensor((x - self.mu) / self.sd), torch.tensor(y)
        best, state = -1, None
        for _ in range(20):
            self.net.train()
            for i in torch.randperm(len(X)).split(512):
                opt.zero_grad()
                nn.functional.cross_entropy(self.net(X[i]), Y[i]).backward()
                opt.step()
            f = metrics(yv, self.predict_proba(xv).argmax(1))["macro_f1"]
            if f > best:
                best, state = f, {k: v.clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(state)
        return self

    @torch.no_grad()
    def predict_proba(self, x):
        self.net.eval()
        return self.net(torch.tensor((x - self.mu) / self.sd)).softmax(-1).numpy()


MAKERS = {"GBDT": lambda: GBDT(False), "GBDT（類別加權）": lambda: GBDT(True), "神經網路": MLP}


def train():
    t = pd.read_csv(DATA / "strokes.csv")
    tr, va = t[t.split == "train"], t[t.split == "val"]
    yv = va.label.values
    major = int(tr.label.mode()[0])
    rows = [{"input": "—", "model": "永遠猜最常見球種", **metrics(yv, np.full(len(va), major))}]
    big = mirror(tr)
    fitted = {}
    for iname, cols in INPUTS.items():
        x, xv = features(big, cols), features(va, cols)
        for mname, make in MAKERS.items():
            m = make().fit(x, big.label.values, xv, yv)
            fitted[iname, mname] = m
            rows.append({"input": iname, "model": mname, **metrics(yv, m.predict_proba(xv).argmax(1))})
            print(rows[-1], flush=True)
    v = pd.DataFrame(rows)
    v.to_csv(RESULTS / "validation.csv", index=False, encoding="utf-8")
    # 每種輸入各挑驗證集 Macro-F1 最高的模型；測試時不再更改
    chosen = {i: v[v.input == i].sort_values("macro_f1").iloc[-1].model for i in INPUTS}
    with open(MODELS / "doubles_position.pkl", "wb") as f:
        pickle.dump({"major": major, "models": {i: (m, fitted[i, m]) for i, m in chosen.items()}}, f)
    (RESULTS / "chosen.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=2), encoding="utf-8")
    print("挑選結果", chosen)
    # 訓練場數夠不夠：只看驗證集
    ids = np.random.default_rng(SEED).permutation(tr.match_id.unique())
    cols, name = INPUTS["球員＋羽球"], chosen["球員＋羽球"]
    curve = []
    for n in (3, 6, 12, 24, len(ids)):
        part = mirror(tr[tr.match_id.isin(ids[:n])])
        m = MAKERS[name]().fit(features(part, cols), part.label.values, features(va, cols), yv)
        curve.append({"train_matches": n, "strokes": len(part) // 2,
                      **metrics(yv, m.predict_proba(features(va, cols)).argmax(1))})
        print(curve[-1], flush=True)
    pd.DataFrame(curve).to_csv(RESULTS / "learning_curve.csv", index=False)


def test():
    t = pd.read_csv(DATA / "strokes.csv")
    te = t[t.split == "test"].reset_index(drop=True)
    y = te.label.values
    with open(MODELS / "doubles_position.pkl", "rb") as f:
        saved = pickle.load(f)
    out = {"永遠猜最常見球種": metrics(y, np.full(len(te), saved["major"]))}
    pred = {}
    ids = te.match_id.unique()
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([np.flatnonzero(te.match_id == m) for m in rng.choice(ids, len(ids))]) for _ in range(500)]
    for iname, (mname, m) in saved["models"].items():
        p = pred[iname] = m.predict_proba(features(te, INPUTS[iname])).argmax(1)
        boot = [f1_score(y[d], p[d], average="macro", labels=range(K), zero_division=0) for d in draws]
        out[iname] = {"model": mname, **metrics(y, p),
                      "macro_f1_95ci_by_match": np.percentile(boot, [2.5, 97.5]).round(4).tolist()}
    p = pred["球員＋羽球"]
    out["各項目（球員＋羽球）"] = {EVENTS[e]: metrics(y[te.event == e], p[te.event == e]) for e in sorted(te.event.unique())}
    out["各場（球員＋羽球）"] = {int(m): metrics(y[te.match_id == m], p[te.match_id == m]) for m in ids}
    rep = classification_report(y, p, target_names=CLASSES, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(RESULTS / "test_by_class.csv", encoding="utf-8")
    pd.DataFrame(confusion_matrix(y, p), index=CLASSES, columns=CLASSES).to_csv(RESULTS / "test_confusion.csv", encoding="utf-8")
    (RESULTS / "test_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print(pd.read_csv(RESULTS / "test_by_class.csv").to_string())
    print(pd.read_csv(RESULTS / "test_confusion.csv").to_string())


if __name__ == "__main__":
    # 讓 pickle 記住的是模組名稱，之後其他程式也能載入
    import train as T
    T.test() if "--test" in sys.argv else T.train()
