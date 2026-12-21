"""同一批雙打測試比賽上，比較單打訓練、雙打訓練、單打訓練後再用雙打微調。
python compare.py          訓練，只看驗證集
python compare.py --test   對存好的模型做測試"""
import json, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import f1_score
from torch import nn
from prepare import DATA, EVENTS, L, RESULTS, SEED, W, on_court
from train import K, MODELS, metrics, mirror

SHUTTLESET = DATA / "shuttleset"
SEEDS = (13, 14, 15)
TYPES = {"放小球": 0, "擋小球": 0, "勾球": 0, "挑球": 1, "防守回挑": 1, "長球": 1, "推球": 2, "撲球": 2, "平球": 2,
         "小平球": 2, "後場抽平球": 2, "防守回抽": 2, "殺球": 3, "點扣": 3, "切球": 4, "過度切球": 4}
COLS = ["hitter_x", "hitter_y", "foe_x", "foe_y", "hit_x", "hit_y", "ret_x", "ret_y", "sec"]


def singles():
    """ShuttleSet 轉成和雙打相同的欄位與座標（公尺、擊球者在近端）。"""
    H = {r.id: np.array(json.loads(r.homography_matrix)) for r in pd.read_csv(SHUTTLESET / "homography.csv").itertuples()}
    parts = []
    for r in pd.read_csv(SHUTTLESET / "match.csv").itertuples():
        for f in sorted((SHUTTLESET / r.video.strip()).glob("set*.csv")):
            d = pd.read_csv(f).sort_values(["rally", "ball_round"], kind="stable")
            fps = round((d.frame_num / pd.to_timedelta(d.time).dt.total_seconds()).median())
            d["sec"] = (d.groupby("rally").frame_num.shift(-1) - d.frame_num) / fps
            o = pd.DataFrame({"match_id": r.id, "sec": d.sec, "label": d.type.map(TYPES), "ball_round": d.ball_round})
            for src, dst in (("player_location", "hitter"), ("opponent_location", "foe"), ("hit", "hit"), ("landing", "ret")):
                q = H[r.id] @ np.stack([d[src + "_x"], d[src + "_y"], np.ones(len(d))])
                o[dst + "_x"], o[dst + "_y"] = (q[0] / q[2] - 25) * W / 300, (q[1] / q[2] - 150) * L / 660
            parts.append(o)
    t = pd.concat(parts, ignore_index=True)
    n = len(t)
    t = t[(t.ball_round > 1) & t.label.notna() & (t.sec > 0) & (t.sec <= 5)]
    for p in ("hitter", "foe", "hit", "ret"):
        t = t[on_court(t[p + "_x"], t[p + "_y"])]
    t = t.reset_index(drop=True)
    far = t.hitter_y < L / 2
    for c in COLS[:-1]:
        t.loc[far, c] = (W if c.endswith("x") else L) - t.loc[far, c]
    t["label"] = t.label.astype(int)
    ids = np.random.default_rng(SEED).permutation(t.match_id.unique())
    t["split"] = t.match_id.map({m: "test" if i < 8 else "val" if i < 14 else "train" for i, m in enumerate(ids)})
    print("單打", n, "→", len(t), t.split.value_counts().to_dict())
    return t


def doubles():
    t = pd.read_csv(DATA / "strokes.csv")
    d = [np.hypot(t.ret_x - t[f + "_x"], t.ret_y - t[f + "_y"]) for f in ("foe1", "foe2")]
    first = d[0] <= d[1]  # 單打只有一位對手，雙打取離落點最近的那位
    for a in "xy":
        t["foe_" + a] = np.where(first, t["foe1_" + a], t["foe2_" + a])
    return t


def features(t):
    x = t[COLS].copy()
    x["dist"] = np.hypot(t.ret_x - t.hit_x, t.ret_y - t.hit_y)
    x["speed"] = x.dist / t.sec
    x["reach_x"], x["reach_y"] = t.hit_x - t.hitter_x, t.hit_y - t.hitter_y
    x["foe_ret"] = np.hypot(t.ret_x - t.foe_x, t.ret_y - t.foe_y)
    return x.values.astype("float32")


def make_net(dim):
    return nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Dropout(.1), nn.Linear(128, 128), nn.GELU(),
                         nn.Dropout(.1), nn.Linear(128, K))


@torch.no_grad()
def predict(m, x):
    net = make_net(x.shape[1])
    net.load_state_dict(m["state"])
    return net.eval()(torch.tensor((x - m["mu"].numpy()) / m["sd"].numpy())).argmax(1).numpy()


def fit(tr, va, seed, start=None):
    torch.manual_seed(seed)
    big = mirror(tr)
    x, xv = features(big), features(va)
    mu, sd = (start["mu"].numpy(), start["sd"].numpy()) if start else (x.mean(0), x.std(0) + 1e-6)
    net = make_net(x.shape[1])
    if start:
        net.load_state_dict(start["state"])
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4 if start else 2e-3, weight_decay=1e-2)
    X, Y = torch.tensor((x - mu) / sd), torch.tensor(big.label.values)
    best = {"val": -1}
    epochs = max(12, min(60, 1500 * 512 // len(X)))  # 資料少時多跑幾輪
    for _ in range(epochs):
        net.train()
        for i in torch.randperm(len(X)).split(512):
            opt.zero_grad()
            nn.functional.cross_entropy(net(X[i]), Y[i]).backward()
            opt.step()
        m = {"state": {k: v.clone() for k, v in net.state_dict().items()}, "mu": torch.tensor(mu), "sd": torch.tensor(sd)}
        f = metrics(va.label.values, predict(m, xv))["macro_f1"]
        if f > best["val"]:
            best = {**m, "val": f}
    return best


def run_seed(seed, s, d):
    part = lambda t, k: t[t.split == k]
    st, sv, dt, dv = part(s, "train"), part(s, "val"), part(d, "train"), part(d, "val")
    ids = np.random.default_rng(seed).permutation(dt.match_id.unique())
    same = dt[dt.match_id.isin(ids[:np.searchsorted(np.cumsum([(dt.match_id == i).sum() for i in ids]), len(st)) + 1])]
    few = dt[dt.match_id.isin(ids[:3])]
    out = {"只用單打訓練": fit(st, sv, seed)}  # 用單打驗證集挑，全程沒看過雙打
    base = out["只用單打訓練"]
    out["只用雙打訓練（拍數和單打相近）"] = fit(same, dv, seed)
    out["只用雙打訓練（全部 39 場）"] = fit(dt, dv, seed)
    out["單打訓練＋雙打微調（全部 39 場）"] = fit(dt, dv, seed, base)
    out["只用雙打訓練（只有 3 場）"] = fit(few, dv, seed)
    out["單打訓練＋雙打微調（只有 3 場）"] = fit(few, dv, seed, base)
    print(seed, {k: v["val"] for k, v in out.items()}, "拍數", len(st), len(same), len(dt), len(few), flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    s, d = singles(), doubles()
    path = MODELS / "compare.pt"
    if "--test" not in sys.argv:
        print(pd.concat({"單打": s[s.split == "train"][COLS].describe().loc[["mean", "std"]].round(2),
                         "雙打": d[d.split == "train"][COLS].describe().loc[["mean", "std"]].round(2)}).to_string())
        # 亂數種子是全域的，所以依序跑，結果才能重現
        torch.save({seed: run_seed(seed, s, d) for seed in SEEDS}, path)
        sys.exit()
    runs = torch.load(path, weights_only=True)
    te, ts = d[d.split == "test"].reset_index(drop=True), s[s.split == "test"]
    y, x = te.label.values, features(te)
    ids, rng = te.match_id.unique(), np.random.default_rng(SEED)
    draws = [np.concatenate([np.flatnonzero(te.match_id == m) for m in rng.choice(ids, len(ids))]) for _ in range(300)]
    f1 = lambda a, b: f1_score(a, b, average="macro", labels=range(K), zero_division=0)
    pred = {k: [predict(runs[q][k], x) for q in SEEDS] for k in runs[SEEDS[0]]}
    boot = {k: np.array([np.mean([f1(y[i], p[i]) for p in ps]) for i in draws]) for k, ps in pred.items()}
    mean = lambda ms: {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ("accuracy", "macro_f1")}
    out = {"n": len(y), "seeds": SEEDS, "雙打測試": {}, "和只用單打訓練的差距（Macro-F1）": {}}
    for k, ps in pred.items():
        out["雙打測試"][k] = {**mean([metrics(y, p) for p in ps]),
                          "macro_f1_95ci_by_match": np.percentile(boot[k], [2.5, 97.5]).round(4).tolist(),
                          "macro_f1_by_event": {EVENTS[e]: mean([metrics(y[te.event == e], p[te.event == e]) for p in ps])["macro_f1"] for e in EVENTS},
                          "f1_by_class": np.mean([f1_score(y, p, average=None, labels=range(K)) for p in ps], 0).round(3).tolist()}
        if k != "只用單打訓練":
            g = boot[k] - boot["只用單打訓練"]
            out["和只用單打訓練的差距（Macro-F1）"][k] = {"mean": round(out["雙打測試"][k]["macro_f1"] - out["雙打測試"]["只用單打訓練"]["macro_f1"], 4),
                                              "95ci": np.percentile(g, [2.5, 97.5]).round(4).tolist()}
    out["參考：單打模型在單打測試（8 場）"] = {**mean([metrics(ts.label.values, predict(runs[q]["只用單打訓練"], features(ts))) for q in SEEDS]), "n": len(ts)}
    (RESULTS / "compare_singles_doubles.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
