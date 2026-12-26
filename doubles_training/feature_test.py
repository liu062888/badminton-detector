"""雙打特徵交叉測試（放在 doubles_training/ 裡執行：python feature_test.py）。

和 train.py 同一份資料、同一個切分（39 訓練 / 9 驗證 / 10 測試），模型用 chosen.json 裡「球員＋羽球」挑好的那個。
比較四種輸入：
  A 原本                      球員位置 + 擊球點 + 落點(ret) + 時間
  B 拿掉落點                  不用 ret_x / ret_y（以及由它算出的距離、速度、對手到落點距離）→ 可以即時判斷
  C 原本 + 單打的位置特徵      加上 擊球者離網距離、落點過網多深、斜線/直線程度、左右位移
  D 拿掉落點 + 單打的位置特徵
驗證集和測試集都報；測試集一樣只看一次。結果寫到 results/feature_test.json。
"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
import train as T
from prepare import DATA, RESULTS, SEED, W, L

NET = L / 2
BASE = T.PLAYERS + ["hit_x", "hit_y", "sec"]
RET = ["ret_x", "ret_y"]


def feats(t, use_ret, singles_extra):
    cols = BASE + (RET if use_ret else [])
    x = t[cols].copy()
    x["reach_x"], x["reach_y"] = t.hit_x - t.hitter_x, t.hit_y - t.hitter_y
    if use_ret:
        x["dist"] = np.hypot(t.ret_x - t.hit_x, t.ret_y - t.hit_y)
        x["speed"] = x.dist / t.sec
        for n in ("foe1", "foe2"):
            x[n + "_ret"] = np.hypot(t.ret_x - t[n + "_x"], t.ret_y - t[n + "_y"])
    if singles_extra:                                   # 單打 feats.py 裡有、雙打原本沒有的
        x["hit_to_net"] = np.abs(t.hit_y - NET)
        x["hitter_to_net"] = np.abs(t.hitter_y - NET)
        if use_ret:
            x["land_past_net"] = np.abs(t.ret_y - NET)
            x["dx"] = t.ret_x - t.hit_x
            x["cross"] = np.abs(t.ret_x - t.hit_x)
    return x.values.astype("float32")


def main():
    t = pd.read_csv(DATA / "strokes.csv")
    tr, va, te = t[t.split == "train"], t[t.split == "val"], t[t.split == "test"].reset_index(drop=True)
    big = T.mirror(tr)
    name = json.loads((RESULTS / "chosen.json").read_text(encoding="utf-8"))["球員＋羽球"]
    ids = te.match_id.unique(); rng = np.random.default_rng(SEED)
    draws = [np.concatenate([np.flatnonzero(te.match_id == m) for m in rng.choice(ids, len(ids))]) for _ in range(500)]
    out = {"model": name}
    for key, use_ret, extra in [("A 原本", 1, 0), ("B 拿掉落點", 0, 0), ("C 原本＋單打位置特徵", 1, 1), ("D 拿掉落點＋單打位置特徵", 0, 1)]:
        m = T.MAKERS[name]().fit(feats(big, use_ret, extra), big.label.values, feats(va, use_ret, extra), va.label.values)
        pv = m.predict_proba(feats(va, use_ret, extra)).argmax(1)
        pt = m.predict_proba(feats(te, use_ret, extra)).argmax(1)
        boot = [f1_score(te.label.values[d], pt[d], average="macro", labels=range(T.K), zero_division=0) for d in draws]
        out[key] = {"val": T.metrics(va.label.values, pv), "test": T.metrics(te.label.values, pt),
                    "test_macro_f1_95ci_by_match": np.percentile(boot, [2.5, 97.5]).round(4).tolist()}
        print(key, out[key], flush=True)
    (__import__("pathlib").Path(__file__).resolve().parent / "feature_test.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
