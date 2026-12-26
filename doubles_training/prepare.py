"""整理 DShuttleNet：清理、統一座標、按場次切分。用法：python prepare.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RAW, DATA, RESULTS = HERE / "data/raw", HERE / "data", HERE / "results"
SEED = 13
W, L = 6.1, 13.4  # 場地寬、長（公尺）；原始座標單位是 0.1 公尺
# 與專案原本的六類相同；發球固定是每回合第一拍，用規則判斷
CLASSES = ["網前球", "高遠／挑球", "平抽／推撲", "殺球", "切球"]
MAP = {"net shot": 0, "lift": 1, "clear": 1, "drive": 2, "push": 2, "smash": 3, "drop": 4}
EVENTS = {1: "男雙", 2: "女雙", 3: "混雙"}


def on_court(x, y):
    return (x > -1) & (x < W + 1) & (y > -1.5) & (y < L + 1.5)


def load():
    read = lambda n: pd.read_csv(RAW / f"{n}.csv", low_memory=False)
    s = (read("shot")
         .merge(read("rally")[["rally_id", "set_id"]], on="rally_id")
         .merge(read("set")[["set_id", "match_id"]], on="set_id")
         .merge(read("match")[["match_id", "event"]], on="match_id"))
    return s.sort_values(["match_id", "rally_id", "shot_num"], kind="stable").reset_index(drop=True)


def build(s):
    who = s[list("ABCD")].values == s.player.values[:, None]
    hitter = who.argmax(1)
    px = s[[f"player_{k}_x" for k in "ABCD"]].values / 10
    py = s[[f"player_{k}_y" for k in "ABCD"]].values / 10
    hit = s[["hit_x", "hit_y"]].values / 10
    ret = s[["return_x", "return_y"]].values / 10
    sec = (s.end_frame_num - s.start_frame_num).values / 30
    log, keep = {"原始拍數": len(s)}, np.ones(len(s), bool)

    def drop(name, bad):
        nonlocal keep
        log[name] = int((keep & bad).sum())
        keep &= ~bad

    drop("第一拍（發球，用規則判斷）", s.shot_num.values == 1)
    drop("沒有球種標註", s.ball_type.isna().values)
    drop("球種不在五類內", ~s.ball_type.isin(MAP).values)
    drop("找不到擊球者", ~who.any(1))
    drop("球員座標異常", ~on_court(px, py).all(1))
    drop("擊球或落點座標異常", ~(on_court(*hit.T) & on_court(*ret.T)))
    drop("時間異常", (sec <= 0) | (sec > 5))
    log["可用拍數"] = int(keep.sum())

    s, hitter, px, py, hit, ret, sec = (a[keep] for a in (s, hitter, px, py, hit, ret, sec))
    r = np.arange(len(s))
    mate = np.array([1, 0, 3, 2])[hitter]
    foes = np.array([[2, 3], [2, 3], [0, 1], [0, 1]])[hitter]
    pts = np.stack([np.stack([px[r, j], py[r, j]], 1) for j in (hitter, mate, foes[:, 0], foes[:, 1])]
                   + [hit, ret], 1)
    # 轉成「擊球者在近端」：遠端擊球時整個場地旋轉 180 度
    far = pts[:, 0, 1] < L / 2
    pts[far] = [W, L] - pts[far]
    # 兩位對手沒有固定順序，統一把靠網的放前面
    swap = pts[:, 2, 1] < pts[:, 3, 1]
    pts[swap] = pts[swap][:, [0, 1, 3, 2, 4, 5]]
    cols = [f"{n}_{a}" for n in ("hitter", "mate", "foe1", "foe2", "hit", "ret") for a in "xy"]
    t = pd.DataFrame(pts.reshape(len(s), -1), columns=cols)
    t["sec"] = sec
    t["label"] = s.ball_type.map(MAP).values.astype(int)
    for c in ("match_id", "rally_id", "shot_num", "event"):
        t[c] = s[c].values
    return t, log


def split(s):
    """按場次切分，每個項目（男雙／女雙／混雙）各自抽。"""
    rng = np.random.default_rng(SEED)
    out = {"train": [], "val": [], "test": []}
    for event, (nval, ntest) in {1: (4, 4), 2: (4, 4), 3: (1, 2)}.items():
        ids = rng.permutation(np.sort(s[s.event == event].match_id.unique())).tolist()
        out["test"] += ids[:ntest]
        out["val"] += ids[ntest:ntest + nval]
        out["train"] += ids[ntest + nval:]
    return {k: sorted(int(i) for i in v) for k, v in out.items()}


if __name__ == "__main__":
    s = load()
    t, log = build(s)
    parts = split(s)
    owner = {m: k for k, ids in parts.items() for m in ids}
    assert len(owner) == sum(map(len, parts.values())) == s.match_id.nunique()  # 沒有重複場次
    t["split"] = t.match_id.map(owner)
    assert t.notna().all().all()
    t.to_csv(DATA / "strokes.csv", index=False)
    info = {"matches": parts, "strokes": t.split.value_counts().to_dict(), "cleaning": log,
            "classes": CLASSES}
    (RESULTS / "split.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))
    print(pd.crosstab(t.split, t.label.map(dict(enumerate(CLASSES)))))
    print(pd.crosstab(t.split, t.event.map(EVENTS)))
