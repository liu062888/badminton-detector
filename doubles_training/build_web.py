"""產生雙打網站資料（一場訓練、一場測試），並訓練下一拍預測。用法：python build_web.py"""
import json, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from prepare import CLASSES, DATA, HERE, L, RAW, RESULTS, SEED, W, build, load, on_court
from train import GBDT, INPUTS, K, MODELS, PLAYERS, features, metrics, mirror

# YouTube 是 BWF 官方頻道的同一場比賽；標註幀 / 30 = 影片秒數
SITE = {23: {"role": "訓練比賽", "yt": "U-2bJCtZ4ek", "title": "VICTOR China Open 2023 男雙決賽"},
        21: {"role": "測試比賽", "yt": "PWBJKfwCtnc", "title": "VICTOR China Open 2023 男雙四強"}}
COLS = INPUTS["球員＋羽球"]
KEY = ["match_id", "rally_id", "shot_num"]
NEXT = PLAYERS + ["hit_x", "hit_y"]


def next_table(t, types):
    """每一拍當下知道的事：這拍與前兩拍球種、站位、擊球位置；答案是下一拍球種。"""
    q = t[KEY + ["split", "label"] + NEXT].copy()
    q["c0"] = types
    prev = q[KEY + ["c0"]]
    for n in (1, 2):
        q = q.merge(prev.assign(shot_num=prev.shot_num + n).rename(columns={"c0": f"c{n}"}), on=KEY, how="left")
        q[f"c{n}"] = q[f"c{n}"].fillna(-1)
    return q.merge(t[KEY + ["label"]].assign(shot_num=t.shot_num - 1).rename(columns={"label": "next"}), on=KEY, how="left")


def next_x(q):
    return np.concatenate([(q[f"c{n}"].values[:, None] == np.arange(K)).astype("float32") for n in range(3)]
                          + [q[NEXT].values.astype("float32")], 1)


def fit_next(q):
    q = mirror(q[q.next.notna()])
    return HistGradientBoostingClassifier(learning_rate=.06, max_iter=150, min_samples_leaf=60, l2_regularization=1,
                                          early_stopping=False, random_state=SEED).fit(next_x(q), q.next.astype(int))


def top(y, p):
    o = np.argsort(-p, 1)
    return {"top1": round(float((o[:, 0] == y).mean()), 4), "top3": round(float((o[:, :3] == y[:, None]).any(1).mean()), 4), "n": len(y)}


if __name__ == "__main__":
    raw = load()
    t = pd.read_csv(DATA / "strokes.csv")
    saved = pickle.load(open(MODELS / "doubles_position.pkl", "rb"))["models"]["球員＋羽球"][1]
    tr, te = t[t.split == "train"], t[t.split == "test"]

    # 下一拍預測：設定固定，只用訓練場次；在測試場次評估
    q = next_table(t, t.label.values)
    nxt = fit_next(q[q.split == "train"])
    qt = q[(q.split == "test") & q.next.notna()]
    y = qt.next.values.astype(int)
    freq = np.tile(np.bincount(q[(q.split == "train") & q.next.notna()].next.astype(int), minlength=K) / 1.0, (len(y), 1))
    qp = next_table(te, saved.predict_proba(features(te, COLS)).argmax(1))
    qp = qp[qp.next.notna()]
    scores = {"最常見球種": top(y, freq), "前三拍＋站位（球種用標註）": top(y, nxt.predict_proba(next_x(qt))),
              "前三拍＋站位（球種用模型判斷）": top(qp.next.values.astype(int), nxt.predict_proba(next_x(qp)))}
    (RESULTS / "next_shot.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(scores, ensure_ascii=False, indent=1))

    rally, sets = (pd.read_csv(RAW / f"{n}.csv") for n in ("rally", "set"))
    info = pd.read_csv(RAW / "match.csv").set_index("match_id")
    names = pd.read_csv(RAW / "player.csv").set_index("player_id")
    index = []
    for mid, site in SITE.items():
        s = raw[raw.match_id == mid].copy()
        if (tr.match_id == mid).any():  # 訓練比賽：用沒看過這場的模型預測
            rest = mirror(tr[tr.match_id != mid])
            clf = GBDT(False).fit(features(rest, COLS), rest.label.values, None, None)
            nx = fit_next(q[(q.split == "train") & (q.match_id != mid)])
        else:
            clf, nx = saved, nxt
        # 沒有球種標註的拍也要能預測，先填一個值讓它通過清理，答案仍以原始標註為準
        f, _ = build(s.assign(ball_type=s.ball_type.fillna("drive")))
        f["split"] = "x"
        prob = clf.predict_proba(features(f, COLS))
        nprob = nx.predict_proba(next_x(next_table(f, prob.argmax(1))))
        found = {(r, n): i for i, (r, n) in enumerate(zip(f.rally_id, f.shot_num))}

        M = info.loc[mid]
        ids = dict(zip("ABCD", M[["win_A", "win_B", "lose_C", "lose_D"]].astype(int)))
        T = np.array([[(339 - 27) / W, 0, 27], [0, (784 - 100) / L, 100], [0, 0, 1]])
        px = np.linalg.inv(np.array(json.loads(M.homography_matrix))) @ T  # 公尺 → 1280×720 畫面
        # 標註的 y 從畫面下方往上算；網站的 y=0 是畫面上方（遠端），所以要翻轉
        point = lambda a, b: [round(a / 10, 2), round(L - b / 10, 2)] if on_court(a / 10, b / 10) else None
        rallies, good, total = [], 0, 0
        rs = rally.merge(sets, on="set_id").query("match_id == @mid").sort_values(["set_num", "rally_num"])
        for r in rs.itertuples():
            shots = []
            for x in s[s.rally_id == r.rally_id].itertuples():
                who = next((k for k, v in ids.items() if v == x.player), None)
                if who is None:
                    continue
                e = {"t": round(x.start_frame_num / 30, 3), "who": who,
                     "p": [point(getattr(x, f"player_{k}_x"), getattr(x, f"player_{k}_y")) for k in "ABCD"],
                     "land": point(x.return_x, x.return_y)}
                i = found.get((x.rally_id, x.shot_num))
                if x.shot_num == 1:
                    e["serve"] = 1
                elif i is not None:
                    e["prob"], e["next"] = prob[i].round(3).tolist(), nprob[i].round(3).tolist()
                    if isinstance(x.ball_type, str):
                        e["gt"] = int(f.label[i])
                        total += 1
                        good += int(prob[i].argmax() == e["gt"])
                shots.append(e)
            if shots:
                rallies.append({"id": int(r.rally_id), "set": int(r.set_num), "rally": int(r.rally_num),
                                "score": f"{int(r.current_win_score)}-{int(r.current_lose_score)}",
                                "t0": round(shots[0]["t"] - .8, 3), "t1": round(r.end_frame / 30 + .8, 3), "shots": shots})
        out = {"id": mid, **site, "date": M.date, "names": {k: names.last_name[v] for k, v in ids.items()},
               "px_from_m": (px / px[2, 2]).round(8).tolist(), "accuracy": round(good / total, 6), "scored": total,
               "classes": CLASSES, "rallies": rallies}
        (HERE / f"web/matches/{mid}.js").write_text("window.MATCH_DATA = " + json.dumps(out, ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
        index.append({"key": str(mid), "role": site["role"]})
        print(mid, site["role"], out["names"], "回合", len(rallies), "拍", sum(len(r["shots"]) for r in rallies), "準確率", out["accuracy"], total)
    res = {n: json.loads((RESULTS / f"{n}.json").read_text(encoding="utf-8")) for n in ("test_metrics", "compare_singles_doubles", "next_shot")}
    (HERE / "web/matches/index.js").write_text("window.MATCH_LIST = " + json.dumps(index, ensure_ascii=False) + ";\nwindow.RESULTS = " + json.dumps(res, ensure_ascii=False) + ";\n", encoding="utf-8")
