"""把 ShuttleSet 44 場的 CSV 合成一張 strokes 表，加上：併類球種、公尺座標、飛行時間、train/test。"""
import glob, os
import numpy as np, pandas as pd
from common import *

m, H = load_matches()
rows = []
for r in m.itertuples():
    for f in sorted(glob.glob(os.path.join(DATA, r.video.strip(), "set*.csv"))) or sorted(glob.glob(os.path.join(DATA, r.video, "set*.csv"))):
        d = pd.read_csv(f)
        d["match_id"] = r.id; d["set"] = int(os.path.basename(f)[3])
        d["sec"] = pd.to_timedelta(d.time).dt.total_seconds()
        rows.append(d)
df = pd.concat(rows, ignore_index=True)
df["fps"] = (df.frame_num / df.sec).round().astype(int)
df["cls"] = df["type"].map(CLASS_MAP)           # 未知球種 -> NaN
df = df.sort_values(["match_id", "set", "rally", "ball_round"]).reset_index(drop=True)

# 公尺座標（每場有自己的 homography）
for a, b in [("player_location", "p"), ("opponent_location", "o"), ("landing", "land")]:
    mx = np.full(len(df), np.nan); my = np.full(len(df), np.nan)
    for mid, g in df.groupby("match_id"):
        x, y = px_to_m(H[mid], g[f"{a}_x"].values, g[f"{a}_y"].values)
        mx[g.index] = x; my[g.index] = y
    df[f"{b}_mx"] = mx; df[f"{b}_my"] = my

# 飛行時間 = 下一拍的 frame - 這一拍的 frame（同一個 rally 內）
g = df.groupby(["match_id", "set", "rally"])
df["flight_s"] = (g.frame_num.shift(-1) - df.frame_num) / df.fps
df["prev_cls"] = g.cls.shift(1)
df["next_cls"] = g.cls.shift(-1)
df["split"] = np.where(df.match_id.isin(TEST_MATCHES), "test", "train")
df.to_csv(os.path.join(OUT, "strokes.csv"), index=False)

print("strokes", len(df), "matches", df.match_id.nunique(), "rallies", g.ngroups)
print(df.fps.value_counts().to_dict())
print(df.groupby("split").size().to_dict())
print(df.cls.value_counts(dropna=False).to_dict())
print(df[["p_mx","p_my","land_mx","land_my","flight_s"]].describe().round(2).to_string())
