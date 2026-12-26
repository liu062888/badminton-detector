"""從 strokes 表做「軌跡/位置」特徵（都是追蹤系統可以量到的東西，不用人工標的球種資訊）。"""
import numpy as np, pandas as pd
from common import COURT_L_M

NET = COURT_L_M / 2

def traj_features(df):
    """以擊球者為準做鏡像：擊球者永遠在 y<NET 那半場（近端），這樣上下半場可以共用模型。"""
    far = (df.p_my > NET).values
    def fy(y): return np.where(far, COURT_L_M - y, y)
    def fx(x): return np.where(far, 6.1 - x, x)
    px, py = fx(df.p_mx), fy(df.p_my)
    ox, oy = fx(df.o_mx), fy(df.o_my)
    lx, ly = fx(df.land_mx), fy(df.land_my)
    fl = df.flight_s.clip(0.1, 3.0).fillna(0.9)
    dist = np.hypot(lx - px, ly - py)
    F = pd.DataFrame({
        "hit_x": px, "hit_y": py, "hit_to_net": NET - py,
        "opp_x": ox, "opp_y": oy,
        "land_x": lx, "land_y": ly, "land_past_net": ly - NET,
        "dx": lx - px, "dist": dist, "cross": np.abs((lx - 3.05) - (px - 3.05)) ,
        "flight_s": fl, "speed": dist / fl,
        "land_to_opp": np.hypot(lx - ox, ly - oy),
    })
    return F
