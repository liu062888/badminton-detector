"""實驗 C：pose only vs 軌跡 only vs pose + 軌跡（同一批有影片的比賽、同樣的 train/test 切分）。
需要 colab_results/results/pose_strokes/*.npz（Colab notebook 產生）。
用法：python 04_pose_models.py [--seeds 3] [--epochs 40]"""
import argparse, glob, json, os, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from common import *
from feats import traj_features

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--pose_dir", default=os.path.join(ROOT, "colab_results", "results", "pose_strokes"))
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())

# ---------- 讀資料 ----------
st = pd.read_csv(os.path.join(OUT, "strokes.csv"))
parts = []
# 9、10：YouTube 版本和標註時間對不上（姿勢對應到錯的人）；22：影片損壞
EXCLUDE = {9, 10, 22}
for f in sorted(glob.glob(os.path.join(args.pose_dir, "*.npz"))):
    z = np.load(f); mid = int(os.path.basename(f)[:-4])
    if mid in EXCLUDE: continue
    k = pd.DataFrame({"match_id": mid, "set": z["set"], "rally": z["rally"], "ball_round": z["ball_round"], "pi": np.arange(len(z["set"]))})
    k["kp"] = list(z["hit_kp"]); k["box"] = list(z["hit_box"]); k["ok"] = z["ok"][:, 0]; k["H_img"] = float(z["wh"][1])
    parts.append(k)
assert parts, f"找不到姿勢資料：{args.pose_dir}"
pk = pd.concat(parts, ignore_index=True)
df = st.merge(pk, on=["match_id", "set", "rally", "ball_round"])
df = df[df.cls.isin(CLASSES) & df.ok].dropna(subset=["p_mx", "o_mx", "land_mx"]).reset_index(drop=True)
print("有姿勢的比賽：", sorted(df.match_id.unique()), "拍數", len(df))

def norm_pose(kp, box):
    """以擊球那幀（中間）的臀部中點為原點、身高為單位；缺的關鍵點補 0，信心當另一個特徵。"""
    kp = kp.copy(); T = kp.shape[0]; c = T // 2
    hip = kp[c, [11, 12], :2].mean(0); h = max(box[c, 3] - box[c, 1], 20.0)
    xy = (kp[..., :2] - hip) / h; conf = kp[..., 2:3]
    xy[conf[..., 0] < 0.2] = 0
    vel = np.diff(xy, axis=0, prepend=xy[:1])                      # 關鍵點速度（揮拍快慢）
    return np.concatenate([xy, vel, conf], -1).reshape(T, -1).astype(np.float32)   # T x (17*5)

Xp = np.stack([norm_pose(k, b) for k, b in zip(df.kp, df.box)])
far = (df.p_my > COURT_L_M / 2).values.astype(np.float32)          # 遠端球員面向鏡頭，姿勢外觀不同
Xt = traj_features(df).values.astype(np.float32)
mu, sd = Xt.mean(0), Xt.std(0) + 1e-6; Xt = (Xt - mu) / sd
y = df.cls.map({c: i for i, c in enumerate(CLASSES)}).values
te = df.match_id.isin(TEST_MATCHES).values; tr = ~te
print("train", tr.sum(), "test", te.sum(), "test matches", sorted(df[te].match_id.unique()))

# ---------- 模型 ----------
class PoseNet(nn.Module):
    def __init__(self, d_in, use_pose=True, use_traj=False, n_traj=0, d=64):
        super().__init__(); self.use_pose, self.use_traj = use_pose, use_traj
        if use_pose:
            self.inp = nn.Linear(d_in + 1, d); self.pos = nn.Parameter(torch.zeros(1, Xp.shape[1], d))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.2, batch_first=True), 2)
        if use_traj: self.tmlp = nn.Sequential(nn.Linear(n_traj, d), nn.ReLU(), nn.Dropout(0.2), nn.Linear(d, d), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(d * (use_pose + use_traj), 6))
    def forward(self, p, f, t):
        z = []
        if self.use_pose:
            x = torch.cat([p, f[:, None, None].expand(-1, p.shape[1], 1)], -1)
            z.append(self.enc(self.inp(x) + self.pos).mean(1))
        if self.use_traj: z.append(self.tmlp(t))
        return self.head(torch.cat(z, -1))

def train_eval(use_pose, use_traj, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = PoseNet(Xp.shape[2], use_pose, use_traj, Xt.shape[1])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    w = torch.tensor(len(y[tr]) / (6 * np.bincount(y[tr], minlength=6)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    P, F_, T_, Y = map(torch.tensor, (Xp, far, Xt, y))
    idx = np.where(tr)[0]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    for ep in range(args.epochs):
        net.train(); np.random.shuffle(idx)
        for b in range(0, len(idx), 128):
            j = idx[b:b + 128]; p = P[j]
            p = p + 0.01 * torch.randn_like(p)                      # 小雜訊增強
            loss = lossf(net(p, F_[j], T_[j]), Y[j]); opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    net.eval()
    with torch.no_grad(): prob = torch.softmax(net(P[te], F_[te], T_[te]), -1).numpy()
    return prob

res, probs = {}, {}
for name, up, ut in [("pose_only", True, False), ("traj_only_mlp", False, True), ("pose+traj", True, True)]:
    accs, f1s, ps = [], [], []
    for s in range(args.seeds):
        pr = train_eval(up, ut, s); pred = pr.argmax(1); ps.append(pr)
        accs.append(accuracy_score(y[te], pred)); f1s.append(f1_score(y[te], pred, average="macro"))
    pm = np.mean(ps, 0); probs[name] = pm
    res[name] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)), "f1_mean": float(np.mean(f1s)), "f1_std": float(np.std(f1s)),
                 "per_class_f1": dict(zip(CLASSES, f1_score(y[te], pm.argmax(1), average=None).round(3).tolist())),
                 "cm": confusion_matrix(y[te], pm.argmax(1)).tolist()}
    print(f"{name:14s} acc {np.mean(accs):.3f}±{np.std(accs):.3f}  macroF1 {np.mean(f1s):.3f}±{np.std(f1s):.3f}", res[name]["per_class_f1"])
# 參考：GBDT 軌跡模型在同一個子集合上
gb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, class_weight="balanced", random_state=0).fit(Xt[tr], y[tr])
pg = gb.predict(Xt[te]); res["traj_only_gbdt"] = {"acc_mean": accuracy_score(y[te], pg), "f1_mean": f1_score(y[te], pg, average="macro")}
print("traj_only_gbdt", res["traj_only_gbdt"])
res["n_train"], res["n_test"] = int(tr.sum()), int(te.sum())
json.dump(res, open(os.path.join(OUT, "exp_pose_compare.json"), "w"), indent=1)
# 給網站用：demo 比賽的 pose+軌跡 預測
dm = df[te].reset_index(drop=True); pm = probs["pose+traj"]
outp = dm[["match_id", "set", "rally", "ball_round"]].copy()
for i, c in enumerate(CLASSES): outp[c] = pm[:, i]
for mid, g in outp.groupby("match_id"): g.to_csv(os.path.join(OUT, f"fusion_pred_{mid}.csv"), index=False)
