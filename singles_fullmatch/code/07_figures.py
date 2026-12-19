"""報告用的圖：confusion matrix、各類別 F1、next-shot 比較。黑白為主。"""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
FIG = os.path.join(ROOT, "report", "figures"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
NAMES = ["net", "smash", "lift", "clear", "drop", "drive"]

def cm_plot(cm, title, fn):
    cm = np.array(cm, float); cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.2, 4.4)); ax.imshow(cmn, cmap="Greys", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6): ax.text(j, i, f"{cmn[i,j]:.2f}", ha="center", va="center", color="white" if cmn[i, j] > .55 else "black", fontsize=9)
    ax.set_xticks(range(6), NAMES, rotation=30); ax.set_yticks(range(6), NAMES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, fn), dpi=200); plt.close(fig)

t = json.load(open(os.path.join(OUT, "exp_traj_only.json")))
cm_plot(t["hist_gbdt"]["cm"], "Trajectory-only (GBDT), test matches", "cm_traj.png")

n = json.load(open(os.path.join(OUT, "exp_next_shot.json")))
fig, ax = plt.subplots(figsize=(5.6, 3.2)); labels = ["Most frequent", "Markov (last shot)", "GBDT (history + position)"]
keys = ["most_frequent", "markov_last_shot", "gbdt_history+position"]; x = np.arange(3)
ax.bar(x - .18, [n[k]["top1"] for k in keys], .36, color="0.25", label="Top-1")
ax.bar(x + .18, [n[k]["top3"] for k in keys], .36, color="0.7", label="Top-3")
for i, k in enumerate(keys): ax.text(i - .18, n[k]["top1"] + .02, f"{n[k]['top1']:.2f}", ha="center", fontsize=9); ax.text(i + .18, n[k]["top3"] + .02, f"{n[k]['top3']:.2f}", ha="center", fontsize=9)
ax.set_xticks(x, labels, fontsize=9); ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy"); ax.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "next_shot.png"), dpi=200); plt.close(fig)

p = os.path.join(OUT, "exp_pose_compare.json")
if os.path.exists(p):
    r = json.load(open(p)); ks = ["pose_only", "traj_only_mlp", "pose+traj"]
    fig, ax = plt.subplots(figsize=(5.6, 3.2)); x = np.arange(3)
    ax.bar(x, [r[k]["f1_mean"] for k in ks], .5, yerr=[r[k]["f1_std"] for k in ks], color=["0.75", "0.5", "0.2"], capsize=4)
    for i, k in enumerate(ks): ax.text(i, r[k]["f1_mean"] + .03, f"{r[k]['f1_mean']:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, ["Pose only", "Trajectory only", "Pose + trajectory"]); ax.set_ylabel("Macro-F1"); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "pose_compare.png"), dpi=200); plt.close(fig)
    cm_plot(r["pose+traj"]["cm"], "Pose + trajectory, test matches", "cm_fusion.png")
p = os.path.join(OUT, "hit_signal_9.npz")
if os.path.exists(p):
    z = np.load(p); fs = z["fs"]; gv = z["gt_vf"]; gs = z["gt_side"]; det = z["det"]
    a = int(gv[40]) - 60; b = a + 25 * 9                     # 一段約 9 秒、包含好幾拍的片段
    k = (fs >= a) & (fs <= b); tt = (fs[k] - a) / 25
    fig, ax = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True)
    for i, (nm, col) in enumerate([("far player", "0.15"), ("near player", "0.55")]):
        ax[0].plot(tt, z[f"sp{i}"][k], color=col, lw=1.4, label=nm)
        ax[1].plot(tt, z[f"p{i}"][k], color=col, lw=1.4, label=nm)
    for f, s in zip(gv, gs):
        if a <= f <= b:
            for x in ax: x.axvline((f - a) / 25, color="0.15" if s == 0 else "0.55", ls=":", lw=1)
    for f, s in det:
        if a <= f <= b: ax[1].plot((f - a) / 25, 1.04, marker="v", color="0.15" if s == 0 else "0.55", ms=7, clip_on=False)
    ax[0].set_ylabel("wrist speed\n(body heights / 2 frames)", fontsize=9); ax[1].set_ylabel("P(hit)", fontsize=9)
    ax[1].set_ylim(0, 1.08); ax[1].set_xlabel("time (s)  ·  dotted = labelled hits, triangles = detected hits")
    ax[0].legend(frameon=False, fontsize=9, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "hit_detection.png"), dpi=200); plt.close(fig)
print(os.listdir(FIG))
