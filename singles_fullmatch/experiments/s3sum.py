import os,sys,json,numpy as np,pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from common import *; from feats import traj_features
from sklearn.metrics import f1_score
from sklearn.ensemble import HistGradientBoostingClassifier
M=[2,3,4,8,9,16,20,31]; R={m:json.load(open(f"s3_{m}.json")) for m in M}
yt=np.concatenate([R[m]["yt"] for m in M]); yp=np.concatenate([R[m]["yp"] for m in M])
acc=np.array([R[m]["acc"] for m in M]); mf=np.array([R[m]["mf1"] for m in M]); rng=np.random.default_rng(0)
ci=lambda a:np.percentile([a[rng.integers(0,8,8)].mean() for _ in range(20000)],[2.5,97.5]).round(3)
print("video: n",len(yt),"pooled acc %.3f mF1 %.3f"%((yt==yp).mean(),f1_score(yt,yp,average="macro")),"mean acc %.3f"%acc.mean(),ci(acc),"mean mF1 %.3f"%mf.mean(),ci(mf),"maj %.3f"%np.mean([R[m]["maj_acc"] for m in M]))
print("per-class F1",dict(zip(CLASSES,f1_score(yt,yp,average=None).round(3))))
st=pd.read_csv(os.path.join(OUT,"strokes.csv")); st=st[st.cls.isin(CLASSES)].dropna(subset=["p_mx","o_mx","land_mx"]); st=st[st.ball_round>1]
lab=lambda d:d.cls.map({c:i for i,c in enumerate(CLASSES)}).values
A,F=[],[]
for te in M:
    tr,ts=st[st.match_id!=te],st[st.match_id==te]
    p=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,class_weight="balanced",random_state=0).fit(traj_features(tr),lab(tr)).predict(traj_features(ts))
    A.append((p==lab(ts)).mean()); F.append(f1_score(lab(ts),p,average="macro"))
A,F=np.array(A),np.array(F); print("labelled: mean acc %.3f"%A.mean(),ci(A),"mF1 %.3f"%F.mean(),ci(F))
json.dump(dict(video_acc=acc.tolist(),video_mf1=mf.tolist(),lab_acc=A.tolist(),lab_mf1=F.tolist()),open("s3_summary.json","w"))
