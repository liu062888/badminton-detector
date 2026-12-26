"""S3 從影片跑到底：手腕偵測器(其他 7 場訓練, 門檻 0.7) 找擊球 → 位置特徵 → 球種 GBDT(排除測試場的其他 43 場標註訓練)。"""
import os,sys,json,numpy as np,pandas as pd
sys.argv=['x','none']; exec(open('s1nest.py').read())
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from common import *; from feats import traj_features
from sklearn.metrics import f1_score
st=pd.read_csv(os.path.join(OUT,"strokes.csv")); st=st[st.cls.isin(CLASSES)].dropna(subset=["p_mx","o_mx","land_mx"])
TE=[int(a) for a in os.environ["TE"].split()]
for te in TE:
    b=D[te]; T=b["T"]; FPS=b["fps"]; rest=[k for k in M if k!=te]
    rl=hitdet.detect(T,prob(fit(rest),te),FPS,0.7,2.5,3)
    trs=st[st.match_id!=te]; clf=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,class_weight="balanced",random_state=0).fit(traj_features(trs),trs.cls.map({c:i for i,c in enumerate(CLASSES)}).values)
    def posm(s,f): k=min(T["N"]-1,f//2); return T["POS"][s][0][k],T["POS"][s][1][k]
    gt=b["gt"].reset_index(drop=True); used=set(); yt,yp=[],[]
    for hits in rl:
        rows=[]
        for k,(f,s,v) in enumerate(hits):
            o=1-s; p=posm(s,f); q=posm(o,f)
            if k+1<len(hits): f2=hits[k+1][0]; land=posm(o,f2); fl=(f2-f)/FPS
            else: land=posm(o,int(f+FPS*.8)); fl=.8
            rows.append(dict(frame=f,p_mx=p[0],p_my=p[1],o_mx=q[0],o_my=q[1],land_mx=land[0],land_my=land[1],flight_s=fl))
        S=pd.DataFrame(rows); PR=clf.predict_proba(traj_features(S.fillna({"p_mx":3,"p_my":3,"o_mx":3,"o_my":10,"land_mx":3,"land_my":10})))
        for i,row in S.iterrows():
            if i==0: continue
            d=(gt.vf-row.frame).abs(); d[list(used)]=10**9; j=d.idxmin()
            if d[j]<=int(round(6/25*FPS)):
                used.add(j)
                if gt.cls[j] in CLASSES: yt.append(CLASSES.index(gt.cls[j])); yp.append(int(PR[i].argmax()))
    yt,yp=np.array(yt),np.array(yp); maj=np.bincount(trs.cls.map({c:i for i,c in enumerate(CLASSES)})).argmax()
    r=dict(n=len(yt),acc=float((yt==yp).mean()),mf1=float(f1_score(yt,yp,average="macro",labels=range(len(CLASSES)))),maj_acc=float((yt==maj).mean()),yt=yt.tolist(),yp=yp.tolist())
    json.dump(r,open(f"s3_{te}.json","w")); print(te,{k:r[k] for k in ["n","acc","mf1","maj_acc"]},flush=True)
