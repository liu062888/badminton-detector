"""S3 加特徵：球種模型改用影片追蹤的位置訓練（7 場），比較 只有位置 vs 位置＋手腕速度；測試場一樣走偵測到的擊球。"""
import os,sys,json,numpy as np,pandas as pd
sys.argv=['x','none']; exec(open('s1nest.py').read())
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from common import *; from feats import traj_features
from sklearn.metrics import f1_score
def rowsfor(m,hits_list):
    b=D[m]; T=b["T"]; FPS=b["fps"]; N=T["N"]; X=b["X"]
    def posm(s,f): k=min(N-1,f//2); return T["POS"][s][0][k],T["POS"][s][1][k]
    R=[]
    for hits in hits_list:
        for k,(f,s) in enumerate(hits):
            o=1-s; p=posm(s,f); q=posm(o,f)
            if k+1<len(hits): f2=hits[k+1][0]; land=posm(o,f2); fl=(f2-f)/FPS
            else: land=posm(o,int(f+FPS*.8)); fl=.8
            R.append(dict(k=k,frame=f,p_mx=p[0],p_my=p[1],o_mx=q[0],o_my=q[1],land_mx=land[0],land_my=land[1],flight_s=fl,wi=s*N+min(N-1,f//2)))
    S=pd.DataFrame(R); F=traj_features(S.fillna({"p_mx":3,"p_my":3,"o_mx":3,"o_my":10,"land_mx":3,"land_my":10})).values
    W=X[S.wi.values]; return S,F,np.c_[F,W]
def gt_rows(m):
    g=D[m]["gt"]; hl=[]; ys=[]
    for _,r in g.groupby(["set","rally"],sort=False):
        r=r.sort_values("vf"); hl.append(list(zip(r.vf.astype(int),r.side.astype(int)))); ys+=list(r.cls)
    S,F,FW=rowsfor(m,hl); y=np.array([CLASSES.index(c) if c in CLASSES else -1 for c in ys]); keep=(y>=0)&(S.k.values>0)
    return F[keep],FW[keep],y[keep]
G={m:gt_rows(m) for m in M}
TE=[int(a) for a in os.environ["TE"].split()]
for te in TE:
    rest=[k for k in M if k!=te]; b=D[te]; FPS=b["fps"]
    rl=hitdet.detect(b["T"],prob(fit(rest),te),FPS,0.7,2.5,3)
    S,F,FW=rowsfor(te,[[(f,s) for f,s,v in h] for h in rl])
    gt=b["gt"].reset_index(drop=True); used=set(); idx=[]; yt=[]
    for i,row in S.iterrows():
        if row.k==0: continue
        d=(gt.vf-row.frame).abs(); d[list(used)]=10**9; j=d.idxmin()
        if d[j]<=int(round(6/25*FPS)):
            used.add(j)
            if gt.cls[j] in CLASSES: idx.append(i); yt.append(CLASSES.index(gt.cls[j]))
    yt=np.array(yt); out={}
    for name,A,Atest in [("pos",0,F),("pos_wrist",1,FW)]:
        Xtr=np.vstack([G[k][A] for k in rest]); ytr=np.concatenate([G[k][2] for k in rest])
        c=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,class_weight="balanced",random_state=0).fit(Xtr,ytr)
        yp=c.predict(Atest[idx]); out[name]=dict(acc=float((yp==yt).mean()),mf1=float(f1_score(yt,yp,average="macro",labels=range(6))))
    out["n"]=len(yt); json.dump(out,open(f"s3b_{te}.json","w")); print(te,out,flush=True)
