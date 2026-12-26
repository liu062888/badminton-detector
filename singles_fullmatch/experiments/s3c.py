"""S3 特徵交叉測試（單打，從影片跑到底，8 折）：
B 位置/落點/時間  W 手腕速度  P 身體姿勢形狀（單打 S2 用姿勢）  R 擊球點相對身體位置（雙打 reach 的對應）  X 左右鏡射擴增（雙打的訓練技巧）"""
import os,sys,json,pickle,numpy as np,pandas as pd
sys.argv=['x','none']; exec(open('s1nest.py').read())
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from common import *; from feats import traj_features
from sklearn.metrics import f1_score
KP={m:pickle.load(open(f"kp_{m}.pkl","rb")) for m in M}
def ang(a,b,c):
    v1,v2=a-b,c-b; return np.degrees(np.arccos(np.clip((v1*v2).sum(-1)/(np.linalg.norm(v1,axis=-1)*np.linalg.norm(v2,axis=-1)+1e-6),-1,1)))
def posefeat(m,s,k):
    K,Bx=KP[m][s]; N=len(K); ks=np.clip(np.arange(k-2,k+3),0,N-1); P=K[ks]; B=Bx[ks]
    h=(B[:,3]-B[:,1]); cx=(B[:,0]+B[:,2])/2; foot=B[:,3]; sgn=-1 if s==0 else 1
    out=np.full(13,np.nan)
    if np.all(np.isnan(h)): return out
    hm=np.nanmedian(h); v=lambda j:P[:,j,:2]
    up=lambda j,ref: np.nanmax((v(ref)[:,1]-v(j)[:,1])/hm)
    hiL,hiR=up(9,5),up(10,6); arm=(9,7,5) if hiL>=hiR else (10,8,6)
    w=v(arm[0]); sh=v(arm[2])
    out[0]=max(hiL,hiR); out[1]=np.nanmax((v(0)[:,1]-w[:,1])/hm)            # 手腕高於肩、高於鼻
    out[2]=np.nanmean(sgn*(w[:,0]-cx)/hm); out[3]=np.nanmean(np.abs(w[:,0]-cx)/hm)   # 手腕左右偏移（鏡射一致）
    out[4]=np.nanmean(ang(v(arm[0]),v(arm[1]),v(arm[2])))                       # 手肘角度
    shc=(v(5)+v(6))/2; hpc=(v(11)+v(12))/2
    out[5]=np.nanmean(sgn*(shc[:,0]-hpc[:,0])/hm); out[6]=np.nanmean((hpc[:,1]-shc[:,1])/hm)   # 身體側傾、軀幹長（彎腰）
    an=(v(15)+v(16))/2; out[7]=np.nanmean((an[:,1]-hpc[:,1])/hm)                # 蹲低
    out[8]=np.nanmean((B[:,2]-B[:,0])/h); out[9]=np.nanmean(np.abs(v(15)[:,0]-v(16)[:,0])/hm)  # 跨步
    # R：擊球點（取手腕）相對雙腳中心的位置，對應雙打的 reach
    out[10]=np.nanmean(sgn*(w[:,0]-cx)/hm); out[11]=np.nanmean((foot-w[:,1])/hm); out[12]=np.nanmax((foot-w[:,1])/hm)
    return out
PCOL=list(range(10)); RCOL=[10,11,12]
def rowsfor(m,hits_list):
    b=D[m]; T=b["T"]; FPS=b["fps"]; N=T["N"]; X=b["X"]
    def posm(s,f): k=min(N-1,f//2); return T["POS"][s][0][k],T["POS"][s][1][k]
    R=[];PF=[]
    for hits in hits_list:
        for k,(f,s) in enumerate(hits):
            o=1-s; p=posm(s,f); q=posm(o,f)
            if k+1<len(hits): f2=hits[k+1][0]; land=posm(o,f2); fl=(f2-f)/FPS
            else: land=posm(o,int(f+FPS*.8)); fl=.8
            R.append(dict(k=k,frame=f,p_mx=p[0],p_my=p[1],o_mx=q[0],o_my=q[1],land_mx=land[0],land_my=land[1],flight_s=fl,wi=s*N+min(N-1,f//2)))
            PF.append(posefeat(m,s,min(N-1,f//2)))
    S=pd.DataFrame(R); Bf=traj_features(S.fillna({"p_mx":3,"p_my":3,"o_mx":3,"o_my":10,"land_mx":3,"land_my":10}))
    return S,dict(B=Bf.values,W=X[S.wi.values],P=np.array(PF)[:,PCOL],R=np.array(PF)[:,RCOL]),list(Bf.columns)
def mirror(G,bcols):
    """左右鏡射：位置的 x 換成 6.1-x，姿勢裡有正負號的左右偏移變號；手腕速度與其他不變。"""
    H={k:v.copy() for k,v in G.items()}
    for c in ["hit_x","opp_x","land_x"]: i=bcols.index(c); H["B"][:,i]=6.1-H["B"][:,i]
    H["B"][:,bcols.index("dx")]*=-1
    H["P"][:,[2,5]]*=-1; H["R"][:,0]*=-1; return H
def gt_rows(m):
    g=D[m]["gt"]; hl=[]; ys=[]
    for _,r in g.groupby(["set","rally"],sort=False):
        r=r.sort_values("vf"); hl.append(list(zip(r.vf.astype(int),r.side.astype(int)))); ys+=list(r.cls)
    S,G,bc=rowsfor(m,hl); y=np.array([CLASSES.index(c) if c in CLASSES else -1 for c in ys]); keep=(y>=0)&(S.k.values>0)
    return {k:v[keep] for k,v in G.items()},y[keep],bc
GT={m:gt_rows(m) for m in M}; BC=GT[M[0]][2]
CFG={"B+W":("BW",0),"B+W+P":("BWP",0),"B+W+R":("BWR",0),"B+W+鏡射":("BW",1),"B+W+P+R+鏡射":("BWPR",1),"B+P":("BP",0)}
TE=[int(a) for a in os.environ["TE"].split()]
for te in TE:
    rest=[k for k in M if k!=te]; b=D[te]; FPS=b["fps"]
    rl=hitdet.detect(b["T"],prob(fit(rest),te),FPS,0.7,2.5,3)
    S,G,_=rowsfor(te,[[(f,s) for f,s,v in h] for h in rl])
    gt=b["gt"].reset_index(drop=True); used=set(); idx=[]; yt=[]
    for i,row in S.iterrows():
        if row.k==0: continue
        d=(gt.vf-row.frame).abs(); d[list(used)]=10**9; j=d.idxmin()
        if d[j]<=int(round(6/25*FPS)):
            used.add(j)
            if gt.cls[j] in CLASSES: idx.append(i); yt.append(CLASSES.index(gt.cls[j]))
    yt=np.array(yt); out={"n":len(yt)}
    for name,(grp,mir) in CFG.items():
        parts=[]; ys=[]
        for k in rest:
            Gk,yk,_=GT[k]; parts.append(np.hstack([Gk[c] for c in grp])); ys.append(yk)
            if mir: Mk=mirror(Gk,BC); parts.append(np.hstack([Mk[c] for c in grp])); ys.append(yk)
        c=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,class_weight="balanced",random_state=0).fit(np.vstack(parts),np.concatenate(ys))
        yp=c.predict(np.hstack([G[c2] for c2 in grp])[idx]); out[name]=[round(float((yp==yt).mean()),4),round(float(f1_score(yt,yp,average="macro",labels=range(6))),4)]
    json.dump(out,open(f"s3c_{te}.json","w"),ensure_ascii=False); print(te,out,flush=True)
