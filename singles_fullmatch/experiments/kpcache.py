"""為每場存下兩邊球員每個取樣點的 17 個關節（選人規則和 hitdet.player_tracks 完全相同）。"""
import os,sys,pickle,numpy as np,pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from common import *; import hitdet
m,Hs=load_matches(); PF=os.path.join(ROOT,"colab_results","results","pose_full")
for mid in [int(a) for a in sys.argv[1:]]:
    z=np.load(f"{PF}/{mid}.npz"); H=Hs[mid]
    fr,box,kp=z["frame"],z["box"].copy(),z["kp"].copy(); W,Hh=z["wh"]; SX,SY=W/1280.0,Hh/720.0
    box[:,[0,2]]/=SX; box[:,[1,3]]/=SY; kp[...,0]/=SX; kp[...,1]/=SY; NF=int(z["n_frames"])
    fmx,fmy=hitdet.px_to_m_H(H,(box[:,0]+box[:,2])/2,box[:,3]); area=(box[:,2]-box[:,0])*(box[:,3]-box[:,1])
    side=np.where(fmy<COURT_L_M/2,0,1); inside=(fmx>-0.8)&(fmx<6.9)&(fmy>-1.2)&(fmy<14.6)
    pick={0:np.full(NF,-1),1:np.full(NF,-1)}
    dfp=pd.DataFrame({"f":fr,"s":side,"a":area,"mx":fmx,"my":fmy,"i":np.arange(len(fr))})[inside]
    for s in (0,1):
        last=None
        for f,g in dfp[dfp.s==s].groupby("f"):
            if last is None or len(g)==1: r=g.loc[g.a.idxmax()]
            else: r=g.loc[(np.hypot(g.mx-last[0],g.my-last[1])-1e-4*g.a).idxmin()]
            last=(r.mx,r.my); pick[s][int(f)]=int(r.i)
    FS=np.arange(0,NF,2); out={}
    for s in (0,1):
        ii=pick[s][FS]; ok=ii>=0; K=np.full((len(FS),17,3),np.nan,np.float32); B=np.full((len(FS),4),np.nan,np.float32)
        K[ok]=kp[ii[ok]]; B[ok]=box[ii[ok]]; out[s]=(K,B)
    pickle.dump(out,open(f"kp_{mid}.pkl","wb")); print("kp",mid,flush=True)
