"""S3 修正版：
- 偵測參數用 S1 修正版每一折自己挑的（f1fix_<te>.json）
- 特徵組合只在訓練比賽內挑（內層 3 折（訓練比賽分成 3 組輪流當驗證），驗證用該場的標註擊球時間），測試比賽不參與任何選擇
- 兩種條件：賽後（可用下一拍的位置與時間）／即時（不用任何下一拍的資訊）
用法：  TE=2 VA="3 4 8" python3 s3final.py inner     # 內層分數
        TE=2 python3 s3final.py outer                 # 用內層挑好的組合測試"""
import os,sys,json,numpy as np
RUN=sys.argv[1]; sys.argv=['x','none']; exec(open('s3c.py').read().split("CFG=")[0])
FUT=["land_x","land_y","land_past_net","dx","dist","cross","flight_s","speed","land_to_opp"]
NOW=[i for i,c in enumerate(BC) if c not in FUT]
def X(G,grp):
    return np.hstack([G["B"][:,NOW] if c=="b" else G[c] for c in grp])
CAND={"賽後":["B","BW","BP","BWP","BWR","BWPR"],"即時":["b","bW","bP","bWP","bWPR"]}
def gb(): return HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,class_weight="balanced",random_state=0)
te=int(os.environ["TE"]); rest=[k for k in M if k!=te]
if RUN=="inner":
    for gi in [int(a) for a in os.environ["VA"].split()]:
        va=rest[gi::3]; tr=[k for k in rest if k not in va]; r={}
        yv=np.concatenate([GT[k][1] for k in va])
        for cond,cs in CAND.items():
            for g in cs:
                c=gb().fit(np.vstack([X(GT[k][0],g) for k in tr]),np.concatenate([GT[k][1] for k in tr]))
                r[g]=float(f1_score(yv,c.predict(np.vstack([X(GT[k][0],g) for k in va])),average="macro",labels=range(6)))
        json.dump(r,open(f"in_{te}_g{gi}.json","w")); print("inner",te,gi,va,flush=True)
else:
    pr=json.load(open(f"f1fix_{te}.json"))["params"]; b=D[te]; FPS=b["fps"]
    rl=hitdet.detect(b["T"],prob(fit(rest),te),FPS,*pr)
    S,G,_=rowsfor(te,[[(f,s) for f,s,v in h] for h in rl])
    gt=b["gt"].reset_index(drop=True); used=set(); idx=[]; yt=[]
    for i,row in S.iterrows():
        if row.k==0: continue
        d=(gt.vf-row.frame).abs(); d[list(used)]=10**9; j=d.idxmin()
        if d[j]<=int(round(6/25*FPS)):
            used.add(j)
            if gt.cls[j] in CLASSES: idx.append(i); yt.append(CLASSES.index(gt.cls[j]))
    yt=np.array(yt); IN=[json.load(open(f"in_{te}_g{gi}.json")) for gi in range(3)]; out={"n":len(yt)}
    for cond,cs in CAND.items():
        best=max(cs,key=lambda g:np.mean([r[g] for r in IN]))
        c=gb().fit(np.vstack([X(GT[k][0],best) for k in rest]),np.concatenate([GT[k][1] for k in rest]))
        yp=c.predict(X(G,best)[idx])
        out[cond]=dict(features=best,acc=float((yp==yt).mean()),mf1=float(f1_score(yt,yp,average="macro",labels=range(6))),yt=yt.tolist(),yp=yp.tolist())
        print(te,cond,best,round(out[cond]["acc"],4),round(out[cond]["mf1"],4),flush=True)
    json.dump(out,open(f"s3f_{te}.json","w"),ensure_ascii=False)
