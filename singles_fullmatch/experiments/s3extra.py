"""S3 補充：
 inner  —— 神經網路(MLP)當候選模型，和 GBDT 一樣在訓練比賽內 3 折挑（結果存 inm_<te>_g<gi>.json）
 outer  —— 每折從 {GBDT, MLP} × 特徵組合 依內層分數挑最好的，測試一次；同時存下偵測到的測試列給學習曲線用
 lc     —— 學習曲線：最終組合用 1/3/5/7 場訓練（隨機 3 次）"""
import os,sys,json,time,pickle,numpy as np
RUN=sys.argv[1]; t0=time.time()
src=open('s3final.py').read(); exec(src.split('te=int(os.environ["TE"])')[0])
from sklearn.pipeline import make_pipeline; from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler; from sklearn.neural_network import MLPClassifier
def mlp(): return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),MLPClassifier((128,128),alpha=1e-3,early_stopping=True,max_iter=300,random_state=0))
MK={"GBDT":gb,"MLP":mlp}
if RUN=="inner":
    for te in M:
        rest=[k for k in M if k!=te]
        for gi in range(3):
            if os.path.exists(f"inm_{te}_g{gi}.json"): continue
            if time.time()-t0>75: print("stop"); sys.exit()
            va=rest[gi::3]; tr=[k for k in rest if k not in va]; r={}; yv=np.concatenate([GT[k][1] for k in va])
            for cs in CAND.values():
                for g in cs:
                    c=mlp().fit(np.vstack([X(GT[k][0],g) for k in tr]),np.concatenate([GT[k][1] for k in tr]))
                    r[g]=float(f1_score(yv,c.predict(np.vstack([X(GT[k][0],g) for k in va])),average="macro",labels=range(6)))
            json.dump(r,open(f"inm_{te}_g{gi}.json","w")); print("inner",te,gi,flush=True)
    print("all done")
def detected(te):
    p=f"det_{te}.pkl"
    if os.path.exists(p): return pickle.load(open(p,"rb"))
    rest=[k for k in M if k!=te]; pr=json.load(open(f"f1fix_{te}.json"))["params"]; b=D[te]; FPS=b["fps"]
    rl=hitdet.detect(b["T"],prob(fit(rest),te),FPS,*pr); S,G,_=rowsfor(te,[[(f,s) for f,s,v in h] for h in rl])
    gt=b["gt"].reset_index(drop=True); used=set(); idx=[]; yt=[]
    for i,row in S.iterrows():
        if row.k==0: continue
        d=(gt.vf-row.frame).abs(); d[list(used)]=10**9; j=d.idxmin()
        if d[j]<=int(round(6/25*FPS)):
            used.add(j)
            if gt.cls[j] in CLASSES: idx.append(i); yt.append(CLASSES.index(gt.cls[j]))
    o=(G,idx,np.array(yt)); pickle.dump(o,open(p,"wb")); return o
if RUN=="outer":
    for te in [int(a) for a in os.environ["TE"].split()]:
        rest=[k for k in M if k!=te]; G,idx,yt=detected(te); out={"n":len(yt)}
        IG=[json.load(open(f"in_{te}_g{gi}.json")) for gi in range(3)]; IM=[json.load(open(f"inm_{te}_g{gi}.json")) for gi in range(3)]
        for cond,cs in CAND.items():
            sc={("GBDT",g):np.mean([r[g] for r in IG]) for g in cs}; sc.update({("MLP",g):np.mean([r[g] for r in IM]) for g in cs})
            mk,g=max(sc,key=sc.get)
            c=MK[mk]().fit(np.vstack([X(GT[k][0],g) for k in rest]),np.concatenate([GT[k][1] for k in rest])); yp=c.predict(X(G,g)[idx])
            out[cond]=dict(model=mk,features=g,acc=float((yp==yt).mean()),mf1=float(f1_score(yt,yp,average="macro",labels=range(6))),
                           inner_best_gbdt=max(np.mean([r[x] for r in IG]) for x in cs),inner_best_mlp=max(np.mean([r[x] for r in IM]) for x in cs))
            print(te,cond,mk,g,round(out[cond]["acc"],4),round(out[cond]["mf1"],4),flush=True)
        json.dump(out,open(f"s3m_{te}.json","w"),ensure_ascii=False)
if RUN=="lc":
    for te in [int(a) for a in os.environ["TE"].split()]:
        rest=[k for k in M if k!=te]; G,idx,yt=detected(te); rng=np.random.default_rng(te); m=json.load(open(f"s3m_{te}.json")); out={}
        for cond in CAND:
            mk,g=m[cond]["model"],m[cond]["features"]; out[cond]={}
            for n in [1,3,5,7]:
                v=[]
                for rep in range(3 if n<7 else 1):
                    tr=list(rng.choice(rest,n,replace=False)); c=MK[mk]().fit(np.vstack([X(GT[k][0],g) for k in tr]),np.concatenate([GT[k][1] for k in tr]))
                    v.append(float(f1_score(yt,c.predict(X(G,g)[idx]),average="macro",labels=range(6))))
                out[cond][n]=float(np.mean(v))
        json.dump(out,open(f"s3lc_{te}.json","w"),ensure_ascii=False); print(te,out,flush=True)
