"""跑還沒完成的內層折，接近時間上限就停（每次呼叫有時間限制）。"""
import os,sys,time,json,numpy as np
t0=time.time()
src=open('s3final.py').read(); head=src.split('te=int(os.environ["TE"])')[0]
sys.argv=['x','inner']; exec(head)
for te in M:
    rest=[k for k in M if k!=te]
    for gi in range(3):
        if os.path.exists(f"in_{te}_g{gi}.json"): continue
        if time.time()-t0>70: print("stop"); sys.exit()
        va=rest[gi::3]; tr=[k for k in rest if k not in va]; r={}; yv=np.concatenate([GT[k][1] for k in va])
        for cond,cs in CAND.items():
            for g in cs:
                c=gb().fit(np.vstack([X(GT[k][0],g) for k in tr]),np.concatenate([GT[k][1] for k in tr]))
                r[g]=float(f1_score(yv,c.predict(np.vstack([X(GT[k][0],g) for k in va])),average="macro",labels=range(6)))
        json.dump(r,open(f"in_{te}_g{gi}.json","w")); print("inner",te,gi,flush=True)
print("all done")
