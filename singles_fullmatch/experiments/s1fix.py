"""S1 修正版：門檻、回合間隔、最少擊球數 三個偵測參數都只在訓練比賽內（內層留一場）挑，測試比賽完全不碰。"""
import os,sys,json,itertools,numpy as np
sys.argv=['x','none']; exec(open('s1nest.py').read())
GRID=list(itertools.product([.5,.6,.7,.8],[2.0,2.5,3.0],[2,3,4]))
def ev2(m,P,t,g,mh):
    b=D[m]; rl=hitdet.detect(b["T"],P,b["fps"],t,g,mh); return hitdet.evaluate(b["T"],rl,b["gt"],b["fps"],tol=int(round(6/25*b["fps"])))
for te in [int(a) for a in os.environ["TE"].split()]:
    rest=[k for k in M if k!=te]; sc={c:[] for c in GRID}
    for va in rest:
        P=prob(fit([k for k in rest if k!=va]),va)
        for c in GRID: sc[c].append(ev2(va,P,*c)["hit"]["f1"])
    best=max(GRID,key=lambda c:np.mean(sc[c])); e=ev2(te,prob(fit(rest),te),*best)
    r=dict(params=best,f1=e["hit"]["f1"],p=e["hit"]["precision"],r=e["hit"]["recall"],hitter=e["hitter_accuracy"],ms=e["hit"]["mean_abs_time_err_ms"],rm=e["rally"]["matched"],rg=e["rally"]["gt"],gt=e["hit"]["gt"])
    json.dump(r,open(f"f1fix_{te}.json","w")); print(te,r,flush=True)
