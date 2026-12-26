import os,sys,json,numpy as np
sys.argv=['x','none']; exec(open('s1nest.py').read())
THR=[.3,.4,.5,.6,.7,.8,.85,.9]
out={}
TE=[int(a) for a in os.environ.get("TE","").split()] or M
for te in TE:
    rest=[k for k in M if k!=te]; vs={t:[] for t in THR}
    for va in rest:
        P=prob(fit([k for k in rest if k!=va]),va)
        for t in THR: vs[t].append(ev(va,P,t)["hit"]["f1"])
    best=max(THR,key=lambda t:np.mean(vs[t]))
    P=prob(fit(rest),te); e=ev(te,P,best)
    out[te]=dict(thr=best,f1=e["hit"]["f1"],p=e["hit"]["precision"],r=e["hit"]["recall"],hitter=e["hitter_accuracy"],ms=e["hit"]["mean_abs_time_err_ms"],rm=e["rally"]["matched"],rg=e["rally"]["gt"],gt=e["hit"]["gt"])
    print(te,out[te],flush=True)
[json.dump(out[t],open(f"n_{t}.json","w")) for t in out]
