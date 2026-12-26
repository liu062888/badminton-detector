import os,sys,json,numpy as np
sys.argv=['x','none']; exec(open('s1nest.py').read())
TE=[int(a) for a in os.environ["TE"].split()]
for te in TE:
    rest=[k for k in M if k!=te]; rng=np.random.default_rng(te); r={}
    for n in [1,3,5,7]:
        f=[]
        for rep in range(3 if n<7 else 1):
            tr=list(rng.choice(rest,n,replace=False)); P=prob(fit(tr),te); f.append(ev(te,P,0.7)["hit"]["f1"])
        r[n]=float(np.mean(f))
    json.dump(r,open(f"lc_{te}.json","w")); print(te,r,flush=True)
