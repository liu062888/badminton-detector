import os,sys,pickle,numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import offset as O, hitdet
offs={9:12000,31:0,2:0,3:0,4:0,8:0,16:-1,20:-1}
mids=[int(a) for a in sys.argv[1:]]
for mid in mids:
    T,gt,fps=O.load(mid,offs[mid]); bb=np.r_[T["BOTH"],T["BOTH"]]
    pickle.dump(dict(T=T,gt=gt,fps=fps,X=hitdet.features(T),Y=hitdet.labels(T,gt),bb=bb),open(f"c_{mid}.pkl","wb"))
    print("cached",mid)
