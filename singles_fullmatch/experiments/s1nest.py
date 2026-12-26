"""S1 嚴謹版：外層留一場測試；門檻、回合間隔在訓練比賽內用內層留一場選，測試比賽完全不碰。"""
import os,sys,json,pickle,time,numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")); import hitdet
from sklearn.ensemble import HistGradientBoostingClassifier
M=[2,3,4,8,9,16,20,31]; D={m:pickle.load(open(f"c_{m}.pkl","rb")) for m in M}
def fit(tr):
    return HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,class_weight="balanced",random_state=0).fit(
        np.vstack([D[k]["X"][D[k]["bb"]] for k in tr]),np.concatenate([D[k]["Y"][D[k]["bb"]] for k in tr]))
def prob(clf,m):
    b=D[m]; P=np.zeros(len(b["X"])); P[b["bb"]]=clf.predict_proba(b["X"][b["bb"]])[:,1]; return P
def ev(m,P,thr):
    b=D[m]; rl=hitdet.detect(b["T"],P,b["fps"],thr,2.5,3)
    return hitdet.evaluate(b["T"],rl,b["gt"],b["fps"],tol=int(round(6/25*b["fps"])))
THR=[.3,.4,.5,.6,.7]
mode=sys.argv[1]; args=[int(a) for a in sys.argv[2:]]
if mode=="val":   # 內層：對外層測試 te，用其餘 7 場，每場輪流當驗證（6 場訓練），存各門檻 F1
    te,va=args; tr=[k for k in M if k not in (te,va)]; P=prob(fit(tr),va)
    json.dump({str(t):ev(va,P,t)["hit"]["f1"] for t in THR},open(f"v_{te}_{va}.json","w")); print("val",te,va)
if mode=="lc":    # 學習曲線：測試 te，用前 n 場訓練（固定門檻 0.5 以外另存全部門檻）
    te,n=args; tr=[k for k in M if k!=te][:n]; P=prob(fit(tr),te)
    json.dump({str(t):ev(te,P,t)["hit"]["f1"] for t in THR},open(f"lc_{te}_{n}.json","w")); print("lc",te,n)
