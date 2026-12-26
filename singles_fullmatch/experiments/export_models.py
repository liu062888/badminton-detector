"""最終模型（給網站上傳分析用）：擊球偵測器與球種模型用全部 8 場訓練，下一拍次數表用全部 44 場。樹存成 JSON。"""
import os,sys,json,time,numpy as np
t0=time.time()
sys.argv=['x','none']; exec(open('s3c.py').read().split("CFG=")[0])
print("loaded",round(time.time()-t0),flush=True)
def dump(clf):
    T=[[{k:p.nodes[k].tolist() for k in ["value","feature_idx","num_threshold","missing_go_to_left","left","right","is_leaf"]} for p in it] for it in clf._predictors]
    return {"baseline":np.asarray(clf._baseline_prediction).ravel().tolist(),"classes":clf.classes_.tolist(),"trees":T,"n_features":int(clf.n_features_in_)}
hit=fit(M)                                    # 300 樹，8 場
FG="BWP"
X=np.vstack([np.hstack([GT[k][0][c] for c in FG]) for k in M]); y=np.concatenate([GT[k][1] for k in M])
st=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,class_weight="balanced",random_state=0).fit(X,y)
ALL=CLASSES+["serve"]; S_ALL=pd.read_csv(os.path.join(OUT,"strokes.csv")); c=np.ones((8,7,6))
for _,g in S_ALL.groupby(["match_id","set","rally"],sort=False):
    a=[ALL.index(x) if x in ALL else -1 for x in g.sort_values("ball_round").cls]
    for i in range(len(a)-1):
        if a[i]>=0 and 0<=a[i+1]<6: c[a[i-1] if i and a[i-1]>=0 else 7,a[i],a[i+1]]+=1
prior=c.sum(0); pred=c+30*prior/prior.sum(1,keepdims=True); NT=pred/pred.sum(2,keepdims=True)
out={"hit":dump(hit),"stroke":dump(st),"stroke_features":FG,"pcol":PCOL,"next_table":NT.round(5).tolist(),"classes":CLASSES,
     "params":{"thr":0.7,"gap_s":2.5,"min_hits":3},"trained_on":M,"bcols":BC}
json.dump(out,open("web_models.json","w"),separators=(",",":"))
# 自我檢查：JSON 樹的預測要和 sklearn 一模一樣
def pred(m,X):
    raw=np.tile(np.array(m["baseline"]),(len(X),1)) if len(m["baseline"])>1 else np.full((len(X),1),m["baseline"][0])
    for it in m["trees"]:
        for k,t in enumerate(it):
            nd=np.zeros(len(X),int)
            for _ in range(64):
                leaf=np.array(t["is_leaf"])[nd].astype(bool)
                if leaf.all(): break
                f=np.array(t["feature_idx"])[nd]; th=np.array(t["num_threshold"])[nd]; xv=X[np.arange(len(X)),f]
                goL=np.where(np.isnan(xv),np.array(t["missing_go_to_left"])[nd].astype(bool),xv<=th)
                nd=np.where(leaf,nd,np.where(goL,np.array(t["left"])[nd],np.array(t["right"])[nd]))
            raw[:,k]+=np.array(t["value"])[nd]
    if raw.shape[1]==1: p=1/(1+np.exp(-raw[:,0])); return np.c_[1-p,p]
    e=np.exp(raw-raw.max(1,keepdims=True)); return e/e.sum(1,keepdims=True)
Xh=D[9]["X"][D[9]["bb"]][:3000]
print("hit maxdiff",np.abs(pred(out["hit"],Xh)-hit.predict_proba(Xh)).max())
print("stroke maxdiff",np.abs(pred(out["stroke"],X[:2000])-st.predict_proba(X[:2000])).max())
print("done",round(time.time()-t0),os.path.getsize("web_models.json"),flush=True)
