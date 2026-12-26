"""產生網站的單打比賽資料（最終模型）。每一場：擊球偵測器、球種模型都用「另外 7 場」訓練，偵測參數用 S1 修正版該折挑的；
球種模型＝GBDT（位置＋手腕速度＋身體姿勢）；下一拍＝前一拍＋這一拍球種的條件次數表（和組員單打相同做法），用另外 43 場訓練。
用法：python3 gen_site.py 9 31 ..."""
import os,sys,json,numpy as np,pandas as pd
HERE_DIR=os.path.dirname(os.path.abspath(__file__))
TE=[int(a) for a in sys.argv[1:]]
exec(open('s3c.py').read().split("CFG=")[0])
ALL=CLASSES+["serve"]; S_ALL=pd.read_csv(os.path.join(OUT,"strokes.csv"))
OFFS={9:12000,31:0,2:0,3:0,4:0,8:0,16:-1,20:-1}
def next_table(excl):
    c=np.ones((8,7,6))
    for _,g in S_ALL[S_ALL.match_id!=excl].groupby(["match_id","set","rally"],sort=False):
        a=[ALL.index(x) if x in ALL else -1 for x in g.sort_values("ball_round").cls]
        for i in range(len(a)-1):
            if a[i]>=0 and 0<=a[i+1]<6: c[a[i-1] if i and a[i-1]>=0 else 7,a[i],a[i+1]]+=1
    prior=c.sum(0); pred=c+30*prior/prior.sum(1,keepdims=True); return pred/pred.sum(2,keepdims=True)
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "09_analyze_match.py"),encoding="utf-8").read()
src=src.replace('det = pickle.load(open(os.path.join(OUT, "hit_detector.pkl"), "rb"))\ntraj = pickle.load(open(os.path.join(OUT, "traj_gbdt.pkl"), "rb"))\nnxt = pickle.load(open(os.path.join(OUT, "next_shot_gbdt.pkl"), "rb"))\n',"")
src=src.replace('gt["vf"] = (gt.frame_num + FRAME_OFFSET.get(MID, 0)).astype(int)','gt["vf"] = (gt.frame_num + OFFS[MID]).astype(int)')
src=src.replace('"flight_s": flight, "conf": v})','"flight_s": flight, "conf": v, "side": s})')
src=src.replace("PR = traj.predict_proba(F)","PR = STROKE(S, F)")
src=src.replace("PN = nxt.predict_proba(Xn)","PN = NEXT(S.type_pred)")
src=src.replace('json.dump(summary, open(os.path.join(OUT, f"pipeline_eval_{MID}_xmatch.json"), "w"), indent=1)','json.dump(summary, open(os.path.join(HERE_DIR, f"site_eval_{MID}.json"), "w"), indent=1)')
src=src.replace("if d[j] <= 6: gm[i] = j","if d[j] <= int(round(6 / 25 * FPS)): gm[i] = j")
src=src.replace("summary = hitdet.evaluate(T, rallies, gt, FPS)\n","summary = hitdet.evaluate(T, rallies, gt, FPS, tol=int(round(6 / 25 * FPS)))\n")
assert "6 / 25 * FPS)): gm[i]" in src and "FPS, tol=int(round(6 / 25 * FPS)))\n" in src
assert src.count("STROKE(")==1 and src.count("NEXT(")==1 and '"side": s' in src
for te in TE:
    rest=[k for k in M if k!=te]; pr=json.load(open(f"f1fix_{te}.json"))["params"]
    hit=fit(rest); det={"clf":hit,"params":{"thr":pr[0],"gap_s":pr[1],"min_hits":pr[2]},"trained_on":rest}
    FG=json.load(open(f"s3f_{te}.json"))["賽後"]["features"]
    clf=HistGradientBoostingClassifier(max_iter=400,learning_rate=0.05,class_weight="balanced",random_state=0).fit(
        np.vstack([np.hstack([GT[k][0][c] for c in FG]) for k in rest]),np.concatenate([GT[k][1] for k in rest]))
    NT=next_table(te); Xw=D[te]["X"]; Nn=D[te]["T"]["N"]
    def STROKE(S,F,te=te):
        k=np.minimum(Nn-1,S.frame.values//2); W=Xw[S.side.values*Nn+k]
        PF=np.array([posefeat(te,int(s),int(kk)) for s,kk in zip(S.side.values,k)]); parts={'B':F.values,'W':W,'P':PF[:,PCOL],'R':PF[:,RCOL]}
        return clf.predict_proba(np.hstack([parts[c] for c in FG]))
    def NEXT(tp):
        t=[ALL.index(x) for x in tp]; return np.array([NT[t[i-1] if i else 7,t[i]] for i in range(len(t))])
    sys.argv=["x","--match",str(te)]; g=dict(globals()); g.update(det=det,STROKE=STROKE,NEXT=NEXT,OFFS=OFFS)
    exec(src,g); print("done",te,flush=True)
