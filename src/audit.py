"""Audit visible points and the effect of changing timing, holding identity fixed."""
import numpy as np,pandas as pd,json
from replay import D,R,track,IDS,restore,classify,NAMES
def audit():
    obs=pd.read_csv(D/'visible_points.csv');rev=pd.read_csv(D/'review.csv')
    rows=json.loads((D/'detections.json').read_text())
    checked=[];tests=[];model=restore('fusion')
    for k,clip in enumerate(json.loads((D/'spans.json').read_text()),1):
        a,b=clip['view'];q=track([r for r in rows if a<=r['f']<b])
        for pt in obs[(obs.frame>=a)&(obs.frame<b)].itertuples():
            u=q['tracks'][pt.frame-a]
            err=np.linalg.norm(np.array(u['ball'])-[pt.x,pt.y]) if u['detected'] else np.nan
            checked.append([pt.frame,pt.x,pt.y,*(u['ball'] or [None,None]),u['detected'],err])
        for _,r in rev[rev['clip']==k].iterrows():
            labels=[int(classify(model,q,r.frame+j,IDS.index(r.hitter)).argmax()) for j in [-4,-2,0,2,4]]
            tests.append([r.frame,r['class'],*labels])
    points=pd.DataFrame(checked,columns=['frame','x','y','pred_x','pred_y','measured','error_px'])
    points.to_csv(R/'visible_audit.csv',index=False)
    t=pd.DataFrame(tests,columns=['frame','class','minus4','minus2','aligned','plus2','plus4'])
    t.to_csv(R/'time_shift.csv',index=False)
    print(points.error_px.describe())
    print('Correct with timing offsets',t.iloc[:,2:].eq(t['class'],axis=0).sum())
if __name__=='__main__':audit()
