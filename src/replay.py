"""Build offline replay data, scored automatic candidates and a separate review track."""
import numpy as np, pandas as pd, torch, json, csv, subprocess, sys
from pathlib import Path
from tracking import IDS,track,contacts,matrix,project
from learn import D,M,R,ROOT,NAMES,features,restore,infer
from prepare import OFFSETS
from vision import COURT
from scipy.optimize import linear_sum_assignment
A=ROOT/'assets'
def classify(net,info,f,j):
    idx=np.clip(f-info['first']+OFFSETS,0,len(info['ball'])-1)
    x=features(info['pose'][idx,j][None],info['ball'][idx][None],[int(j<2)])['fusion']
    return infer(net,x)[0]
def classify_list(info,events,forecaster,net):
    shots=[];prev=6
    for f,j,strength in events:
        probs=classify(net,info,f,j)
        pred=int(probs.argmax());forecast=forecaster[prev,pred];prev=pred
        shots.append(dict(f=f,hitter=IDS[j],score=strength,pred=pred,confidence=round(float(probs[pred]),4),
            probs=probs.round(5).astype(float).tolist(),next=[[int(i),round(float(forecast[i]),4)] for i in np.argsort(-forecast)[:3]]))
    return shots
def build(rows,spans,corners=COURT,review=None):
    torch.set_num_threads(2); net=restore('fusion')
    forecaster=np.array(json.loads((M/'next.json').read_text()))
    clips=[]; frame=0; audit=[];candidates=[]
    last_view=None
    for k,q in enumerate(spans,1):
        x,y=q['view'];a,b=q['play']
        if last_view!=(x,y):
            info=track([r for r in rows if x<=r['f']<y],corners)
            found,scores=contacts(info)
            last_view=(x,y)
        auto=classify_list(info,found if review is not None else [item for item in found if a<=item[0]<b],forecaster,net)
        screened=[u for u in auto if a<=u['f']<b]
        if review is not None:
            ref=review[review["clip"]==k]
            times=[(r.frame,IDS.index(r.hitter),None) for r in ref.itertuples()]
            shots=classify_list(info,times,forecaster,net)
            # Match on the entire court view, including after-play false positives.
            diff=np.abs(ref.frame.values[:,None]-np.array([u['f'] for u in auto])[None,:])
            pairs={i:j for i,j in zip(*linear_sum_assignment(np.where(diff<=4,diff,1000))) if diff[i,j]<=4}
            for z,u in enumerate(auto):
                candidates.append(dict(clip=k,frame=u['f'],hitter=u['hitter'],pred=NAMES[u['pred']],score=u['score'],matched=z in pairs.values()))
            prev=6
            for i,((_,r),u) in enumerate(zip(ref.iterrows(),shots)):
                t=info['tracks'][u['f']-x];f=u['f'];j=IDS.index(r.hitter)
                side=j//2;g=auto[pairs[i]] if i in pairs else None
                u.update(label=int(r['class']),certainty=r.certainty,note=r.note,auto=g)
                v=forecaster[prev,u['label']];prev=u['label']
                u['reviewNext']=[[int(c),round(float(v[c]),4)] for c in np.argsort(-v)[:3]]
                estimated=int(scores[f-x].argmax())
                metric_pt=project([r.foot_x,r.foot_y],matrix(corners))[0]
                loc=t['court'][j]
                error=np.linalg.norm(metric_pt-loc) if loc else np.nan
                audit.append(dict(clip=k,frame=f,seconds=round(f/30,3),reference_hitter=r.hitter,reference_type=NAMES[u['label']],
                  certainty=r.certainty,detected_frame=g['f'] if g else None,detected_hitter=g['hitter'] if g else None,
                  detected_type=NAMES[g['pred']] if g else None,correct_event=bool(g),correct_hitter=bool(g and g['hitter']==r.hitter),
                  correct_all=bool(g and g['hitter']==r.hitter and g['pred']==u['label']),
                  at_ref_hitter=IDS[estimated],at_ref_hitter_type=NAMES[int(classify(net,info,f,estimated).argmax())],
                  at_ref_type=NAMES[u['pred']],correct_class=u['pred']==u['label'],confidence=u['confidence'],
                  near_ref=r.near_form,near_pred=t['form'][0],far_ref=r.far_form,far_pred=t['form'][1],
                  ankle_point_error_m=round(float(error),3),observed=t['measured'][j],shuttle_measured=t['detected'],note=r.note))
        else:shots=screened
        seq=info['tracks'][a-x:b-x]
        clips.append(dict(id=k,start=frame,a=a,b=b,partial=q.get('partial',False),tracks=seq,shots=shots,raw=screened))
        frame+=b-a
    doc=dict(classes=NAMES,players=IDS,clips=clips,fps=30,reviewed=review is not None)
    if review is not None:
        df=pd.DataFrame(audit);df.to_csv(R/'doubles.csv',index=False)
        pd.DataFrame(candidates).to_csv(R/'candidates.csv',index=False)
        n=int(df.correct_event.sum());forms=pd.concat([df.near_pred==df.near_ref,df.far_pred==df.far_ref])
        report=dict(expected=len(df),detected=len(candidates),matched=n,precision=n/max(1,len(candidates)),recall=n/len(df),
           correct_hitter=int(df.correct_hitter.sum()),correct_all=int(df.correct_all.sum()),correct_class_at_reference=int(df.correct_class.sum()),
           auto_id_at_reference=int((df.at_ref_hitter==df.reference_hitter).sum()),class_given_time=int((df.at_ref_hitter_type==df.reference_type).sum()),
           formation_correct=int(forms.sum()),formation_count=len(forms),foot_median_m=float(df.ankle_point_error_m.median()),
           interpolated_feet=int((~df.observed).sum()),ball_observed=int(df.shuttle_measured.sum()),
           median_hit_error_frames=float((df.frame-df.detected_frame).abs().median()))
        (R/'doubles.json').write_text(json.dumps(report,indent=2))
        print(report)
    return doc

def trim(source,spans,dest):
    chains=[];tags=''
    for k,r in enumerate(spans):
        a,b=r['play']
        chains.append(f'[0:v]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[v{k}]')
        tags+=f'[v{k}]'
    chains.append(tags+f'concat=n={len(spans)}:v=1:a=0[out]')
    subprocess.run(['ffmpeg','-v','error','-y','-i',str(source),'-filter_complex',';'.join(chains),'-map','[out]','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
if __name__=='__main__':
    spans=json.loads((D/'spans.json').read_text())
    doc=build(json.loads((D/'detections.json').read_text()),spans,review=pd.read_csv(D/'review.csv'))
    (A/'match.js').write_text('window.MATCH='+json.dumps(doc,ensure_ascii=False,separators=(',',':'))+';')
    if len(sys.argv)>1:trim(sys.argv[1],spans,A/'court.mp4')
