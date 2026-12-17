"""Train controlled Transformer ablations and a causal next-stroke model."""
import json, numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from vision import ROOT
NAMES=['發球','網前球','高遠／挑球','平抽／推撲','殺球','切球']
D=ROOT/'data'; R=ROOT/'results'; M=ROOT/'models'
SEED=13

def features(p,b,near):
    p=np.asarray(p,np.float32)
    b=np.asarray(b,np.float32)
    side=(2*np.asarray(near,dtype=np.float32)-1)[:,None,None]
    torso=p[:,:,[5,6,11,12]].mean(2)
    ankles=p[:,:,15:17].mean(2)
    valid=(torso[:,:,0:1]>0).astype('f')
    xy=(torso-[640,360])/[200,150]
    rel=(p[:,:,[0,5,6,7,8,9,10,11,12,13,14,15,16]]-torso[:,:,None])/75
    vel=np.diff(torso,axis=1,prepend=torso[:,:1])/24
    pose=np.concatenate([xy,rel.reshape(*p.shape[:2],-1),vel,(ankles-torso)/100,side+0*valid,valid],axis=-1)*valid
    vis=(b[:,:,0:1]>0).astype('f')
    speed=np.diff(b,axis=1,prepend=b[:,:1])/50
    speed[:,1:]*=vis[:,:-1]
    ball=np.concatenate([(b-[640,360])/[200,150],speed,vis,side+0*vis],-1)*vis
    cross=(b-torso)/100*valid*vis
    convert=lambda a:np.clip(a,-4,4).astype('f')
    return {'pose':convert(pose),'ball':convert(ball),'fusion':convert(np.concatenate([pose,ball,cross],-1))}
class StrokeNet(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.linear=nn.Linear(dim,48)
        self.pos=nn.Parameter(torch.randn(1,11,48)*.15)
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(48,4,96,dropout=.12,
                    batch_first=True,activation='gelu'),num_layers=2,enable_nested_tensor=False)
        self.head=nn.Sequential(nn.LayerNorm(96),nn.Linear(96,6))
    def forward(self,x):
        y=self.encoder(self.linear(x)+self.pos)
        return self.head(torch.cat([y[:,4],y.mean(1)],dim=-1))
def restore(name):
    ck=torch.load(M/(name+'.pt'),map_location='cpu',weights_only=True)
    net=StrokeNet(ck['dim']);net.load_state_dict(ck['state']);return net.eval()
@torch.no_grad()
def infer(model,x):
    model.eval()
    return torch.cat([model(q).softmax(-1) for q in torch.as_tensor(x,dtype=torch.float32).split(512)]).numpy()
def metrics(y,p):
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=range(6),average='macro',zero_division=0)),n=len(y))
def fit(name,x,y,tr,va):
    torch.manual_seed(SEED)
    model=StrokeNet(x.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=14,eta_min=.00015)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor((np.bincount(y[tr])/sum(tr))**(-.38),dtype=torch.float32))
    X=torch.tensor(x[tr]); Y=torch.tensor(y[tr],dtype=torch.long)
    best=-1;hist=[]
    for epoch in range(1,15):
        model.train()
        for idx in torch.randperm(len(X)).split(256):
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(X[idx]),Y[idx]); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        sched.step()
        scores=metrics(y[va],infer(model,x[va]).argmax(1))
        hist.append(dict(epoch=epoch,**scores))
        print(name,epoch,round(scores['macro_f1'],4),flush=True)
        if scores['macro_f1']>best:
            best=scores['macro_f1']
            torch.save(dict(state=model.state_dict(),dim=x.shape[-1],epoch=epoch),M/(name+'.pt'))
    pd.DataFrame(hist).to_csv(R/(name+'_validation.csv'),index=False)
    return restore(name)
def forecast(train,test):
    s=pd.read_csv(D/'sequence.csv')
    items=[]
    for rally,g in s.groupby('rally',sort=False):
        a=g['class'].values;m=g.match.iloc[0]
        for i in range(len(a)-1):
            if a[i]>=0 and a[i+1]>=0:
                items.append((m,a[i-1] if i and a[i-1]>=0 else 6,a[i],a[i+1]))
    c=np.ones((7,6,6))
    for m,p,x,y in items:
        if m in train:c[p,x,y]+=1
    prior=c.sum(0); uni=prior.sum(0)
    pred=c+30*prior/prior.sum(1,keepdims=True)
    pred=pred/pred.sum(2,keepdims=True)
    (M/'next.json').write_text(json.dumps(pred.tolist()))
    a=np.asarray([v for v in items if v[0] in test])
    def score(q):
        order=np.argsort(-q,axis=1)
        return {'n':len(a),'top1':float(np.mean(order[:,0]==a[:,3])),'top3':float(np.mean((order[:,:3]==a[:,3:]).any(1)))}
    return {'frequency':score(np.tile(uni,(len(a),1))),'context':score(pred[a[:,1],a[:,2]])}
def evaluate():
    torch.set_num_threads(4)
    t=pd.read_csv(D/'windows.csv'); y=t['class'].values
    ids=np.random.default_rng(SEED).permutation(t.match.unique()).tolist()
    splits={'train':sorted(ids[12:]),'val':sorted(ids[7:12]),'test':sorted(ids[:7])}
    tr,va,te=[t.match.isin(a).values for a in splits.values()]
    result=dict(matches=splits,counts=[int(q.sum()) for q in [tr,va,te]],classes=NAMES)
    # Unmatched matches can supply training strings, never validation or test matches.
    more=sorted(set(range(1,45))-set(ids))
    result['extra_forecast_train']=more
    result['forecast']=forecast(splits['train']+more,splits['test'])
    (R/'split.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    z=np.load(D/'windows.npz');p=z['pose'].astype('f');b=z['ball'].astype('f')
    xs=features(p,b,t.near)
    table=t[te].copy()
    table['majority']=np.bincount(y[tr]).argmax()
    scores={'majority':metrics(y[te],table.majority)}
    for name in ['pose','fusion','ball']:
        net=fit(name,xs[name],y,tr,va)
        pred=infer(net,xs[name][te]).argmax(1)
        table[name]=pred
        scores[name]=metrics(y[te],pred)
        pd.DataFrame(confusion_matrix(y[te],pred,labels=range(6)),index=NAMES,columns=NAMES).to_csv(R/(name+'_confusion.csv'))
        pd.DataFrame(classification_report(y[te],pred,target_names=NAMES,output_dict=True,zero_division=0)).T.to_csv(R/(name+'_class.csv'))
        (R/'metrics.json').write_text(json.dumps(dict(**result,scores=scores),ensure_ascii=False,indent=2))
    net=restore('fusion');p=p[te];b=b[te]
    rng=np.random.default_rng(SEED)
    visible=(p[:,4,15:17,0]>0).all(1)
    offset=table[['foot_x','foot_y']].values-p[:,4,15:17].mean(1)
    error=np.linalg.norm(offset,axis=1)
    table['ankle_error_px']=np.where(visible,error,np.nan)
    aligned=p+offset[:,None,None,:]*visible[:,None,None,None]*(p[:,:,:,0:1]>0)
    jitter=b+rng.normal(0,18,b.shape)*(b[:,:,0:1]>0)
    stress={}
    for name,pp,bb in [('foot_aligned',aligned,b),('ball_jitter',p,jitter),('ball_absent',p,b*0),('pose_absent',p*0,b)]:
        pred=infer(net,features(pp,bb,table.near)['fusion']).argmax(1)
        table[name]=pred;stress[name]=metrics(y[te],pred)
    for name,mask in [('ankle_50px_or_less',visible&(error<=50)),('ankle_over_50px',visible&(error>50)),('ankle_missing',~visible)]:
        if mask.any():stress[name]=metrics(y[te][mask],table.fusion[mask])
    result['tracking']=dict(coverage=float(visible.mean()),median_error_px=float(np.median(error[visible])),stress=stress)
    table.to_csv(R/'test_predictions.csv',index=False)
    pairs=[]
    for match,group in table.groupby('match'):
        pairs.append([int(match)]+[metrics(group['class'],group[k])['macro_f1'] for k in ['pose','fusion','ball']])
    paired=pd.DataFrame(pairs,columns=['match','pose','fusion','ball'])
    paired['gain']=paired.fusion-paired.pose;paired.to_csv(R/'by_match.csv',index=False)
    result['scores']=scores
    (R/'metrics.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    print(scores)
if __name__=='__main__':evaluate()
