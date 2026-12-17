"""Per-candidate hit detector. Fit only on training matches, never on the demo."""
import numpy as np, pandas as pd, json, sys, zipfile, torch
from torch import nn
from prepare import read_matrix
from learn import D,M,R,SEED

def hit_input(p,b):
    p=np.asarray(p,dtype='f'); b=np.asarray(b,dtype='f')
    shoulder=p[:,5:7].mean(1)
    wrists=p[:,9:11]
    valid=(shoulder[:,0:1]>0)
    ok=b[:,0:1]>0
    base=np.concatenate([(shoulder-[640,360])/180,
            ((wrists-shoulder[:,None])/75).reshape(-1,4),valid,
            ((b-shoulder)/120)*ok*valid,(b-[640,360])/180*ok,ok,
            np.linalg.norm(wrists-b[:,None],axis=2).min(1,keepdims=True)/100*ok*valid],1)
    n=len(b);idx=np.clip(np.arange(n)[:,None]+np.arange(-6,7,2),0,n-1)
    offsets=b[idx]; moves=np.diff(offsets,axis=1)
    moves*=(ok[idx[:,1:]]&ok[idx[:,:-1]])
    change=moves[:,3:].mean(1)-moves[:,:3].mean(1)
    return np.clip(np.column_stack([base[idx].reshape(n,-1),moves.reshape(n,-1)/45,change/40]),-4,4).astype('f')

def detector():
    return nn.Sequential(nn.Linear(105,96),nn.BatchNorm1d(96),nn.SiLU(),nn.Dropout(.2),
                         nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1))
def load_hit():
    net=detector();net.load_state_dict(torch.load(M/'contact.pt',weights_only=True,map_location='cpu'));return net.eval()
def fit(arch):
    torch.manual_seed(SEED);torch.set_num_threads(4)
    rng=np.random.default_rng(SEED);z=zipfile.ZipFile(arch)
    tr=json.loads((R/'split.json').read_text())['matches']['train']
    df=pd.read_csv(D/'windows.csv')
    # Reconstruct clip-relative timestamps from original CSV using the first stroke,
    # skipping rallies whose first stroke has no valid supervision.
    X=[];Y=[]
    for key,t in df[df.match.isin(tr)].groupby('rally'):
        if t.i.iloc[0]!=0:continue
        b=read_matrix(z,'ball_trajectory/'+key+'_ball_predicted.csv')[:,2:4]
        f=t.frame.values-t.frame.iloc[0]+15
        for side,suffix in [(1,'top'),(0,'bottom')]:
            p=read_matrix(z,f'poses/{key}_player_{suffix}.csv').reshape(-1,17,2)[:len(b)]
            q=np.arange(len(p));dist=np.full(len(p),100)
            for i in f[t.near.values==side]:dist=np.minimum(dist,np.abs(q-i))
            use=(dist<=2)|((dist>4)&(rng.random(len(q))<.28))
            X.append(hit_input(p,b)[use]);Y.append(dist[use]<=2)
    X=torch.tensor(np.vstack(X));Y=torch.tensor(np.concatenate(Y),dtype=torch.float32)
    print(X.shape,Y.mean(),flush=True)
    model=detector();opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for e in range(10):
        for i in torch.randperm(len(X)).split(1024):
            if len(i)<2:continue
            loss=nn.functional.binary_cross_entropy_with_logits(model(X[i]).squeeze(-1),Y[i])
            opt.zero_grad();loss.backward();opt.step()
        print(e,round(float(loss.detach()),3),flush=True)
    torch.save(model.state_dict(),M/'contact.pt')
if __name__=='__main__': fit(sys.argv[1])
