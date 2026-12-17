"""Two tracks per half, short-gap interpolation, and court projection."""
import cv2, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
import torch
from vision import COURT
from contact import hit_input,load_hit

IDS=['A1','A2','B1','B2']
def matrix(corners):
    return cv2.getPerspectiveTransform(np.float32(corners),np.float32([[0,0],[6.10,0],[0,13.40],[6.10,13.40]]))
def project(x,h):
    return cv2.perspectiveTransform(np.float32(x).reshape(1,-1,2),h)[0]
def fill_short(arr,ok,limit):
    arr=arr.copy(); missing=np.where(~ok)[0]
    for run in np.split(missing,np.where(np.diff(missing)>1)[0]+1):
        if not len(run) or len(run)>limit:continue
        l,r=run[0]-1,run[-1]+1
        if l>=0 and r<len(arr):
            arr[run]=np.linspace(arr[l],arr[r],len(run)+2)[1:-1]
    return arr
def clean_ball(raw):
    b=np.array([x['ball'] for x in raw],dtype=float)
    xy=b[:,:2];good=b[:,2]>=.18
    # Reject single flashes and stationary false positives.
    for i in range(len(b)):
        sub=slice(max(i-3,0),min(i+4,len(b)))
        dist=np.linalg.norm(xy[sub]-xy[i],axis=1)
        dt=np.abs(np.arange(len(b))[sub]-i)
        if (np.sum((dist<62*dt+6)&(b[sub,2]>.15))<3 or np.sum(dist<3.5)>=5):good[i]=False
    xy[~good]=0
    sm=fill_short(xy,good,3)
    return sm,good
def players(rows,h):
    n=len(rows);pose=np.zeros((n,4,17,2)); foot=np.zeros((n,4,2))
    conf=np.zeros((n,4))
    candidates=[[],[]]
    for row in rows:
        side=[[],[]]
        for box,prob,k in row['players']:
            k=np.array(k);a=np.array(box)
            x=(a[0]+a[2])/2
            if np.min(k[15:,2])>.32:x=.8*k[15:,0].mean()+.2*x
            loc=np.array([x,a[3]-4])
            u,v=project(loc,h)[0]
            if not (-.85<u<6.95 and -1.6<v<15.1):continue
            side[int(v<6.7)].append((loc,prob,k[:,:2]))
        for s in range(2):candidates[s].append(sorted(side[s],key=lambda a:-a[1])[:3])
    for team,seq in enumerate(candidates):
        seed=next((i for i,ds in enumerate(seq) if len(ds)>=2 and ds[1][1]>.27),None)
        if seed is None:
            seed=next((i for i,ds in enumerate(seq) if ds),None)
        if seed is None: continue
        for direction in (1,-1):
            pos=np.zeros((2,2)); velocities=np.zeros((2,2));gap=np.zeros(2)
            for i in range(seed,n if direction>0 else -1,direction):
                ds=seq[i];gap+=1
                if not ds:continue
                if i==seed:
                    ds=sorted(ds[:2],key=lambda d:d[0][1]*(1 if team==0 else -1))
                    matches=enumerate(range(len(ds)))
                else:
                    cost=np.zeros((2,len(ds)))
                    for j in range(2):
                        target=pos[j]+velocities[j]*min(gap[j],5)
                        for k,(pt,prob,_) in enumerate(ds):
                            d=np.linalg.norm((pt-target)*[1,1.45]) if pos[j,1] else 45
                            cost[j,k]=d+14*(1-prob)
                    matches=zip(*linear_sum_assignment(cost))
                for j,k in matches:
                    pt,prob,kp=ds[k]
                    if i!=seed and cost[j,k]>85+gap[j]*13:continue
                    if pos[j,1]:
                        velocities[j]=.5*velocities[j]+.5*(pt-pos[j])/gap[j]
                    pos[j]=pt;gap[j]=0
                    tid=team*2+j
                    pose[i,tid]=kp;foot[i,tid]=pt;conf[i,tid]=prob
    for j in range(4):
        ok=conf[:,j]>0
        pose[:,j]=fill_short(pose[:,j],ok,12)
        foot[:,j]=fill_short(foot[:,j],ok,12)
    return pose,foot,conf

def formation(points,pair):
    a,b=points[pair*2:pair*2+2]
    if a is None or b is None:return '缺測'
    dx,dy=abs(np.array(a)-b)
    return '前後' if dy>dx else '左右'
def track(rows,corners=COURT):
    h=matrix(corners);ball,det=clean_ball(rows);p,foot,c=players(rows,h)
    positions=project(foot,h).reshape(len(rows),4,2)
    tracks=[]
    for i,row in enumerate(rows):
        pts=[np.round(t.astype(float),3).tolist() if loc[1] else None for t,loc in zip(positions[i],foot[i])]
        tracks.append(dict(f=row['f'],ball=np.round(ball[i],1).tolist() if ball[i,0] else None,
                detected=bool(det[i]),feet=[np.round(loc,1).tolist() if loc[1] else None for loc in foot[i]],
                measured=(c[i]>0).tolist(),court=pts,form=[formation(pts,j) for j in range(2)]))
    return dict(tracks=tracks,pose=p,ball=ball,foot=foot,first=rows[0]['f'])
def contacts(info,net=None):
    if net is None:net=load_hit()
    x=np.stack([hit_input(info['pose'][:,j],info['ball']) for j in range(4)])
    with torch.no_grad():
        s=net(torch.tensor(x).reshape(-1,x.shape[-1])).reshape(x.shape[:2]).sigmoid().numpy().T
    s*=info['foot'][:,:,1]>0
    s=gaussian_filter1d(s,1,axis=0)
    peaks=find_peaks(s.max(1),height=.45,distance=8,prominence=.08)[0]
    output=[]
    for i in peaks:
        if np.count_nonzero(info['ball'][max(0,i-6):i+7,0])<4:continue
        output.append((int(i)+info['first'],int(s[i].argmax()),round(float(s[i].max()),3)))
    return output,s
