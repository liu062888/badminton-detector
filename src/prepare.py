"""Join the official stroke table to pre-extracted, temporally padded tracks."""
import zipfile, sys, numpy as np, pandas as pd, io, json
from pathlib import Path
from vision import ROOT

GROUPS=['發短球 發長球','放小球 擋小球 勾球','挑球 防守回挑 長球','平球 小平球 後場抽平球 推球 撲球 防守回抽','殺球 點扣','切球 過度切球 過渡切球']
MAP={s:i for i,g in enumerate(GROUPS) for s in g.split()}
# The extracted sequences begin 15 frames before the first stroke.
OFFSETS=np.arange(-8,13,2)
def read_matrix(z,file):
    return np.loadtxt(io.BytesIO(z.read('data_pad15/'+file)),skiprows=1,delimiter=',',dtype=np.float32,ndmin=2)
def prepare(base,arch):
    base=Path(base)
    index=pd.read_csv(base/'match.csv')
    poses=[]; balls=[]; metas=[]; labels=[]; log={}
    z=zipfile.ZipFile(arch)
    def skip(k):log[k]=log.get(k,0)+1
    for row in index.itertuples():
        m=row.id; folder=base/row.video
        for path in sorted(folder.glob('set*.csv')):
            table=pd.read_csv(path)
            for r,group in table.groupby('rally',sort=False):
                stem=f'{m}_{path.stem}_{int(r)}'
                frame=group.frame_num.to_numpy(float)
                y=group.type.map(MAP).fillna(-1).to_numpy(int)
                for j,c in enumerate(y):labels.append([m,stem,j,c])
                key='poses/'+stem+'_player_top.csv'
                if 'data_pad15/'+key not in z.NameToInfo or z.getinfo('data_pad15/'+key).file_size==0:
                    skip('missing tracks'); continue
                if not np.isfinite(frame).all() or (np.diff(frame)<=0).any():
                    skip('bad timestamps');continue
                ball=read_matrix(z,'ball_trajectory/'+stem+'_ball_predicted.csv')
                if abs(len(ball)-(frame[-1]-frame[0]+46))>2:
                    skip('length mismatch');continue
                # In this external release player_top is the near player.
                near=read_matrix(z,key).reshape(-1,17,2)
                far=read_matrix(z,'poses/'+stem+'_player_bottom.csv').reshape(-1,17,2)
                if min(len(near),len(far))<len(ball):
                    skip('short poses');continue
                fps=round(1/ball[1,4])
                delta=np.rint(OFFSETS*fps/30).astype(int)
                for j,entry in enumerate(group.itertuples()):
                    if y[j]<0:continue
                    foot=np.array([entry.player_location_x,entry.player_location_y],float)
                    if not np.isfinite(foot).all() or not np.isfinite(entry.opponent_location_y):continue
                    isnear=foot[1]>entry.opponent_location_y
                    t=int(round(frame[j]-frame[0]))+15
                    idx=t+delta
                    p=(near if isnear else far)[idx]
                    b=ball[idx,2:4]
                    if not np.isfinite(p).all() or not np.isfinite(b).all():continue
                    poses.append(p);balls.append(b)
                    metas.append([m,stem,j,int(frame[j]),int(isnear),int(y[j]),*foot])
        print(m,len(poses),flush=True)
    pd.DataFrame(labels,columns=['match','rally','i','class']).to_csv(ROOT/'data/sequence.csv',index=False)
    pd.DataFrame(metas,columns=['match','rally','i','frame','near','class','foot_x','foot_y']).to_csv(ROOT/'data/windows.csv',index=False)
    np.savez_compressed(ROOT/'data/windows.npz',pose=np.float16(poses),ball=np.float16(balls))
    print(log)
    (ROOT/'results/alignment.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':
    prepare(*sys.argv[1:])
