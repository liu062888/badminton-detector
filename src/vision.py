"""Video normalization, court-view selection and inference. Frame numbers start at 0."""
from pathlib import Path
import subprocess, json, cv2, numpy as np

ROOT=Path(__file__).resolve().parents[1]
COURT=[[401,394],[873,396],[270,680],[1004,677]]
def normalize(src,dst,crop=None):
    filt=(f"crop={crop}," if crop else '')+'scale=1280:720,fps=30'
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',str(src),'-vf',filt,'-c:v','libx264','-threads','4','-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','-an',str(dst)],check=True)

def select_views(path,corners=COURT):
    """Find a similarly coloured playing surface inside the calibrated quadrilateral."""
    cap=cv2.VideoCapture(str(path))
    mask=np.zeros((180,320),np.uint8)
    cv2.fillConvexPoly(mask,np.int32(np.array(corners)[[0,1,3,2]]/4),1)
    spans=[]; valid=[]
    while True:
        ok,b=cap.read()
        if not ok:break
        hsv=cv2.cvtColor(cv2.resize(b,(320,180)),cv2.COLOR_BGR2HSV)
        good=cv2.inRange(hsv,(40,43,50),(90,255,255))>0
        valid.append(np.mean(good[mask>0])>.65)
    cap.release()
    edges=np.diff(np.int8([0]+valid+[0]))
    for a,b in zip(np.where(edges==1)[0],np.where(edges==-1)[0]):
        if b-a>=36:spans.append([int(a),int(b)])
    return spans

def analyze(path,spans,out):
    import onnxruntime as rt, torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    model=YOLO(str(ROOT/'models/yolo11s-pose.pt'))
    opt=rt.SessionOptions(); opt.intra_op_num_threads=4
    net=rt.InferenceSession(str(ROOT/'models/tracknet3_fp32.onnx'),opt,providers=['CPUExecutionProvider'])
    cap=cv2.VideoCapture(str(path))
    results=[]
    for a,b in spans:
        print('Tracking frames',a,b,flush=True)
        cap.set(1,a);frames=[]
        for i in range(a,b):
            ok,x=cap.read()
            if not ok:raise IOError(f'Cannot read frame {i}')
            if (i-a)%max(1,(b-a)//24)==0:
                frames.append(cv2.resize(x,(640,360))[:,:,::-1])
        bg=np.uint8(np.median(np.stack(frames),axis=0))
        cap.set(1,a)
        for k in range(0,b-a,8):
            n=min(b-a-k,8)
            imgs=[cap.read()[1] for _ in range(n)]
            seq=[cv2.resize(im,(640,360))[:,:,::-1] for im in imgs]
            x=np.zeros((1,32,360,640),np.float32)
            x[0,:27]=np.concatenate([bg]+seq+[seq[-1]]*(8-n),axis=-1).transpose(2,0,1)/255.
            maps=net.run(None,{net.get_inputs()[0].name:x})[0][0]
            poses=model.predict(imgs,device='cpu',imgsz=832,verbose=False,conf=.14,iou=.6)
            for j,r in enumerate(poses):
                heat=maps[j]
                _,p,_,(u,v)=cv2.minMaxLoc(heat)
                players=[]
                for pose,box,conf in zip(r.keypoints.data.numpy(),r.boxes.xyxy.numpy(),r.boxes.conf.numpy()):
                    if box[3]-box[1]<45:continue
                    players.append([np.round(box).tolist(),round(float(conf),3),np.round(pose.astype(float),3).tolist()])
                results.append(dict(f=a+k+j,ball=[u*2+1,v*2+1,round(p,4)],players=players))
        Path(out).write_text(json.dumps(results,separators=(',',':')))
    cap.release()
    return results
if __name__=='__main__':
    import sys
    spans=select_views(sys.argv[1])
    print(spans,flush=True)
    analyze(sys.argv[1],spans,sys.argv[2])
