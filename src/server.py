"""Local-only interface. The source clip and temporary inference files stay on this machine."""
from pathlib import Path
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
import re, json,tempfile,threading,webbrowser,sys,os,uuid,shutil
import numpy as np,cv2
from vision import ROOT,normalize,select_views,analyze
from tracking import contacts,track
from replay import build,trim

def segment(rows,views,corners):
    groups=[]
    for a,b in views:
        detections=[r for r in rows if a<=r['f']<b]
        candidates=contacts(track(detections,corners))[0]
        frames=[c[0] for c in candidates]
        if not frames:continue
        for burst in np.split(frames,np.where(np.diff(frames)>66)[0]+1):
            groups.append(dict(view=[a,b],play=[max(a,int(burst[0])-18),min(b,int(burst[-1])+27)]))
    return groups
def process(src,out,corners,green=True):
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        video=Path(tmp)/'input.mp4';normalize(src,video)
        cap=cv2.VideoCapture(str(video));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
        if not n:raise ValueError('無法解碼影片。')
        views=select_views(video,corners) if green else [[0,n]]
        if not views:raise ValueError('找不到全場畫面，請檢查四角或取消綠色球場篩選。')
        rows=analyze(video,views,Path(tmp)/'detect.json')
        spans=segment(rows,views,corners)
        if not spans:raise ValueError('這段影片未偵測到可信擊球，請換用清楚的全場畫面。')
        doc=build(rows,spans,corners)
        trim(video,spans,out/'court.mp4')
        (out/'analysis.json').write_text(json.dumps(doc,ensure_ascii=False))
        return doc
busy=threading.Lock()
class Handler(SimpleHTTPRequestHandler):
    def reply(self,obj,code=200):
        content=json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(code);self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
    def do_GET(self):
        path=urlsplit(self.path).path
        if path=='/':path=self.path='/index.html'
        if path=='/api/status':return self.reply({'ready':True})
        if path not in ('/','/index.html','/results/candidates.csv') and not path.startswith(('/assets/','/sessions/')):
            return self.send_error(404)
        dest=Path(self.translate_path(path)).resolve()
        if not dest.is_relative_to(ROOT) or not dest.is_file():return self.send_error(404)
        if dest.parent!=ROOT and not any(dest.is_relative_to(ROOT/q) for q in ['sessions','assets','results']):return self.send_error(404)
        if dest.suffix=='.mp4':
            size=dest.stat().st_size
            rng=self.headers.get('Range','')
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',rng)
            start,end=0,size-1
            if match:
                a,b=match.groups()
                if a:start=int(a);end=min(end,int(b)) if b else end
                elif b:start=max(0,size-int(b))
                if not 0<=start<=end<size:return self.send_error(416)
            self.send_response(206 if match else 200)
            self.send_header('Content-Type','video/mp4')
            self.send_header('Accept-Ranges','bytes')
            if match:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.send_header('Content-Length',str(end-start+1));self.end_headers()
            with dest.open('rb') as f:
                f.seek(start);remaining=end-start+1
                try:
                    while remaining:
                        part=f.read(min(262144,remaining))
                        if not part:break
                        self.wfile.write(part); remaining-=len(part)
                except (BrokenPipeError,ConnectionResetError):pass
            return
        return super().do_GET()
    def list_directory(self,path):return self.send_error(404)
    def do_POST(self):
        u=urlsplit(self.path); length=int(self.headers.get('Content-Length',0))
        if u.path!='/api/analyze' or self.headers.get('X-Badminton-Detector')!='1' or self.headers.get('Host')!=f'127.0.0.1:{self.server.server_port}':
            return self.send_error(403)
        if not 0<length<=1024**3:return self.reply({'error':'請選擇 1 GB 以下的影片。'},400)
        if not busy.acquire(blocking=False):return self.reply({'error':'上一段影片仍在處理中。'},409)
        try:
            args=parse_qs(u.query);c=np.float32(json.loads(args['corners'][0]))
            if c.shape!=(4,2) or not np.isfinite(c).all() or not cv2.isContourConvex(c[[0,1,3,2]]) or cv2.contourArea(c[[0,1,3,2]])<5000:
                raise ValueError('請重新選取四個外角。')
            key=uuid.uuid4().hex
            with tempfile.TemporaryDirectory() as tmp:
                src=Path(tmp)/'source'
                with src.open('wb') as f:
                    while length:
                        chunk=self.rfile.read(min(length,1024**2))
                        if not chunk:raise ValueError('影片傳輸中斷。')
                        f.write(chunk);length-=len(chunk)
                doc=process(src,ROOT/'sessions'/key,c.tolist(),args['green'][0]=='1')
                doc['url']='/sessions/'+key+'/court.mp4'
                self.reply(doc)
        except ValueError as ex:self.reply({'error':str(ex)},400)
        except Exception as ex:
            print(ex);self.reply({'error':'影片處理失敗，請在終端機查看細節。'},500)
        finally:busy.release()
if __name__=='__main__':
    os.chdir(ROOT)
    http=ThreadingHTTPServer(('127.0.0.1',int(sys.argv[1]) if len(sys.argv)>1 else 0),Handler)
    url=f'http://127.0.0.1:{http.server_port}/index.html'
    print(url,flush=True)
    if '--no-open' not in sys.argv:webbrowser.open(url)
    try:http.serve_forever()
    except KeyboardInterrupt:pass
    finally:http.server_close()
