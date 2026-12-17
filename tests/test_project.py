import json, unittest, sys, io
from pathlib import Path
import cv2,numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from learn import restore,infer,features,metrics,R,D
from tracking import project,matrix,fill_short
from vision import COURT
from server import Handler
from replay import build

class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.log=json.loads((R/'metrics.json').read_text())
        cls.doc=json.loads((ROOT/'assets/match.js').read_text().split('=',1)[1].rstrip(';'))
    def test_match_separation(self):
        ids=[set(x) for x in self.log['matches'].values()]
        self.assertFalse((ids[0]&ids[1])|(ids[0]&ids[2])|(ids[1]&ids[2]))
        self.assertEqual(sum(map(len,ids)),37)
        self.assertFalse(set(self.log['extra_forecast_train'])&(ids[1]|ids[2]))
        df=pd.read_csv(D/'windows.csv')
        self.assertEqual([int(df.match.isin(q).sum()) for q in ids],self.log['counts'])
        self.assertFalse(df.duplicated(['rally','i']).any())
    def test_checkpoints_on_heldout(self):
        df=pd.read_csv(D/'windows.csv');te=df.match.isin(self.log['matches']['test']).values
        z=np.load(D/'windows.npz',allow_pickle=False)
        x=features(z['pose'][te],z['ball'][te],df.near[te])
        table=pd.read_csv(R/'test_predictions.csv')
        for key,arr in x.items():
            result=infer(restore(key),arr).argmax(1)
            np.testing.assert_array_equal(result,table[key])
            for metric,value in metrics(df['class'][te],result).items():
                self.assertAlmostEqual(self.log['scores'][key][metric],value)
    def test_corners(self):
        np.testing.assert_allclose(project(COURT,matrix(COURT)),[[0,0],[6.1,0],[0,13.4],[6.1,13.4]],atol=1e-4)
    def test_gap_length(self):
        values=np.array([1,0,3,0,0,0,0,8.])
        np.testing.assert_allclose(fill_short(values,values>0,3),[1,2,3,0,0,0,0,8])
    def test_sync(self):
        v=cv2.VideoCapture(str(ROOT/'assets/court.mp4'))
        self.assertTrue(v.isOpened());frame=0
        for c in self.doc['clips']:
            self.assertEqual(c['start'],frame)
            self.assertEqual([r['f'] for r in c['tracks']],list(range(c['a'],c['b'])))
            for s in c['shots']+c['raw']:
                self.assertTrue(c['a']<=s['f']<c['b'])
                self.assertAlmostEqual(sum(s['probs']),1,places=4)
                self.assertEqual(len(s['next']),3)
            frame+=len(c['tracks'])
        self.assertEqual(frame,int(v.get(cv2.CAP_PROP_FRAME_COUNT)));v.release()
    def test_doubles_replay_without_reference(self):
        rows=json.loads((D/'detections.json').read_text())
        doc=build(rows,json.loads((D/'spans.json').read_text()))
        self.assertFalse(doc['reviewed'])
        for q,ref in zip(doc['clips'],self.doc['clips']):
            self.assertEqual([(s['f'],s['hitter'],s['pred']) for s in q['shots']],[(s['f'],s['hitter'],s['pred']) for s in ref['raw']])
    def test_cumulative_errors(self):
        a=pd.read_csv(R/'doubles.csv');c=pd.read_csv(R/'candidates.csv')
        self.assertEqual([len(a),len(c),int(c.matched.sum()),int(a.correct_hitter.sum()),int(a.correct_all.sum())],[14,13,11,10,6])
        self.assertTrue((a.correct_all<=a.correct_hitter).all() and (a.correct_hitter<=a.correct_event).all())
    def test_home_and_video_ranges(self):
        class Sock:
            def __init__(self,req):self.req=req;self.res=bytearray()
            def makefile(self,*args):return io.BytesIO(self.req)
            def sendall(self,data):self.res.extend(data)
        for path,status in [('/',200),('/index.html',200),('/assets/court.mp4',206),('/api/status',200)]:
            sock=Sock(f'GET {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nRange: bytes=30-59\r\n\r\n'.encode())
            Handler(sock,('127.0.0.1',1),None,directory=str(ROOT))
            head,body=bytes(sock.res).split(b'\r\n\r\n',1)
            self.assertIn(str(status).encode(),head.splitlines()[0])
            if status==206:self.assertEqual(body,(ROOT/'assets/court.mp4').read_bytes()[30:60])
            if path=='/':self.assertIn(b'Badminton Detector',body)
if __name__=='__main__':unittest.main()
