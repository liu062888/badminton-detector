"""Recompute the four demo views from the supplied desktop recording."""
from pathlib import Path
import tempfile,sys,json,shutil
import pandas as pd
from vision import normalize,select_views,analyze
from replay import D,A,build,trim
from audit import audit
def main(src):
    spans=json.loads((D/'spans.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'full.mp4'
        normalize(src,path,'2090:1176:32:206')
        views=select_views(path)
        if views!=[r['view'] for r in spans]:
            raise ValueError(f'Unexpected shot boundaries {views}. Use the original MOV or import a new clip from the web interface.')
        detections=Path(tmp)/'raw.json'
        rows=analyze(path,views,detections)
        doc=build(rows,spans,review=pd.read_csv(D/'review.csv'))
        trim(path,spans,A/'court.mp4')
        shutil.copyfile(detections,D/'detections.json')
        (A/'match.js').write_text('window.MATCH='+json.dumps(doc,ensure_ascii=False,separators=(',',':'))+';')
    audit()
if __name__=='__main__':main(sys.argv[1])
