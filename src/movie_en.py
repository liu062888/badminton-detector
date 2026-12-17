"""Render a silent 0.5x analysis replay with brief contact-frame holds."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import cv2, json, numpy as np, subprocess, sys, os
from functools import lru_cache
base=Path(__file__).resolve().parents[1]
doc=json.loads((base/'assets/match.js').read_text().split('=',1)[1].rstrip(';'))
names=['Serve','Net shot','Clear / lift','Drive / push','Smash','Drop']
forms={'前後':'Front and back','左右':'Side by side','缺測':'Missing'}
dark='#08131b';card='#10242e';mute='#a1bac4';white='#f4fbfa';bright='#d3f973';yellow='#ffef63';colors=['#ffa766','#61e4ee']
@lru_cache(None)
def ft(n,bold=False):
    default='/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else '/System/Library/Fonts/Supplemental/Arial.ttf'
    return ImageFont.truetype(os.environ.get('RALLY_FONT',default),n)
def drawframe(img,c,i):
    page=Image.new('RGB',(1600,900),dark);d=ImageDraw.Draw(page)
    def text(x,y,s,n=24,col=white,align='lm',bold=False):
        d.text((x,y),str(s),fill=col,font=ft(n,bold),anchor=align)
    def line(x,y,u,v,color,w=2):
        d.line((x,y,u,v),fill=color,width=w)
    def marker(x,y,title,color,r,filled=True):
        d.ellipse((x-r,y-r,x+r,y+r),fill=color if filled else dark,outline=dark if filled else color,width=2)
        text(x,y-1,title,int(r*.99),dark if filled else white,'mm',True)
    def rect(x,y,u,v,fill=card,r=16):d.rounded_rectangle((x,y,u,v),radius=r,fill=fill)
    t=c['tracks'][i];f=t['f'];shots=c['shots'];si=sum(e['f']<=f for e in shots)-1
    s=shots[si] if si>=0 else None
    text(38,45,'Badminton Detector',31,bright,bold=True);text(365,46,'Doubles replay',22,white,bold=True)
    text(594,47,'TEAM 13    /    BWF TV    /    0.5×',18,mute)
    text(1151,46,'Source   %05.2f s    ·    F%d'%(f/30,f),21,mute,'rm')
    text(1210,46,'Rally %02d / 04'%c['id'],28,white,bold=True)
    for j in range(4):rect(1418+37*j,40,1444+37*j,51,bright if j==c['id']-1 else '#294351',5)
    x0,y0=38,90;w=1120;h=630
    page.paste(Image.fromarray(cv2.cvtColor(cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)),(x0,y0))
    def vid(pt):return (x0+pt[0]*.875,y0+pt[1]*.875)
    for j in range(max(1,i-22),i+1):
        p,q=c['tracks'][j-1]['ball'],c['tracks'][j]['ball']
        if p and q:line(*vid(p),*vid(q),yellow,max(1,5-(i-j)//5))
    if t['ball']:
        x,y=vid(t['ball']);d.ellipse((x-11,y-11,x+11,y+11),outline=yellow,width=3)
        if t['detected']:d.ellipse((x-3,y-3,x+3,y+3),fill=yellow)
    for j,p in enumerate(t['feet']):
        if p:
            x,y=vid(p);marker(x,min(y+12,701),doc['players'][j],colors[j//2],17,t['measured'][j])
    rect(51,103,197,145,dark,9);text(124,124,'Tracked' if t['detected'] else ('Interpolated' if t['ball'] else 'Missing'),21,yellow if t['ball'] else mute,'mm')
    rect(1180,90,1562,720)
    text(1205,123,'Formation',25,bold=True);text(1536,123,'Foot positions',18,mute,'rm')
    text(1206,167,'B   Far',20,colors[1],bold=True);text(1536,167,forms[t['form'][1]],21,colors[1],'rm')
    text(1206,680,'A   Near',20,colors[0],bold=True);text(1536,680,forms[t['form'][0]],21,colors[0],'rm')
    def mp(p):return 1371+(p[0]-3.05)*33.4,424+(p[1]-6.7)*33.4
    edge='#b5d9cd'
    d.rectangle((*mp([0,0]),*mp([6.1,13.4])),fill='#106455',outline=edge,width=2)
    for x in [.46,5.64]:line(*mp([x,0]),*mp([x,13.4]),edge,2)
    for y in [.76,4.72,8.68,12.64]:line(*mp([0,y]),*mp([6.1,y]),edge,2)
    for y,u in [(0,4.72),(8.68,13.4)]:line(*mp([3.05,y]),*mp([3.05,u]),edge,2)
    line(*mp([-.22,6.7]),*mp([6.32,6.7]),white,4)
    for j,p in enumerate(t['court']):
        if p:
            for k in range(max(1,i-17),i+1):
                q,r=c['tracks'][k-1]['court'][j],c['tracks'][k]['court'][j]
                if q and r:line(*mp(q),*mp(r),colors[j//2],3)
            marker(*mp(p),doc['players'][j],colors[j//2],17,t['measured'][j])
    # The two output streams remain distinct even if their labels happen to agree.
    rect(38,740,1562,874)
    text(61,776,'Frame review',19,mute);text(420,776,'Model prediction',19,mute);text(910,776,'Next stroke from reviewed labels   /   Singles model',19,mute)
    if s:
        text(61,826,'%02d    %s    %s'%(si+1,s['hitter'],names[s['label']]),29,white,bold=True)
        g=s['auto']
        compare=g['hitter']+'    '+names[g['pred']] if g else 'No detection'
        text(420,826,compare,28,bright if g and g['pred']==s['label'] and g['hitter']==s['hitter'] else colors[0],bold=True)
        for m,(key,p) in enumerate(s['reviewNext']):
            x=910+207*m;text(x,814,names[key],20);text(x+178,814,f'{p:.0%}',20,bright,'rm')
            rect(x,840,x+178,847,'#3b515b',3);rect(x,840,x+max(2,int(p*178)),847,bright,3)
    else:
        text(61,826,'Rally in progress' if c.get('partial') else 'Ready to serve',25)
        text(420,826,'Waiting for contact',24,mute);text(910,826,'Top three predictions after contact',22,mute)
    line(38,729,1158,729,'#30444e',4);line(38,729,38+1120*i/(len(c['tracks'])-1),729,bright,4)
    for u in shots:
        x=38+1120*(u['f']-c['a'])/(len(c['tracks'])-1);d.ellipse((x-5,724,x+5,734),fill=white)
    return page
def render(dst):
    cap=cv2.VideoCapture(str(base/'assets/court.mp4'))
    cmd=['ffmpeg','-y','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1600x900','-framerate','30','-i','-','-an','-c:v','libx264','-threads','4','-crf','17','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(dst)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for c in doc['clips']:
        print('Rendering clip',c['id'],flush=True)
        for i,t in enumerate(c['tracks']):
            ok,img=cap.read()
            if not ok:raise ValueError('Video and timeline differ')
            page=drawframe(img,c,i)
            raw=page.tobytes()
            for _ in range(26 if any(s['f']==t['f'] for s in c['shots']) else 2):proc.stdin.write(raw)
    proc.stdin.close();cap.release()
    if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
if __name__=='__main__':render(sys.argv[1] if len(sys.argv)>1 else base/'demo'/'Demo_EN.mp4')
