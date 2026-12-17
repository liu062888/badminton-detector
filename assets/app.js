'use strict';
const $=id=>document.getElementById(id), v=$('film'), ctx=$('overlay').getContext('2d'), court=$('court').getContext('2d');
const colors=['#ffac71','#6ce0ee'], lime='#d3f973', yellow='#ffec64';
let data=window.MATCH, mode='review', active=-1, last='', current=0, shots=[], stopAt=-1;
const pad=n=>String(n).padStart(2,'0');
const time=f=>pad(Math.floor(f/1800))+':'+(f%1800/30).toFixed(2).padStart(5,'0');
const pct=n=>(100*n).toFixed(1)+'%';
const total=()=>data.clips.reduce((sum,c)=>sum+c.b-c.a,0);
const clipAt=f=>data.clips.findLastIndex(c=>f>=c.start);
const strokes=c=>mode==='review'?c.shots:c.raw;
function seek(f){v.currentTime=Math.min(total()-1,Math.max(0,f))/30;stopAt=-1;draw(true)}
function toggle(){stopAt=-1;if(v.paused){if(v.ended)v.currentTime=0;v.play().catch(()=>{$('det').textContent='影片載入失敗'})}else v.pause()}
function init(){
  mode=data.reviewed?'review':'auto'; $('modes').hidden=!data.reviewed;
  $('reviewText').hidden=!data.reviewed; $('credit').hidden=!data.reviewed;
  $('tabs').replaceChildren();active=-1;last='';
  data.clips.forEach((c,i)=>{let b=document.createElement('button'); b.textContent='回合 '+pad(i+1);b.onclick=()=>{v.pause();seek(c.start)};$('tabs').append(b)});
  v.playbackRate=Number($('speed').value); setMode(mode)
}
function setMode(which){
  mode=which;active=-1;last='';
  ['auto','review'].forEach(k=>$(k).classList.toggle('active',mode===k));
  shots=data.clips.flatMap(c=>strokes(c).map(s=>s.f-c.a+c.start));
  $('dots').innerHTML=shots.map(f=>'<i style="left:'+pct(f/total())+'"></i>').join(''); draw(true)
}
function change(by){
  let f=by>0?shots.find(t=>t>current+1):shots.findLast(t=>t<current-1);
  v.pause();seek(f??(by>0?total()-1:0))
}
function dot(c,x,y,r,color,solid=true){
  c.beginPath();c.arc(x,y,r,0,2*Math.PI);c.lineWidth=3;c.strokeStyle=solid?'#08151b':color;
  if(solid){c.fillStyle=color;c.fill()}c.stroke()
}
function line(c,x,y,u,w,color,width){
  c.strokeStyle=color;c.lineWidth=width;c.lineCap='round';c.beginPath();c.moveTo(x,y);c.lineTo(u,w);c.stroke()
}
function text(c,s,x,y,size,color){c.font='bold '+size+'px -apple-system,Arial,sans-serif';c.textAlign='center';c.textBaseline='middle';c.fillStyle=color;c.fillText(s,x,y)}
function paint(c,ix){
  const r=c.tracks[ix], h=court;
  ctx.clearRect(0,0,1280,720);h.clearRect(0,0,500,800);
  const map=pt=>[250+(pt[0]-3.05)*54,400+(pt[1]-6.7)*54];
  h.fillStyle='#126055';h.fillRect(85,38,330,724);
  h.strokeStyle='#96cec1';h.lineWidth=2;h.strokeRect(85,38,330,724);
  for(const x of [110,390])line(h,x,38,x,762,'#96cec1',2);
  for(const y of [79,293,507,721])line(h,85,y,415,y,'#96cec1',2);
  line(h,250,38,250,293,'#96cec1',2);line(h,250,507,250,762,'#96cec1',2);line(h,72,400,428,400,'#ecf6e8',5);
  for(let j=Math.max(1,ix-21);j<=ix;j++){
    const t=c.tracks[j],p=c.tracks[j-1],alpha=1-(ix-j)/23;
    if($('show').checked && t.ball && p.ball){
      ctx.globalAlpha=alpha;line(ctx,...p.ball,...t.ball,yellow,4);ctx.globalAlpha=1;
    }
    t.court.forEach((pt,i)=>{if(pt&&p.court[i]){h.globalAlpha=.65*alpha;line(h,...map(p.court[i]),...map(pt),colors[i>>1],6);h.globalAlpha=1}})
  }
  r.court.forEach((pt,i)=>{
    if(!pt)return; const id=data.players[i], col=colors[i>>1],[x,y]=map(pt),[a,b]=r.feet[i];
    dot(h,x,y,27,col,r.measured[i]);text(h,id,x,y,25,r.measured[i]?'#071219':'white');
    if($('show').checked){dot(ctx,a,b+12,18,col,r.measured[i]);text(ctx,id,a,b+12,17,r.measured[i]?'#08171d':'white')}
  });
  if($('show').checked&&r.ball){
    dot(ctx,...r.ball,11,yellow,false);dot(ctx,...r.ball,4,yellow,r.detected)
  }
  $('near').textContent=r.form[0];$('far').textContent=r.form[1];
  $('det').textContent=r.ball?(r.detected?'● 羽球定位':'○ 短暫插值'):'羽球缺測';
  $('det').style.color=r.ball?yellow:'#97acb7'
}
function listing(c){
  $('partial').textContent=(c.partial?'中途切入 · ':'')+strokes(c).length+' 拍';
  $('list').replaceChildren();
  strokes(c).forEach((s,i)=>{
    let b=document.createElement('button');b.className='item';
    let ref=mode==='review', cls=ref?s.label:s.pred;
    const status=ref?(!s.auto?'漏拍':s.auto.hitter!==s.hitter?'球員不同':s.auto.pred!==cls?'球種不同':'一致'):pct(s.confidence);
    b.innerHTML='<span class="num">'+pad(i+1)+'</span><span class="mono">'+time(s.f)+'</span><b class="'+s.hitter[0].toLowerCase()+'">'+s.hitter+'</b><b>'+data.classes[cls]+'</b><em>'+status+'</em>';
    b.onclick=()=>{v.pause();seek(c.start+s.f-c.a)};$('list').append(b)
  });
  if(!strokes(c).length)$('list').textContent='本段未找到符合門檻的擊球。'
}
function detail(c,i){
  [...$('list').children].forEach((b,k)=>b.classList.toggle('selected',i===k));
  const s=strokes(c)[i],ref=mode==='review';
  $('shot').textContent=i<0?'等待擊球':'第 '+(i+1)+' 拍';
  $('origin').textContent=ref?'逐格複核':'模型輸出';
  if(!s){$('verdict').innerHTML='<p>播放影片或選取左側的擊球紀錄。</p>';$('suggest').replaceChildren();return}
  let label=data.classes[ref?s.label:s.pred];
  let note=ref?s.note:'偵測分數 '+s.score.toFixed(2)+'，球種分數 '+pct(s.confidence);
  let compare=ref?'<p>固定時間與球員後，模型判為'+data.classes[s.pred]+'（'+pct(s.confidence)+'）。</p>':'';
  let pipeline=ref?'<p>自動偵測　'+(s.auto?time(s.auto.f)+' · '+s.auto.hitter+' · '+data.classes[s.auto.pred]:'這一拍未被偵測到')+'</p>':'';
  $('verdict').innerHTML='<div class="large"><span class="'+s.hitter[0].toLowerCase()+'">'+s.hitter+'</span>　'+label+'</div><p>'+note+'</p>'+pipeline+compare;
  const next=ref?s.reviewNext:s.next;
  $('suggest').innerHTML='<small>下一拍機率估計 · 單打模型</small>'+next.map(([k,p])=>'<div class="forecast"><span>'+data.classes[k]+'</span><div class="bar"><i style="width:'+pct(p)+'"></i></div><div class="mono">'+pct(p)+'</div></div>').join('')
}
function draw(force){
  const f=Math.min(total()-1,Math.max(0,Math.floor(v.currentTime*30+.001)));
  if(!force&&current===f&&last)return;current=f;
  const k=clipAt(f),c=data.clips[k], ix=f-c.start, r=c.tracks[ix];if(!r)return;
  if(k!==active){
    active=k;[...$('tabs').children].forEach((b,j)=>b.classList.toggle('active',j===k));listing(c)
  }
  const i=strokes(c).findLastIndex(s=>s.f<=r.f);
  if(last!==k+'-'+i||force){last=k+'-'+i;detail(c,i)}
  $('seek').value=f*10000/(total()-1);$('progress').style.width=pct(f/(total()-1));
  $('clock').textContent='原片 '+time(r.f)+' · F'+r.f;
  paint(c,ix)
}
function loop(){if(!v.paused)draw(false);requestAnimationFrame(loop)}
v.onpause=()=>{$('play').textContent='▶';$('big').hidden=current>1;draw(true)};
v.onplay=()=>{$('play').textContent='Ⅱ';$('big').hidden=true};
v.onseeked=()=>{$('big').hidden=current>1||!v.paused;draw(true)};
$('play').onclick=toggle;document.querySelector('.stage').onclick=toggle;
$('prev').onclick=()=>change(-1);$('next').onclick=()=>change(1);
$('review').onclick=()=>setMode('review');$('auto').onclick=()=>setMode('auto');
$('show').onchange=()=>draw(true);$('speed').onchange=()=>v.playbackRate=Number($('speed').value);
$('seek').oninput=e=>seek(Math.round(e.target.value*(total()-1)/10000));
document.onkeydown=e=>{
  if($('dialog').open||/INPUT|SELECT/.test(e.target.tagName))return;
  if(e.key===' '){e.preventDefault();toggle()}
  if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();change(e.key==='ArrowLeft'?-1:1)}
  if(e.key===','||e.key==='.'){v.pause();seek(current+(e.key===','?-1:1))}
};
$('export').onclick=()=>{
  let rows=[['clip','source_frame','source_seconds','mode','hitter','type','model_class','model_score','near','far','next_top3']];
  data.clips.forEach(c=>strokes(c).forEach(s=>{
    let t=c.tracks[s.f-c.a];
    rows.push([c.id,s.f,(s.f/30).toFixed(3),mode,s.hitter,data.classes[mode==='review'?s.label:s.pred],data.classes[s.pred],s.confidence,...t.form,(mode==='review'?s.reviewNext:s.next).map(([i,p])=>data.classes[i]+' '+pct(p)).join(' | ')])
  }));
  let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\uFEFF'+rows.map(r=>r.join(',')).join('\r\n')],{type:'text/csv'}));a.download='badminton-detector-'+mode+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
};
const cal=$('cal'),cc=cal.getContext('2d'),pv=$('preview');let corners=[],src;
$('upload').onclick=async()=>{
  v.pause();$('dialog').showModal();let ready=false;
  if(location.protocol==='http:')try{ready=(await(await fetch('/api/status')).json()).ready}catch{}
  $('hint').textContent=ready?'在本機處理固定機位影片。建議使用短片，僅限自己有權分析的內容。':'目前為離線回看模式。雙擊專案內的「啟動分析.command」後，在開啟的本機網頁匯入影片。';
  $('importer').hidden=!ready
};
function calibration(){cc.drawImage(pv,0,0,1280,720);corners.forEach(([x,y],i)=>{dot(cc,x,y,16,lime);text(cc,i+1,x,y,19,'black')});$('run').disabled=corners.length!==4}
$('file').onchange=()=>{const file=$('file').files[0];if(!file)return;corners=[];$('inputs').hidden=false;if(src)URL.revokeObjectURL(src);src=URL.createObjectURL(file);pv.src=src;pv.onloadeddata=calibration;pv.onseeked=()=>{corners=[];calibration()};pv.onpause=calibration;pv.onerror=()=>$('msg').textContent='預覽失敗。請使用瀏覽器支援的 H.264 MP4。'};
cal.onclick=e=>{if(corners.length>=4)return;const r=cal.getBoundingClientRect();corners.push([Math.round((e.clientX-r.left)*1280/r.width),Math.round((e.clientY-r.top)*720/r.height)]);calibration()};
$('reset').onclick=()=>{corners=[];calibration()};
$('run').onclick=async()=>{
  const btn=$('run');btn.disabled=true;$('msg').textContent='正在分析影片。請保留本機伺服器視窗。';
  try{
    let body=await fetch('/api/analyze?corners='+encodeURIComponent(JSON.stringify(corners))+'&green='+Number($('green').checked),{method:'POST',headers:{'X-Badminton-Detector':'1','Content-Type':'application/octet-stream'},body:$('file').files[0]});
    const obj=await body.json();if(!obj.clips)throw Error(obj.error||'影片無法分析');
    v.pause();data=obj;v.src=obj.url;$('title').textContent='本機影片回放';$('msg').textContent='';$('dialog').close();init();seek(0)
  }catch(err){$('msg').textContent=err.message}finally{btn.disabled=false}
};
init();loop();
