"""Typeset the Team 13 case study. The narrative refers to the supplied experiment."""
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from pathlib import Path
import json,pandas as pd,os
root=Path(__file__).resolve().parents[1];res=root/'results'
metrics=json.loads((res/'metrics.json').read_text());scores=metrics['scores']
audit=pd.read_csv(res/'doubles.csv')
for face,weight in [('TC','Light'),('Bold','Medium')]:
    pdfmetrics.registerFont(TTFont(face,os.getenv('RALLY_FONT',f'/System/Library/Fonts/STHeiti {weight}.ttc'),subfontIndex=0))
W,H=A4;c=canvas.Canvas(str(root/'docs'/'Report_ZH.pdf'),pagesize=A4)
c.setTitle('Badminton Detector｜羽球雙打影片的逐拍辨識與誤差分析');c.setAuthor('Team 13')
ink='#122D36';teal='#007869';mint='#E8F5EF';muted='#506873';line='#D8E4E4';blue='#2C6E82';pale='#F1F5F7';rust='#AF4E20'
def txt(x,y,s,n=10.5,color=ink,face='TC',align='l'):
    c.setFont(face,n);c.setFillColor(HexColor(color))
    size=pdfmetrics.stringWidth(s,face,n)
    x=x if align=='l' else (x-size/2 if align=='c' else x-size)
    if x<25 or x+size>W-24:print('check width',x,size,s)
    c.drawString(x,H-y,s)
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def rule(y):box(40,y,W-80,.65,line)
def para(y,text,w=513,n=10.5,lead=17,x=41,col=ink):
    import re
    buf=''
    for word in re.findall(r'[A-Za-z0-9_./%±+×-]+|.',text):
        if pdfmetrics.stringWidth(buf+word,'TC',n)>w-5 and word not in '。，、）】」；':
            txt(x,y,buf,n,col);y+=lead;buf=''
        buf+=word
    if buf:txt(x,y,buf,n,col)
    return y+lead
def page(num,name):
    txt(40,37,'BADMINTON DETECTOR',11,teal,'Helvetica-Bold');txt(194,37,'TEAM 13     /     MACHINE LEARNING',8.8,muted,'Helvetica')
    txt(555,37,name,10,teal,'Bold','r');rule(50)
    rule(792);txt(40,811,'BADMINTON MATCH VIDEO ANALYSIS',8.5,muted,'Helvetica-Bold');txt(555,811,f'{num:02}   /   05',9,muted,'Helvetica','r')
def title(s,y=92):txt(40,y,s,23,ink,'Bold')
def h(y,s):txt(40,y,s,14,teal,'Bold')
def table(top,headers,rows,widths,step=24,fs=10,em=-1):
    x=40
    for i,row in enumerate([headers]+rows):
        y=top+i*step
        box(x,y,sum(widths),step,ink if i==0 else (mint if i==em else (pale if i%2 else '#FFFFFF')))
        xx=x
        for j,(s,w) in enumerate(zip(row,widths)):
            face='Bold' if i==0 or i==em else 'TC'
            if pdfmetrics.stringWidth(str(s),face,fs)>w-9: print('narrow',s,w)
            txt(xx+7 if j==0 else xx+w/2,y+step*.5+fs*.34,str(s),fs,'#FFFFFF' if not i else (teal if i==em else ink),face,'l' if j==0 else 'c')
            xx+=w
    rule(top+(len(rows)+1)*step)
def source(y,n,name,link):
    txt(41,y,'['+str(n)+']',9,muted,'Helvetica')
    txt(61,y,name,9.3,blue,'TC')
    c.linkURL(link,(61,H-y-3,552,H-y+10),relative=0,thickness=0)
def finish():c.showPage()
page(1,'研究摘要')
txt(40,90,'羽球雙打影片的逐拍辨識與誤差分析',25,ink,'Bold')
txt(41,116,'Stroke recognition and error analysis in doubles badminton',13,teal,'Helvetica')
txt(41,145,'第 13 組    劉宇軒、李承軒、黃冠鈞、林柏郡、王紹誠、胡子新',11,muted)
para(182,'同一拍可能因為漏掉接觸時間、追錯球員，或球種模型判錯而得到不同結果。本研究用單打資料控制輸入條件，再用雙打轉播逐拍對照各階段，檢查一個正確的球種預測是否也對應到正確的球員。',n=11.2,lead=18)
c.drawImage(str(root/'assets/preview.jpg'),40,H-529,515,289.69)
para(548,'圖 1　原片 30.67 秒，近場 A2 起跳殺球。黃線是影像中的羽球路徑，右側標示四位球員腳點。畫面下方分列逐格複核和自動偵測結果。',n=9.3,lead=14,col=muted)
h(606,'研究結果')
para(633,'在 7 場保留單打的 6,002 拍上，已知擊球時間與場側時，姿態加軌跡模型的 Macro-F1 為 0.843，單用姿態為 0.662。七場的差值皆為正，改善幅度介於 0.140 與 0.197。')
para(686,'在同一場雙打的四段畫面中，14 個參考擊球有 11 個能配對到時間，10 個同時符合擊球者，6 個連球種也符合。系統漏掉兩次短發，另一次在快速平抽時失去球跡。這些案例支持保留人工複核功能。')
para(750,'解讀範圍　單打成績描述給定事件的分類能力。雙打結果只描述這支片段，尚無跨比賽、跨球館的可泛化估計。',n=10,col=teal)
finish()
page(2,'資料與方法')
title('以比賽為單位切分資料')
para(121,'ShuttleSet [1] 的原始標籤提供球種、擊球時間與球員座標。此處以指定版本 CSV 實際讀到的 44 場、3,683 回合、36,484 列為準。1,407 列未知球種保留為斷點，預測相鄰兩拍時不跨越斷點。')
para(186,'對照 Adapted-HitNet [2] 的逐幀姿態與羽球資料，以場次、局次、回合配對，第一拍加上 15 幀前置時間。排除 572 個缺軌跡的回合、174 個時間異常的回合，以及無法識別場側或球種的拍次，最後保留 37 場、2,785 回合、27,426 拍。')
table(249,['用途','場次','拍數','模型是否看過標籤'],[['訓練','25','17,955','更新權重'],['驗證','5','3,469','選擇訓練輪次'],['測試','7','6,002','只計算最終指標']],[115,76,93,231],22,10)
h(372,'如何把影片變成六類球種')
para(398,'1　取景與校正。將桌面錄影裁到比賽視窗，統一為 1280 × 720、每秒 30 幀。用綠色場地覆蓋率篩出全場鏡頭，點選雙打場外角，將球員腳點映到 6.10 × 13.40 公尺的平面。')
para(448,'2　追蹤。YOLO11s-Pose [3] 偵測球員，依前一幀位置與速度在各半場配對。TrackNetV3 [4] 每次處理 8 幀。球員空缺最多補 12 幀，羽球最多補 3 幀。兩人前後距離大於橫向距離時標為前後站位。')
para(510,'3　擊球與分類。擊球偵測器以手腕、肩膀及球路變化對四人打分，取間隔至少 8 幀的局部高峰。分類器以擊球前 8 幀到後 12 幀中的 11 個時間點為輸入，經兩層 Transformer 判定球種。')
para(575,'4　下一拍。以訓練集另加 7 場只有標籤的比賽，估計給定最近兩拍的球種分布，再用前一拍的條件分布平滑。只讀已發生的球種。球種辨識本身需要擊球後的畫面，因此適合賽後回看。')
h(641,'分類與訓練設定')
para(666,'18 種原始標籤合併成發球、網前球、高遠／挑球、平抽／推撲、殺球、切球。完整對照見 src/prepare.py。三個輸入版本使用相同切分與兩層四頭編碼器，隱藏維度 48，類別加權交叉熵，AdamW 初始學習率 0.002，批次 256，訓練 14 輪，依驗證集 Macro-F1 選模。')
para(752,'固定亂數種子 13。測試場次 ID 為 1、2、4、19、28、33、35。保留跨場的選手重複，因此只衡量跨比賽能力。',n=9.5,col=muted)
finish()
page(3,'單打實驗')
title('加入羽球軌跡，七場測試都改善')
para(121,'所有分類器在同一批單打擊球上比較。測試時已給定擊球時間與近遠場側，且允許使用擊球後 0.4 秒的畫面。Macro-F1 對六類等權平均，降低常見球種對比較的影響。')
rows=[]
for key,name in [('majority','多數類別'),('pose','只用姿態'),('ball','只用軌跡與場側'),('fusion','姿態與軌跡融合')]:
    s=scores[key];rows.append([name,f"{s['accuracy']:.2%}",f"{s['macro_f1']:.3f}"])
table(170,['分類器輸入','Accuracy','Macro-F1'],rows,[227,144,144],24,10.5,4)
h(325,'各場 Macro-F1')
txt(489,325,'●  姿態',10,muted,'TC','r');txt(550,325,'●  融合',10,teal,'TC','r')
by=pd.read_csv(res/'by_match.csv')
for i,r in enumerate(by.itertuples()):
    y=353+i*21
    txt(41,y,f'場次 {r.match:02d}',9.5,ink)
    x1=116+760*(r.pose-.5);x2=116+760*(r.fusion-.5)
    box(116,y-4,310,.6,line);box(x1,y-5,x2-x1,2,'#87C6B8')
    for x,value,col,direction in [(x1,r.pose,muted,-1),(x2,r.fusion,teal,1)]:
        c.setFillColor(HexColor(col));c.circle(x,H-y+4,3.6,fill=1,stroke=0)
        txt(x+8*direction,y-1,f'{value:.3f}',8.8,col,'Helvetica','r' if direction<0 else 'l')
    txt(550,y-1,f'+{r.gain:.3f}',10,teal,'Helvetica-Bold','r')
para(511,'圖 2　每列左端為只用姿態，右端為融合模型。每場提升值由未四捨五入的分數計算。',n=9.3,col=muted)
h(549,'最常混淆的是平抽與推撲')
para(574,'融合模型在發球與網前球的 F1 分別為 0.956 和 0.926。平抽／推撲為 0.622，為六類最低。在這類 859 拍中，有 179 拍被判成高遠／挑球，另有 119 拍被判成網前球。')
h(635,'下一拍預測仍需看第一順位')
table(651,['5,713 組相鄰球種','Top-1','Top-3'],[['訓練集全域頻率','35.85%','76.53%'],['最近兩拍條件分布','50.57%','95.36%']],[227,144,144],22,10,2)
para(742,'輸入為已知的歷史球種。六類中選前三本來就有較高命中機會，第一順位只有約一半正確。此分布不評估選擇某球種能否提高得分率。',n=10,col=muted)
finish()
page(4,'誤差歸因與跨域測試')
title('把漏拍、認錯人和球種誤判分開')
para(120,'雙打素材是使用者提供的 52.19 秒 BWF TV 螢幕錄影，沒有音軌。只在四段全場鏡頭中逐格判讀，第三段從回合中途開始。AI 逐格判讀出 14 筆參考，曾看過追蹤輸出，未經獨立複標，其中兩筆把握度低。')
table(177,['完整流程的累積條件','符合數','判讀方式'],[['自動模型提出候選','13','全場片段內含兩次誤報'],['配對到參考時間','11 / 14','容許 ±4 幀，一對一配對'],['時間與擊球者皆符合','10 / 14','一次認錯近場與遠場'],['再要求球種符合','6 / 14','四次配對成功但球種不同']],[184,94,237],23,10,4)
para(318,'時間偵測精確率為 11/13，召回率為 11/14。已配對的時間偏差中位數為 1 幀。固定參考時間、由模型選人時，球種符合 9/14。連擊球者也固定後為 8/14，顯示這幾筆資料的差值不能直接歸因於單一模組。')
h(387,'同一個分類器，改變追蹤輸入')
para(412,'在 6,002 拍單打測試上固定融合模型權重。對可用球點的水平與垂直座標各自加入標準差 18 像素的高斯雜訊，Macro-F1 從 0.843 降至 0.797。移除全部羽球座標降至 0.280，移除姿態則為 0.512。')
para(477,'以人工註記的球員位置對齊可見雙腳中心，整段骨架做同一平移，得分為 0.831。腳點修正無法消除關節估計或時間偏差。擾動實驗衡量輸入敏感度，尚無完整無誤的姿態與羽球真值可估計純分類錯誤。')
h(546,'直接量測追蹤與站位')
para(572,'雙打 14 拍中有 11 拍在參考時刻取得過濾後的球點。另選 15 幀清楚可見的羽球做影像座標對照，中位誤差 2.24 像素。這些可見幀經挑選，不能代表遮擋幀或整場定位誤差。')
para(623,'用參考擊球者的估計腳點與逐格判讀腳點對照，場地平面距離中位數為 0.13 公尺，含 2 筆插值。兩隊站位共 28 次判斷中有 24 次一致，缺測列入錯誤。跳躍會扭曲投影，腳點距離不能當成球拍接觸點誤差。')
h(694,'單打模型移到雙打會發生什麼')
para(721,'同側兩人交叉、前排遮擋，以及較多平抽，可能改變特徵分布。這支短片含 5 拍平抽／推撲，固定時間與人選後這一類僅 1 拍符合。樣本又小又集中，應保留複核步驟，再以不同賽事與機位進行獨立複標。')
finish()
page(5,'逐拍核對與資料來源')
title('從原片時間追查每一筆判斷')
para(117,'「固定輸入」使用參考時間與球員，保留機器追蹤的關節和球點。「自動」包含找拍及選人。時間為原始錄影秒數。A 為近場，B 為遠場，編號依片段重設。星號代表低把握度。',n=10)
data=[]
for _,r in audit.iterrows():
    actual='漏拍' if pd.isna(r.detected_hitter) else r.detected_hitter+' '+r.detected_type
    data.append([f"{r['clip']:02d}    {r.seconds:.2f}",r.reference_hitter+' '+r.reference_type+('*' if r.certainty=='low' else ''),actual,r.at_ref_type])
table(153,['回合    秒數','逐格參考','自動','固定輸入球種'],data,[94,150,143,128],18.8,9.4)
h(466,'兩個可重播的判讀案例')
para(491,'29.03 秒，遠場 B1 將球挑高，自動流程選到近場 A1，球種仍然符合。17.07 秒，系統找到正確球員，換回參考時間後仍將推球判成網前球。後者應檢查輸入軌跡與分類器，單靠調整擊球時間無法修正。')
h(548,'實作界線與重現')
para(573,'本版以半場位置與速度配對球員，未使用 ByteTrack。可對齊的單打資料含座標與姿態，缺少相同切分的原始影片，因此未執行 VideoMAE 比較。回放經另外裁去空檔，完整候選另存於 candidates.csv。')
para(632,'各場切分、訓練曲線、測試預測、混淆矩陣和雙打逐拍紀錄收在 results。依 README 重跑可核對結果。手機錄影只供參考介面配置，未用於訓練或計分。',n=10,col=muted)
h(685,'資料與模型來源')
source(705,1,'Wang et al. (KDD 2023). ShuttleSet · 逐拍標註與場次索引','https://github.com/wywyWang/CoachAI-Projects/tree/45517f7d4cb936b03f3eabf939cc7959d39226fe/ShuttleSet')
source(724,2,'Adapted-HitNet · data_pad15.zip · 公開姿態與軌跡特徵','https://github.com/raneeng/Adapted-HitNet/releases/tag/data-2026-11-19')
source(743,3,'Ultralytics. YOLO11s-Pose · 雙打影片關節點','https://docs.ultralytics.com/models/yolo11/')
source(762,4,'Chen & Wang (MMAsia 2023). TrackNetV3 · ONNX 轉換版本','https://huggingface.co/jinergenkai/badminton-analysis-web')
finish();c.save()
