"""把網站整理成一個可以直接部署的資料夾 Final Project/site/。
  index.html      外框（單打 / 雙打 / 上傳影片 / 實驗結果），雙打畫面直接在這頁
  detector.html   單打與實驗結果（放在外框的框架裡）
  matches/        單打 8 場（每場都用另外 7 場訓練的模型）
  dmatches/       雙打 2 場（組員的 DShuttleNet 模型）
  upload.html     上傳影片分析（之後加入）
用法：python3 build_site.py
"""
import os, re, shutil
HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(HERE, "web")):        # 在 repo 的 website/ 裡執行：原始檔在 website/web，雙打頁在 ../doubles_training/web
    FP, REPO = HERE, None
    DBL = os.path.join(HERE, "..", "doubles_training", "web")
else:                                               # 在 Final Project/experiments_v2 裡執行
    FP = os.path.dirname(HERE)
    REPO = os.path.join(FP, "badminton-detector", "website")
    DBL = os.path.join(FP, "badminton-detector", "doubles_training", "web")
SITE = os.path.join(FP, "site")
os.makedirs(os.path.join(SITE, "matches"), exist_ok=True)
os.makedirs(os.path.join(SITE, "dmatches"), exist_ok=True)

# 1. 單打頁與資料
shutil.copyfile(os.path.join(FP, "web", "detector.html"), os.path.join(SITE, "detector.html"))
for f in os.listdir(os.path.join(FP, "web", "matches")):
    shutil.copyfile(os.path.join(FP, "web", "matches", f), os.path.join(SITE, "matches", f))

# 2. 雙打資料
for f in os.listdir(os.path.join(DBL, "matches")):
    s = open(os.path.join(DBL, "matches", f), encoding="utf-8").read().replace("\r\n", "\n")
    open(os.path.join(SITE, "dmatches", f), "w", encoding="utf-8").write(s)

# 3. 外框：組員的雙打頁
s = open(os.path.join(DBL, "index.html"), encoding="utf-8").read().replace("\r\n", "\n")
single = open(os.path.join(SITE, "detector.html"), encoding="utf-8").read()

def block(src, start, end):
    a = src.index(start); b = src.index(end, a); return a, b

# 3a. 逐拍列表與每一拍的分析：直接用單打頁的同一份程式（預測／判斷切換、答案用最大的字）
a, b = block(s, "  function list() {", "  function step(i)")
na, nb = block(single, "  let mode = ", "  function step(i)")
s = s[:a] + single[na:nb] + s[b:]
CSS_NEW = ".predline{border-top:1px solid var(--line);margin-top:14px;padding-top:4px}\n.shots .row .mode{margin-left:16px;padding:3px}.shots .row .mode button{padding:6px 18px;font-size:15px}\n.noans{color:var(--muted)!important}.detail .large.noans{font-size:24px}\n.hint{margin:-2px 0 6px;color:var(--muted);font-size:13px}.detail .forecast>span:first-child{width:150px}.forecast .bar i{background:#4f646d}.forecast.top .bar i{background:#9fb3ba}.forecast.top.hit .bar i{background:var(--lime)}.forecast.top.miss .bar i{background:var(--bad)}.forecast .tag{font-style:normal;font-size:11px;font-weight:700;color:#0b1a1f;background:var(--lime);border-radius:4px;padding:1px 5px;margin-left:4px;vertical-align:2px}"
assert CSS_NEW in single
s = s.replace(".nverdict .npct{font-size:17px!important;color:var(--lime)!important;font-weight:700}", ".nverdict .npct{font-size:17px!important;font-weight:700}\n" + CSS_NEW)
assert CSS_NEW in s

# 3b. 選單
old_nav = '<div class="seg" id="nav"><button data-v="singles">單打</button><button data-v="match" class="active">雙打</button><button data-v="sresults">單打實驗結果</button><button data-v="results">雙打實驗結果</button></div>'
assert old_nav in s
s = s.replace(old_nav, '<div class="seg" id="nav"><button data-v="singles" class="active">單打</button><button data-v="match">雙打</button><button data-v="upload">上傳影片</button><button data-v="sresults">實驗結果</button></div>')

# 3c. 路徑
s = s.replace('<script src="matches/index.js"></script>', '<script src="dmatches/index.js"></script>')
s = s.replace("document.write('<script src=\"matches/' + KEY + '.js\"><\\/script>');", "document.write('<script src=\"dmatches/' + KEY + '.js\"><\\/script>');")
s = s.replace('SPAGE = "../../singles_fullmatch/web/detector.html"', 'SPAGE = "detector.html"')
assert 'dmatches/index.js' in s and "dmatches/' + KEY" in s and 'SPAGE = "detector.html"' in s

# 3d. 一打開先看單打（也可用 ?v=match / ?v=sresults 直接開某一頁）
s = s.replace("pick(D.rallies[0].id);\n</script>", "pick(D.rallies[0].id);\ngo(new URLSearchParams(location.search).get(\"v\") || \"singles\");\n</script>")
s = s.replace('let VIEW = "match";', 'let VIEW = "singles";')
s = s.replace("<title>雙打 · Badminton Detector</title>", "<title>Badminton Detector · 羽球比賽影片分析</title>")

# 3e. 雙打換比賽時留在雙打；判斷和預測的 ✓ ✕ 文字寫清楚（和單打一致）
s = s.replace('location.search = "?m=" + b.dataset.k', 'location.search = "?v=match&m=" + b.dataset.k')
assert '?v=match&m=' in s

# 3f. 雙打切換訓練／測試比賽時不重新整理網頁：兩場資料一開始都載入，切換時只換資料、影片和畫面
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
rep("""const KEY = (window.MATCH_LIST.find(m => m.key === new URLSearchParams(location.search).get("m")) || window.MATCH_LIST[0]).key;
document.write('<script src="dmatches/' + KEY + '.js"><\\/script>');""",
"""let KEY = (window.MATCH_LIST.find(m => m.key === new URLSearchParams(location.search).get("m")) || window.MATCH_LIST[0]).key;
document.write('<script src="dmatches/' + KEY + '.js"><\\/script>');""")
rep('const D = window.MATCH_DATA, CLS = D.classes, PL = ["A", "B", "C", "D"];', 'window.DM = { [KEY]: window.MATCH_DATA };\nlet D = window.DM[KEY], CLS = D.classes; const PL = ["A", "B", "C", "D"];')
rep("const TN = { A: `${D.names.A} / ${D.names.B}`, B: `${D.names.C} / ${D.names.D}` };", "let TN = { A: `${D.names.A} / ${D.names.B}`, B: `${D.names.C} / ${D.names.D}` };")
rep("const H = D.px_from_m;", "let H = D.px_from_m;")
rep('      Object.defineProperty(V, "currentTime",', '      V._yt = p;\n      Object.defineProperty(V, "currentTime",')
rep("""$("sTitle").textContent = `${TN.A} vs ${TN.B}`;
$("sSub").textContent = `${D.title}・${D.rallies.length} 個回合・這場球種準確率 ${(D.accuracy * 100).toFixed(1)}%（${D.scored} 拍）`;
$("sMatch").innerHTML = window.MATCH_LIST.map(m => `<button data-k="${m.key}" class="${m.key === KEY ? "active" : ""}">${m.role}</button>`).join("");
$("sMatch").querySelectorAll("button").forEach(b => b.onclick = () => { if (b.dataset.k !== KEY) location.search = "?v=match&m=" + b.dataset.k; });""",
"""function header() {
  $("sTitle").textContent = `${TN.A} vs ${TN.B}`;
  $("sSub").textContent = `${D.title}・${D.rallies.length} 個回合・這場球種準確率 ${(D.accuracy * 100).toFixed(1)}%（${D.scored} 拍）`;
  $("sMatch").innerHTML = window.MATCH_LIST.map(m => `<button data-k="${m.key}" class="${m.key === KEY ? "active" : ""}">${m.role}</button>`).join("");
  $("sMatch").querySelectorAll("button").forEach(b => b.onclick = () => { if (b.dataset.k !== KEY) switchMatch(b.dataset.k); });
}
header();
/* 換比賽：不重新載入網頁，只換資料與影片（YouTube 播放器沿用同一個，換影片就好） */
function switchMatch(k) {
  if (!window.DM[k]) {               // 另一場的資料第一次用到時才下載
    const sc = document.createElement("script"); sc.src = "dmatches/" + k + ".js";
    sc.onload = () => { window.DM[k] = window.MATCH_DATA; switchMatch(k); }; document.head.appendChild(sc); return;
  }
  S1.pause(); KEY = k; D = window.DM[k]; CLS = D.classes;
  TN = { A: `${D.names.A} / ${D.names.B}`, B: `${D.names.C} / ${D.names.D}` }; H = D.px_from_m;
  try { history.replaceState(null, "", "?v=match&m=" + k); } catch (e) {}
  const V = $("sVideo");
  if (V._yt && V._yt.cueVideoById) V._yt.cueVideoById(D.yt); else V.src = `videos/${D.id}.mp4`;
  header(); curSet = D.rallies[0].set; cur = null; pick(D.rallies[0].id);
}""")


# 3h. 逐拍列表的程式是從單打頁搬來的，裡面會用到 NOGT（上傳影片沒有標註答案）；雙打一律有答案
rep('const $ = id => document.getElementById(id);\nconst COL =', 'const $ = id => document.getElementById(id);\nconst NOGT = false;\nconst COL =')
# 3i. 精簡：副標只留賽事名稱；加上「?」新手教學（web/guide.js，單打頁也用同一份）
rep("$(\"sSub\").textContent = `${D.title}・${D.rallies.length} 個回合・這場球種準確率 ${(D.accuracy * 100).toFixed(1)}%（${D.scored} 拍）`;", '$("sSub").textContent = D.title;')
rep("</body>", '<script src="guide.js"></script>\n</body>')
shutil.copyfile(os.path.join(FP, "web", "guide.js"), os.path.join(SITE, "guide.js"))
# 3g. 選單的「上傳影片」是另一頁
rep('$("nav").querySelectorAll("[data-v]").forEach(b => b.onclick = () => go(b.dataset.v));',
    '$("nav").querySelectorAll("[data-v]").forEach(b => b.onclick = () => b.dataset.v === "upload" ? (location.href = "upload.html") : go(b.dataset.v));')
open(os.path.join(SITE, "index.html"), "w", encoding="utf-8").write(s)
print("site ->", SITE, sorted(os.listdir(SITE)))

# 4. 上傳影片分析：頁面、姿勢模型（ONNX）、樹模型（JSON）與分析程式（瀏覽器裡用 Pyodide 執行）
shutil.copyfile(os.path.join(FP, "web", "upload.html"), os.path.join(SITE, "upload.html"))
os.makedirs(os.path.join(SITE, "upload"), exist_ok=True)
for f in os.listdir(os.path.join(FP, "web", "upload")):
    if not os.path.isfile(os.path.join(FP, "web", "upload", f)): continue   # 略過 __pycache__
    shutil.copyfile(os.path.join(FP, "web", "upload", f), os.path.join(SITE, "upload", f))
print("upload ->", sorted(os.listdir(os.path.join(SITE, "upload"))))

# 5. 把網站的原始檔同步到 repo 的 website/（之後 commit、push，GitHub 上就有和線上一樣的網站程式碼）
if REPO and os.path.isdir(os.path.dirname(REPO)):
    skip = shutil.ignore_patterns("__pycache__", "*.pyc")
    os.makedirs(os.path.join(REPO, "web"), exist_ok=True)
    for f in ["detector.html", "upload.html", "guide.js"]:          # 只放網站用得到的原始檔
        shutil.copyfile(os.path.join(FP, "web", f), os.path.join(REPO, "web", f))
    for d in ["matches", "upload"]:
        shutil.copytree(os.path.join(FP, "web", d), os.path.join(REPO, "web", d), ignore=skip, dirs_exist_ok=True)
    shutil.copyfile(os.path.abspath(__file__), os.path.join(REPO, "build_site.py"))
    for f in ["firebase.json", ".firebaserc"]:
        shutil.copyfile(os.path.join(FP, f), os.path.join(REPO, f))
    print("repo ->", REPO)
