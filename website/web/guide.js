/* 網站的「?」新手教學（單打頁 detector.html、雙打頁 index.html、上傳影片的結果都用這一份）
   點標題旁的問號：畫面變暗，只亮出要介紹的那一塊，旁邊的卡片說明怎麼看、怎麼操作，像遊戲的新手教學。
   第一次打開單打頁會自動開始一次；之後隨時點問號再看。 */
(function () {
  "use strict";
  const DBL = !!document.getElementById("singles");          // 外框頁（雙打畫面在這頁），單打在框架裡
  const UPL = !!(window.MATCH_DATA && window.MATCH_DATA.match && window.MATCH_DATA.match.upload);
  const ROOT = DBL ? "#v-match" : "#v-singles";
  const KEY = "bd_guide_" + (DBL ? "doubles" : UPL ? "upload" : "singles");
  const store = { get: k => { try { return localStorage.getItem(k); } catch (e) { return null; } }, set: k => { try { localStorage.setItem(k, "1"); } catch (e) {} } };

  // ---------- 樣式：精簡掉的小字、比較大的百分比、猜錯時紅色的「答案」標籤、教學畫面 ----------
  const css = `
  ${ROOT} .explain, footer, #sDet, #sInfo, ${ROOT} .map > .row > small { display: none !important }
  .nverdict .npct { font-size: 26px !important }
  .forecast .mono { font-size: 17px !important; font-weight: 700; color: var(--ink) !important }
  .forecast .tag.miss { background: var(--bad) !important; color: #2b0b0b !important }
  .helpbtn { width: 38px; height: 38px; padding: 0 !important; border-radius: 50% !important; display: inline-grid; place-items: center; flex: none;
    border: 1px solid #3b5562 !important; background: #0f1d24 !important; color: var(--lime); margin-right: 12px; cursor: pointer }
  .helpbtn:hover { border-color: var(--lime) !important }
  .helpbtn.new { animation: bdpulse 1.6s ease-out infinite }
  @keyframes bdpulse { 0% { box-shadow: 0 0 0 0 rgba(211,249,115,.55) } 100% { box-shadow: 0 0 0 14px rgba(211,249,115,0) } }
  .bdg-veil { position: fixed; inset: 0; z-index: 9998 }
  .bdg-spot { position: fixed; z-index: 9999; border-radius: 14px; box-shadow: 0 0 0 9999px rgba(4,10,13,.78); outline: 2px solid var(--lime);
    transition: left .28s ease, top .28s ease, width .28s ease, height .28s ease; pointer-events: none }
  .bdg-card { position: fixed; z-index: 10000; width: min(360px, calc(100vw - 24px)); background: #101e26; border: 1px solid var(--lime); border-radius: 14px;
    padding: 18px 20px 16px; box-shadow: 0 18px 50px rgba(0,0,0,.5); color: var(--ink); font-size: 15px; line-height: 1.65 }
  .bdg-card .bdg-n { font: 700 12px ui-monospace, Menlo, Consolas, monospace; color: var(--lime); letter-spacing: .5px }
  .bdg-card h3 { margin: 4px 0 8px; font-size: 20px }
  .bdg-card p { margin: 0 0 6px; color: #d6e2e6 }
  .bdg-card .bdg-key { display: inline-block; font: 700 12px ui-monospace, Menlo, Consolas, monospace; border: 1px solid #3b5562; border-radius: 5px; padding: 0 6px; margin: 0 2px; color: var(--ink) }
  .bdg-card .bdg-btns { display: flex; gap: 8px; margin-top: 14px; align-items: center }
  .bdg-card .bdg-btns .sp { flex: 1 }
  .bdg-card button { font: inherit; font-size: 14px; border-radius: 8px; padding: 7px 14px; cursor: pointer; border: 1px solid var(--line); background: #14252e; color: var(--ink) }
  .bdg-card button.go { background: var(--lime); color: #0b1a1f; border-color: var(--lime); font-weight: 700 }
  .bdg-card .bdg-dots { display: flex; gap: 5px; margin-top: 12px }
  .bdg-card .bdg-dots i { width: 7px; height: 7px; border-radius: 50%; background: #2f4650 }
  .bdg-card .bdg-dots i.on { background: var(--lime) }
  @media (prefers-reduced-motion: reduce) { .bdg-spot { transition: none } .helpbtn.new { animation: none } }`;
  document.head.insertAdjacentHTML("beforeend", `<style>${css}</style>`);

  // ---------- 每一步：要亮出的區塊與說明 ----------
  const K = t => `<span class="bdg-key">${t}</span>`;
  const S = [];
  if (DBL) S.push({ el: "#sMatch", t: "選比賽", d: "<p>切換「訓練比賽」和「測試比賽」。測試比賽模型完全沒看過；訓練比賽改用排除這一場重新訓練的模型，所以兩場的對錯都是模型沒看過的拍。</p>" });
  else if (!UPL) S.push({ el: "#sMatch", t: "選比賽", d: "<p>切換 8 場單打比賽。每一場都用<b>另外 7 場</b>訓練的模型分析，模型沒看過這一場。</p>" });
  S.push({ el: ".switch", t: "選局與回合", d: "<p>先選第幾局，再選回合（R1、R2…）。" + (UPL ? "" : "按鈕下的數字是那一分打完的比分。") + "</p>" });
  S.push({ el: ".stage", t: "看影片", d: (DBL
      ? "<p>按 ▶ 播放這個回合。雙打的擊球時間、擊球者和站位是<b>人工標註</b>（DShuttleNet，沒有用影片偵測），球種和下一拍才是模型的判斷。</p>"
      : "<p>按 ▶ 播放這個回合。影片上的圈是系統找到的<b>擊球者</b>，旁邊的標籤是模型判斷的<b>球種</b>。擊球時間和擊球者都是系統從影片偵測的，靠手腕速度判斷，不追蹤羽球。</p>")
      + `<p>鍵盤：${K("空白鍵")} 播放／暫停，${K("←")} ${K("→")} 上一拍、下一拍。</p>` });
  S.push({ el: ".player", t: "播放列", d: "<p>進度條上的色點是每一次擊球，點一下就跳到那一拍。右邊可以調播放速度。</p>" });
  S.push({ el: ".map", t: "站位俯視圖", d: "<p>從正上方看球場：圓點是球員位置，後面的線是剛剛的移動軌跡，✕ 是這一拍球落下的位置。" + (DBL ? "名字旁邊寫的是兩人目前是前後站位還是左右站位。" : "") + "</p>" });
  S.push({ el: ".shots", t: "逐拍紀錄", d: UPL
      ? "<p>這個回合的每一拍。<b>大字是模型判斷的球種</b>，灰字是上一拍對這一拍的預測。</p><p>上傳的影片沒有人工標註的答案，所以這裡沒有對錯。每回合第一拍依規則判為發球。</p>"
      : "<p>這個回合的每一拍。上方按鈕可以切換：</p><p><b>預測</b>：上一拍打完時，猜這一拍會打什麼球。<br><b>判斷</b>：看完這一拍之後，判斷它是什麼球。</p><p><b>大字是正確答案</b>（人工標註），灰字是模型的答案，✓ 對、✕ 錯。每回合第一拍依規則判為發球。</p>" });
  S.push({ el: ".detail", t: "本拍分析", d: UPL
      ? "<p>點左邊任一拍看細節：上面是模型判斷的前三名，下面是上一拍預測的前三名，長條越長代表模型越有把握。</p>"
      : "<p>點左邊任一拍看細節。長條是模型的前三名：第 1 名<b style=\"color:var(--lime)\">猜對是綠色</b>、<b style=\"color:var(--bad)\">猜錯是紅色</b>；「答案」標籤標出正確答案排在第幾名，猜錯時標籤也會變紅。</p>" });
  S.push({ el: ".helpbtn", t: "隨時再看一次", d: "<p>忘記怎麼看的時候，點這個問號就能重看這份教學。</p>", last: true });

  // ---------- 問號按鈕 ----------
  function addButton() {
    const head = document.querySelector(ROOT + " .headline");
    if (!head || head.querySelector(".helpbtn")) return null;
    const b = document.createElement("button");
    b.type = "button"; b.className = "helpbtn" + (store.get(KEY) ? "" : " new"); b.title = "怎麼看這一頁"; b.setAttribute("aria-label", "使用教學");
    b.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><path d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 2.6-3 4.5"/><circle cx="12" cy="17.6" r=".6" fill="currentColor"/></svg>';
    b.onclick = () => start();
    const sel = head.querySelector("#sMatch");
    sel ? head.insertBefore(b, sel) : head.appendChild(b);
    return b;
  }

  // ---------- 教學畫面 ----------
  let i = 0, steps = [], veil, spot, card;
  const vis = el => el && el.getClientRects().length && getComputedStyle(el).visibility !== "hidden" && !(el.id === "sMatch" && !el.innerHTML.trim());
  function start() {
    steps = S.filter(s => vis(document.querySelector(ROOT + " " + s.el) || document.querySelector(s.el)));
    if (!steps.length) return;
    store.set(KEY); document.querySelectorAll(".helpbtn").forEach(b => b.classList.remove("new"));
    veil = document.createElement("div"); veil.className = "bdg-veil"; veil.onclick = () => close();
    spot = document.createElement("div"); spot.className = "bdg-spot";
    card = document.createElement("div"); card.className = "bdg-card"; card.setAttribute("role", "dialog"); card.setAttribute("aria-modal", "true");
    document.body.append(veil, spot, card); document.addEventListener("keydown", key, true); window.addEventListener("resize", place);
    i = 0; show();
  }
  function close() {
    [veil, spot, card].forEach(e => e && e.remove()); veil = spot = card = null;
    document.removeEventListener("keydown", key, true); window.removeEventListener("resize", place);
  }
  function key(e) {
    if (!card) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
    else if (e.key === "ArrowRight" || e.key === "Enter") { e.preventDefault(); e.stopPropagation(); next(); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); e.stopPropagation(); if (i > 0) { i--; show(); } }
    else if (e.key === " ") { e.preventDefault(); e.stopPropagation(); }
  }
  const next = () => { if (i < steps.length - 1) { i++; show(); } else close(); };
  const target = () => document.querySelector(ROOT + " " + steps[i].el) || document.querySelector(steps[i].el);
  function show() {
    const s = steps[i], el = target();
    el.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    card.innerHTML = `<div class="bdg-n">${i + 1} / ${steps.length}</div><h3>${s.t}</h3>${s.d}
      <div class="bdg-btns"><button type="button" class="skip">${i === steps.length - 1 ? "關閉" : "跳過教學"}</button><span class="sp"></span>
      ${i > 0 ? '<button type="button" class="prev">上一步</button>' : ""}<button type="button" class="go">${i === steps.length - 1 ? "開始使用" : "下一步"}</button></div>
      <div class="bdg-dots">${steps.map((_, k) => `<i class="${k === i ? "on" : ""}"></i>`).join("")}</div>`;
    card.querySelector(".skip").onclick = close; card.querySelector(".go").onclick = next;
    const p = card.querySelector(".prev"); if (p) p.onclick = () => { i--; show(); };
    card.querySelector(".go").focus({ preventScroll: true });
    place(); setTimeout(place, 350); setTimeout(place, 700);
  }
  function place() {
    if (!card) return;
    const r = target().getBoundingClientRect(), pad = 8, vw = innerWidth, vh = innerHeight;
    Object.assign(spot.style, { left: r.left - pad + "px", top: r.top - pad + "px", width: r.width + pad * 2 + "px", height: r.height + pad * 2 + "px" });
    const cw = card.offsetWidth, ch = card.offsetHeight, gap = 16;
    let x, y;
    if (vh - r.bottom >= ch + gap + pad) { y = r.bottom + gap + pad; x = r.left; }                 // 放在下方
    else if (r.top >= ch + gap + pad) { y = r.top - ch - gap - pad; x = r.left; }                  // 放在上方
    else if (vw - r.right >= cw + gap + pad) { x = r.right + gap + pad; y = r.top; }               // 放在右邊
    else if (r.left >= cw + gap + pad) { x = r.left - cw - gap - pad; y = r.top; }                 // 放在左邊
    else { x = vw - cw - 16; y = vh - ch - 16; }                                                    // 區塊太大：放在右下角
    card.style.left = Math.max(12, Math.min(vw - cw - 12, x)) + "px";
    card.style.top = Math.max(12, Math.min(vh - ch - 12, y)) + "px";
  }

  function init() {
    addButton();
    // 第一次打開單打頁自動開始一次（雙打和上傳結果只讓問號閃一下，點了才開始）
    if (!DBL && !UPL && !store.get(KEY)) setTimeout(() => { if (vis(document.querySelector(ROOT + " .stage"))) start(); }, 1200);
  }
  document.readyState === "loading" ? document.addEventListener("DOMContentLoaded", init) : init();
  window.BDGuide = { start };
})();
