/* NSLM-2 WebUI（純 JavaScript，沒有外部套件）。
   版面像 Discord：左側對話列表（可收合）、中間聊天、右側角色資料；設定與通話是全螢幕的覆蓋層。
   效能：串流時只更新正在生成那則的 textContent，一個畫面影格最多更新一次（低效能模式再放慢到約 8 次／秒），
   結束才把 markdown 渲染成 HTML；localStorage 的寫入合併成延遲寫入。 */
"use strict";

const $ = (id) => document.getElementById(id);
const KEY = { convs: "nslm2.convs.v1", settings: "nslm2.settings.v2", active: "nslm2.active.v1" };
const PRESETS = {
  stable: { temperature: 0.5, top_p: 0.85, top_k: 30, repetition_penalty: 1.08 },
  balanced: { temperature: 0.8, top_p: 0.9, top_k: 50, repetition_penalty: 1.05 },
  creative: { temperature: 1.05, top_p: 0.95, top_k: 80, repetition_penalty: 1.03 },
};
const SLIDERS = [
  ["temperature", "temperature", 0.05, 1.8, 0.05, "越高越隨機、越有變化"],
  ["top_p", "top_p", 0.05, 1, 0.01, "只從累積機率前 p 的字裡挑"],
  ["top_k", "top_k", 1, 200, 1, "只從機率最高的 k 個字裡挑"],
  ["repetition_penalty", "重複懲罰", 1, 1.5, 0.01, "越高越不容易重複"],
  ["max_new_tokens", "單則回覆長度上限", 32, 1024, 16, "token"],
];
const EFFORT_LABEL = { low: "低", mid: "中", high: "高", max: "最高" };
const EFFORT_HINT = { low: "最快", mid: "平衡", high: "仔細", max: "最仔細、最慢" };
// 2026-11-23：思考開關和推理強度合成一排——關、低、中、高、最高（資料還是 think＋effort 兩個欄位，「關」＝think: false）
const EFFORT_OPTS = { off: "關", ...EFFORT_LABEL };
const effortSegs = (cur, attr) => Object.keys(EFFORT_OPTS).map((k) =>
  `<button class="${k === cur ? "on" : ""}" role="radio" aria-checked="${k === cur}" ${attr}="${k}">${EFFORT_OPTS[k]}</button>`).join("");
// 2026-11-23 自適應思考：用推理強度訓練的模型（/api/info 的 models[].think_effort）把強度寫進提示，引導思考深度；
// 思考只有一個硬上限（info.think_hard_cap，4096）。舊模型照舊：強度換算成思考上限（info.efforts）。
const THINK_CAP_FALLBACK = 4096;
const THINK_DEPTH_FALLBACK = { low: 64, mid: 256, high: 1024, max: 4096 };   // 和 nslm.protocol.render.THINK_EFFORT_DEPTH 一樣
function effortHint(model, effort) {
  const m = modelInfo(model);
  if (m?.think_effort) {
    const depth = (state.info?.think_effort_depth || THINK_DEPTH_FALLBACK)[effort];
    return `思考深度約 ${depth} token 以內（題目需要才想深）· 上限 ${state.info?.think_hard_cap || THINK_CAP_FALLBACK} token`;
  }
  const eff = state.info?.efforts || {};
  return `思考 ≤ ${eff[effort] || "?"} token · ${EFFORT_HINT[effort]}`;
}
const SUGGEST = ["今天過得怎麼樣？", "推薦我一部動畫", "陪我聊聊天", "說說你自己吧"];
const NAME_COLORS = { 天藍: "#9FD3F0", 薄荷: "#9EE6C9", 薰衣草: "#C9B6F2", 杏桃: "#F4B860", 櫻花: "#F48FB6" };
const DEFAULTS = {
  nickname: "", nameColor: "天藍", theme: "dark", low: false, autoLow: true,
  anim: true, markdown: true, dimAct: true, aiTag: false, stats: { tps: true, tokens: true, ttft: true, time: false, stop: false },
  adultRemember: false, adultOn: false, ctx: 0,
  model: "", think: true, effort: "mid", showThink: true, preset: "balanced",
  gen: { ...PRESETS.balanced, max_new_tokens: 320 }, greedy: false, turns: 12, enterSend: true,
  memory: [], stage: "live2d", stageOpt: { live2dModel: "長門櫻", idle: "待機", lipsync: true, model3d: "長門櫻（FBX）", light: "glsl", grid: true, action: "揮手" },
  tts: false, sideOpen: true, profileOpen: true, defaultCard: "nagato_sakura", clock: true, autoMemory: true, toolMode: false, lore: true,
  device: "auto",
};

const state = {
  info: null, cards: [], convs: [], activeId: null, settings: null, page: "look",
  sending: false, abort: null, adult: false, adultAsk: false, autoLowHit: false,
  call: null, ctxTimer: 0, mem: { facts: [], notes: [] }, allowLowVram: false,
};

// ---------------------------------------------------------------- 儲存
function load(key, fallback) {
  try { const v = JSON.parse(localStorage.getItem(key)); return v ?? fallback; } catch { return fallback; }
}
let saveTimer = 0;
function saveSoon() { clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 300); }
function saveNow() {
  try {
    localStorage.setItem(KEY.convs, JSON.stringify(state.convs.filter((c) => !c.temp && c.messages.length)));
    localStorage.setItem(KEY.settings, JSON.stringify(state.settings));
    const a = activeConv();
    localStorage.setItem(KEY.active, JSON.stringify(a && !a.temp && a.messages.length ? a.id : null));
  } catch {
    toast("瀏覽器儲存空間滿了：可以匯出後刪掉一些舊對話");
  }
}
window.addEventListener("beforeunload", saveNow);
function mergeSettings(saved) {
  const s = { ...structuredClone(DEFAULTS), ...(saved || {}) };
  s.stats = { ...DEFAULTS.stats, ...(saved?.stats || {}) };
  s.gen = { ...DEFAULTS.gen, ...(saved?.gen || {}) };
  s.stageOpt = { ...DEFAULTS.stageOpt, ...(saved?.stageOpt || {}) };
  if (!EFFORT_LABEL[s.effort]) s.effort = "mid";
  // 一次性遷移：設定集檢索在 2026-11-14 量測後改成預設開啟；舊版存下來的 lore: false 是當時的預設值，不是使用者自己關的
  const done = Array.isArray(s.migrated) ? s.migrated : [];
  if (!done.includes("lore-default-on")) { s.lore = true; s.migrated = [...done, "lore-default-on"]; }
  return s;
}

// ---------------------------------------------------------------- 小工具
const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const icon = (name, cls = "") => `<svg class="i ${cls}"><use href="#i-${name}"/></svg>`;
let toastTimer = 0;
function toast(text) {
  const t = $("toast");
  t.textContent = text;
  t.classList.add("on");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("on"), 2600);
}
function dialog(text, { input = null, okText = "確定" } = {}) {
  return new Promise((resolve) => {
    const d = $("dlg"), inp = $("dlgInput");
    $("dlgText").textContent = text;
    $("dlgOk").textContent = okText;
    inp.hidden = input === null;
    inp.value = input ?? "";
    d.onclose = () => resolve(d.returnValue === "ok" ? (input === null ? true : inp.value) : null);
    d.returnValue = "";
    d.showModal();
    if (input !== null) inp.select();
  });
}
function choose(text, options) {         // 多個選項的對話框：options = [[值, 文字], …]，第一個是主要選項
  return new Promise((resolve) => {
    const d = $("choiceDlg");
    $("choiceText").textContent = text;
    $("choiceBtns").innerHTML = options.map(([v, l], i) => `<button value="${esc(v)}" class="btn ${i === 0 ? "primary" : "ghost"}">${esc(l)}</button>`).join("");
    d.onclose = () => resolve(d.returnValue || null);
    d.returnValue = "";
    d.showModal();
  });
}
function nowText(d = new Date()) {     // 送給模型的「現在時間」（scene）：用瀏覽器的時區
  const wk = "日一二三四五六"[d.getDay()];
  const h = d.getHours(), part = h < 5 ? "凌晨" : h < 11 ? "早上" : h < 13 ? "中午" : h < 18 ? "下午" : "晚上";
  const h12 = h % 12 === 0 ? 12 : h % 12;
  return `現在是 ${d.getFullYear()} 年 ${d.getMonth() + 1} 月 ${d.getDate()} 日（星期${wk}）${part} ${h12}:${String(d.getMinutes()).padStart(2, "0")}`;
}
function clock(ts) { return new Date(ts).toLocaleTimeString("zh-TW", { hour: "2-digit", minute: "2-digit", hour12: false }); }
function dayLabel(ts) {
  const d = new Date(ts), now = new Date();
  const days = Math.floor((new Date(now.toDateString()) - new Date(d.toDateString())) / 86400000);
  return days === 0 ? "今天" : days === 1 ? "昨天" : days < 7 ? "本週" : days < 31 ? "這個月" : "更早";
}
function stamp(ts) {
  const g = dayLabel(ts);
  return (g === "今天" || g === "昨天" ? g : new Date(ts).toLocaleDateString("zh-TW", { month: "numeric", day: "numeric" })) + " " + clock(ts);
}
function download(name, obj) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(obj, null, 1)], { type: "application/json" }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function readJsonFile() {
  return new Promise((resolve) => {
    const input = $("fileIn");
    input.onchange = () => {
      const f = input.files[0];
      input.value = "";
      if (!f) return resolve(null);
      f.text().then((t) => { try { resolve(JSON.parse(t)); } catch { toast("檔案不是有效的 JSON"); resolve(null); } });
    };
    input.click();
  });
}
function autosize(t, max = 200) {
  t.style.height = "auto";
  t.style.height = Math.min(t.scrollHeight, max) + "px";
  t.style.overflowY = t.scrollHeight > max ? "auto" : "hidden";
}
function closePops(except) {
  for (const [pop, btn] of [["attachMenu", "attachBtn"], ["modelPop", "modelChip"], ["ctxPop", "ctxBtn"]]) {
    if (pop === except) continue;
    $(pop).hidden = true;
    $(btn).setAttribute("aria-expanded", "false");
  }
}
function togglePop(pop, btn, render) {
  const open = $(pop).hidden;
  closePops(pop);
  if (open && render) render();
  $(pop).hidden = !open;
  $(btn).setAttribute("aria-expanded", String(open));
}

// ---------------------------------------------------------------- markdown（精簡版：程式碼、粗體、引用、清單、動作括號）
function inline(s) {
  return s.replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*\n]+)\*\*/g, "<b>$1</b>")
    .replace(/（[^（）\n]{1,120}）/g, '<span class="act">$&</span>');
}
function md(src) {
  if (!state.settings.markdown) return "<p>" + esc(src).replace(/\n/g, "<br>") + "</p>";
  const out = [];
  String(src).split(/```/).forEach((part, i) => {
    if (i % 2 === 1) { out.push("<pre><code>" + esc(part.replace(/^[^\n]*\n/, "")) + "</code></pre>"); return; }
    let list = null, para = [];
    const flush = () => {
      if (para.length) { out.push("<p>" + para.join("<br>") + "</p>"); para = []; }
      if (list) { out.push(`<${list.tag}>` + list.items.map((x) => "<li>" + x + "</li>").join("") + `</${list.tag}>`); list = null; }
    };
    for (const raw of part.split("\n")) {
      let m;
      if (!raw.trim()) { flush(); continue; }
      if ((m = raw.match(/^\s*[-*•]\s+(.*)$/)) || (m = raw.match(/^\s*\d+[.)、]\s+(.*)$/))) {
        const tag = /^\s*\d/.test(raw) ? "ol" : "ul";
        if (para.length) { out.push("<p>" + para.join("<br>") + "</p>"); para = []; }
        if (!list || list.tag !== tag) { if (list) flush(); list = { tag, items: [] }; }
        list.items.push(inline(esc(m[1])));
        continue;
      }
      if (list) flush();
      if (raw.startsWith(">")) { out.push("<blockquote>" + inline(esc(raw.replace(/^>\s?/, ""))) + "</blockquote>"); continue; }
      para.push(inline(esc(raw)));
    }
    flush();
  });
  return out.join("");
}

// ---------------------------------------------------------------- 外觀：主題、低效能模式
function lowActive() { return state.settings.low || (state.settings.autoLow && state.autoLowHit); }
function applyLook() {
  const s = state.settings;
  const theme = s.theme === "auto" ? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark") : s.theme;
  if (document.documentElement.dataset.theme !== theme) {   // 換主題時先關轉場，不然按鈕會慢慢變色
    document.documentElement.classList.add("theming");
    setTimeout(() => document.documentElement.classList.remove("theming"), 50);
  }
  document.documentElement.dataset.theme = theme;
  void document.body.offsetWidth;   // 立刻套用新顏色（在轉場關閉的時候）
  document.documentElement.classList.toggle("low", lowActive() || !s.anim);
  $("messages").classList.toggle("plain", !s.dimAct);
  $("app").classList.toggle("side-closed", !s.sideOpen);
  const rail = !s.sideOpen;                 // 側欄收成圖示列時，LOGO 與搜尋是按鈕
  $("sideLogo").tabIndex = rail ? 0 : -1;
  $("sideLogo").title = rail ? "展開側欄（Ctrl＋B）" : "";
  $("searchBox").tabIndex = rail ? 0 : -1;
  $("searchBox").title = rail ? "搜尋對話（Ctrl＋K）" : "";
  $("app").classList.toggle("profile-closed", !s.profileOpen);
  $("profileBtn").setAttribute("aria-pressed", String(s.profileOpen));
  $("ttsToggle").setAttribute("aria-pressed", String(s.tts));
  const nick = s.nickname || "你";
  $("meName").textContent = nick;
  $("meInitial").textContent = nick.slice(0, 1);
  $("meStatus").textContent = state.sending ? "等待回覆中" : "線上";
}
async function detectLowEnd() {
  let hit = (navigator.hardwareConcurrency || 8) <= 4 || (navigator.deviceMemory || 8) <= 4;
  try {
    if (!hit && navigator.getBattery) { const b = await navigator.getBattery(); hit = !b.charging && b.level < 0.95; }
  } catch { /* 不支援電池資訊 */ }
  state.autoLowHit = hit;
}

// ---------------------------------------------------------------- 模型
function modelInfo(name) { return (state.info?.models || []).find((m) => m.name === name) || null; }
function modelLabel(name) {
  const info = modelInfo(name);
  if (info?.kind === "remote") return info.label;
  const names = (state.info?.models || []).filter((m) => m.kind !== "remote").map((m) => m.name);
  const latest = names.filter((n) => /-r\d+$/.test(n)).sort((a, b) => Number(b.match(/(\d+)$/)[1]) - Number(a.match(/(\d+)$/)[1]))[0];
  if (name === latest) return name.replace(/-r\d+$/, "");                     // 最新的一輪顯示成「NSLM-2-90M」
  if (/-r\d+$/.test(name)) return name.replace(/-r(\d+)$/, " r$1");
  if (names.some((n) => n.startsWith(name + "-r"))) return name + " r1";
  return name.replace(/-Base$/, " Base");
}
function convModel(conv) {
  const want = conv?.model || state.settings.model;
  return modelInfo(want) ? want : (state.info?.models?.[0]?.name || "");
}
function thinkAvail(name) { const m = modelInfo(name); return !!(m && m.chat); }
function convThink(conv) { return thinkAvail(convModel(conv)) && (conv?.think ?? state.settings.think); }
function convEffort(conv) { return conv?.effort || state.settings.effort; }

// ---------------------------------------------------------------- 角色卡
const NONE_CARD = { id: "", card: null };
function cardById(id) { return state.cards.find((c) => c.id === id) || (id === "" ? NONE_CARD : null); }
function convCard(conv) {
  const id = conv ? conv.cardId : state.settings.defaultCard;
  return cardById(id) ?? cardById("nagato_sakura") ?? NONE_CARD;
}
function cardName(entry) { return entry && entry.card ? entry.card.name : "NS-LM"; }
function paintAvatar(node, entry) {
  node.textContent = "";
  node.style.backgroundImage = "";
  if (entry && entry.avatar) node.style.backgroundImage = `url("/${entry.avatar}")`;
  else if (entry && entry.card) node.textContent = entry.card.name.slice(0, 1);
  else node.style.backgroundImage = 'url("/static/logo-256.png")';       // NS-LM 助理（沒有角色卡）：用 LOGO
}
async function refreshCards() {
  const builtin = (state.info.builtin_cards || []).map((c) => ({ ...c, builtin: true }));
  let server = [];
  try { server = await (await fetch("/api/cards")).json(); } catch { /* 伺服器沒回應：只用內建 */ }
  state.cards = [...builtin, ...server.filter((s) => !builtin.some((b) => b.id === s.id))];
}
async function saveCard(id, card) {
  const r = await fetch("/api/cards", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id, card }) });
  const j = await r.json();
  if (!r.ok) { toast(j.error || "儲存失敗"); return null; }
  await refreshCards();
  return j.id;
}

// ---------------------------------------------------------------- 對話
function activeConv() { return state.convs.find((c) => c.id === state.activeId) || null; }
function newConv({ temp = false } = {}) {
  const conv = {
    id: uid(), title: temp ? "臨時對話" : "新對話", created: Date.now(), updated: Date.now(), messages: [],
    cardId: state.settings.defaultCard, system: "", memory: [], scene: "",
    model: "", think: null, effort: "", temp,
  };
  state.convs = state.convs.filter((c) => c.messages.length);   // 還沒送出訊息的空對話（一般、臨時）直接丟掉
  state.convs.unshift(conv);
  state.activeId = conv.id;
  saveSoon();
  return conv;
}
function switchConv(id) {
  if (state.sending) { toast("正在生成中，先按停止再切換對話"); return; }
  state.activeId = id;
  saveSoon();
  renderAll();
  $("app").classList.remove("side-open");
}
function renderConvList() {
  const q = $("search").value.trim().toLowerCase();
  const frag = document.createDocumentFragment();
  let group = "";
  const temps = state.convs.filter((c) => c.temp);
  const rest = state.convs.filter((c) => !c.temp).sort((a, b) => b.updated - a.updated);
  const add = (c, g) => {
    if (!c.messages.length) return;       // 還沒送出訊息的新對話不列出來
    if (q && !(c.title.toLowerCase().includes(q) || c.messages.some((m) => m.content.toLowerCase().includes(q)))) return;
    if (g !== group) {
      group = g;
      const h = document.createElement("div");
      h.className = "conv-group" + (c.temp ? " temp" : "");
      h.textContent = g;
      frag.append(h);
    }
    const last = [...c.messages].reverse().find((m) => m.content && !m.error);
    const row = document.createElement("div");
    row.className = "conv" + (c.id === state.activeId ? " on" : "") + (c.temp ? " temp" : "");
    row.dataset.id = c.id;
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.innerHTML = `${icon(c.temp ? "temp" : "chat", "s17")}<span class="t"><b>${esc(c.title)}</b><span>${esc(last ? last.content.replace(/\s+/g, " ").slice(0, 40) : "還沒有訊息")}</span></span>
      <span class="x">${c.temp ? "" : `<button class="ib" data-act="rename" title="重新命名" aria-label="重新命名">${icon("edit")}</button>`}<button class="ib" data-act="del" title="刪除" aria-label="刪除">${icon("trash")}</button></span>`;
    frag.append(row);
  };
  temps.forEach((c) => add(c, "臨時"));
  rest.forEach((c) => add(c, dayLabel(c.updated)));
  if (!frag.childNodes.length) {
    const p = document.createElement("div");
    p.className = "conv-group";
    p.textContent = q ? "找不到符合的對話" : "還沒有對話";
    frag.append(p);
  }
  $("convList").replaceChildren(frag);
}
$("convList").addEventListener("click", async (e) => {
  const row = e.target.closest(".conv");
  if (!row) return;
  const conv = state.convs.find((c) => c.id === row.dataset.id);
  const act = e.target.closest("button")?.dataset.act;
  if (act === "rename") { renameConv(conv); return; }
  if (act === "del") {
    if (!(await dialog(`刪除「${conv.title}」？這段對話會從這個瀏覽器移除。`, { okText: "刪除" }))) return;
    if (state.sending && conv.id === state.activeId) state.abort?.abort();
    state.convs = state.convs.filter((c) => c !== conv);
    if (state.activeId === conv.id) state.activeId = state.convs.find((c) => !c.temp)?.id || newConv().id;
    saveSoon();
    renderAll();
    return;
  }
  if (conv.id !== state.activeId) switchConv(conv.id);
});
$("convList").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.classList.contains("conv")) e.target.click(); });
async function renameConv(conv) {
  if (!conv || conv.temp) return;
  const t = await dialog("對話名稱", { input: conv.title });
  if (t && t.trim()) { conv.title = t.trim().slice(0, 60); saveSoon(); renderConvList(); renderHead(); }
}

// ---------------------------------------------------------------- 標題列、角色資料
function renderHead() {
  const conv = activeConv();
  const temp = !!conv?.temp;
  $("headTitle").textContent = conv ? conv.title : "新對話";
  $("headIcon").innerHTML = `<use href="#i-${temp ? "temp" : "chat"}"/>`;
  $("headIcon").classList.toggle("temp", temp);
  $("headSub").textContent = temp ? "不會保存" : "";
  $("tempBanner").hidden = !temp;
  const entry = convCard(conv);
  $("input").placeholder = `傳訊息給 ${cardName(entry)}${temp ? "（臨時）" : ""}`;
  $("ccInput").placeholder = `用打字跟${cardName(entry)}說…`;
}
function allMemory(conv) { return [...memFacts().map((f) => f.text), ...(conv?.memory || [])]; }
function memFacts() { return (state.mem.facts || []).filter((f) => !f.valid_to); }
async function refreshMemory() {
  try { state.mem = await (await fetch("/api/memory")).json(); } catch { /* 伺服器沒回應 */ }
  renderProfile();
  if (!$("settings").hidden && state.page === "memory") renderSettings();
}
async function migrateMemory() {   // 舊版存在瀏覽器的全域記憶搬到伺服器的記憶庫
  const old = state.settings.memory || [];
  if (!old.length) return;
  for (const t of old) await fetch("/api/memory", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: t }) }).catch(() => null);
  state.settings.memory = [];
  saveSoon();
}
function since(iso) { return iso ? iso.slice(0, 10).replace(/-/g, "/") : ""; }
function renderProfile() {
  const conv = activeConv();
  const entry = convCard(conv);
  paintAvatar($("pAv"), entry);
  $("pName").textContent = cardName(entry);
  $("pBadge").textContent = !entry.card ? "沒有角色卡" : entry.builtin ? "內建角色卡" : "自訂角色卡";
  $("pIntro").textContent = entry.intro || entry.card?.background || (entry.card ? "這張角色卡還沒有寫背景。" : "沒有使用角色卡：模型會用一般助理的方式回答。");
  const items = [...memFacts().map((f) => ({ t: f.text, id: f.id, sub: `自 ${since(f.valid_from)}` })),
    ...(state.mem.notes || []).slice(-8).reverse().map((n) => ({ t: n.text, id: n.id, sub: since(n.time) })),
    ...(conv?.memory || []).map((t, i) => ({ t, c: i, sub: "這段對話" }))];
  $("memList").innerHTML = items.length
    ? items.map((m) => `<li><span>${esc(m.t)}<em class="mem-sub">${esc(m.sub || "")}</em></span><button class="ib" title="忘掉" aria-label="刪除記憶" data-mem="${m.id ? "s" + m.id : "c" + m.c}">${icon("x", "s14")}</button></li>`).join("")
    : `<li class="empty">${state.settings.autoMemory ? "聊天時提到的重要事情（生日、住處、喜好、約定）會自動記在這裡；也可以按「＋ 新增」。" : "還沒有記憶。按「＋ 新增」記下你想讓角色記得的事。"}</li>`;
}
$("memList").addEventListener("click", (e) => {
  const b = e.target.closest("[data-mem]");
  if (!b) return;
  const k = b.dataset.mem;
  if (k[0] === "s") { fetch("/api/memory/" + encodeURIComponent(k.slice(1)), { method: "DELETE" }).then(refreshMemory); queueCtx(); return; }
  activeConv()?.memory.splice(Number(k.slice(1)), 1);
  saveSoon(); renderProfile(); queueCtx();
});
$("addMemory").addEventListener("click", async () => {
  const t = await dialog("新增記憶（每段對話都會用到，例如「喜歡喝無糖綠茶」）", { input: "" });
  if (!t || !t.trim()) return;
  const r = await fetch("/api/memory", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: t.trim().slice(0, 200) }) });
  if (!r.ok) toast((await r.json().catch(() => ({}))).error || "沒辦法新增");
  refreshMemory(); queueCtx();
});
$("editCard").addEventListener("click", () => openSettings("cards"));
$("profileBtn").addEventListener("click", () => {
  if (matchMedia("(max-width: 1180px)").matches) { $("app").classList.remove("side-open"); $("app").classList.toggle("profile-force"); return; }
  state.settings.profileOpen = !state.settings.profileOpen; saveSoon(); applyLook();
});
// 手機寬度的角色資料是底部面板（樣式在 style.css）：從拉桿往下拖，或內容已經捲到頂時從任何地方往下拖，
// 拖超過一段（或很快地往下滑）就關；沒拖夠會彈回去。內容還沒捲到頂時是一般的捲動。和開發板頁面 nslm_server_ui.html 的 sheetDrag 相同。
function sheetDrag(el, close) {
  let y0 = 0, dy = 0, t0 = 0, active = false, grip = false;
  el.addEventListener("touchstart", (e) => {
    active = false;
    if (e.touches.length !== 1 || !matchMedia("(max-width: 820px)").matches) return;
    grip = !!e.target.closest(".sheet-grip");
    active = grip || el.scrollTop <= 0;
    y0 = e.touches[0].clientY; dy = 0; t0 = performance.now();
  }, { passive: true });
  el.addEventListener("touchmove", (e) => {
    if (!active) return;
    dy = e.touches[0].clientY - y0;
    if (dy <= 0) {                           // 往上：交還給捲動（從拉桿開始的不捲）
      el.classList.remove("dragging"); el.style.transform = "";
      if (!grip && dy < -4) active = false;
      return;
    }
    if (e.cancelable) e.preventDefault();
    el.classList.add("dragging");
    el.style.transform = `translateY(${dy}px)`;
  }, { passive: false });
  const end = () => {
    if (!active) return;
    active = false;
    const fast = dy > 36 && dy / Math.max(1, performance.now() - t0) > 0.55;
    el.classList.remove("dragging"); el.style.transform = "";
    if (dy > Math.min(150, el.offsetHeight * 0.28) || fast) close();
    dy = 0;
  };
  el.addEventListener("touchend", end);
  el.addEventListener("touchcancel", end);
}
sheetDrag($("profile"), () => $("app").classList.remove("profile-force"));
$("headTitle").addEventListener("dblclick", () => renameConv(activeConv()));
$("keepTemp").addEventListener("click", () => {
  const conv = activeConv();
  if (!conv) return;
  conv.temp = false;
  if (conv.title === "臨時對話") conv.title = conv.messages.find((m) => m.role === "user")?.content.slice(0, 28) || "新對話";
  saveSoon(); renderAll(); toast("已儲存成一般對話");
});

// ---------------------------------------------------------------- 訊息
function statsText(m) {
  const s = m.stats, show = state.settings.stats;
  if (!s) return m.stopped ? "已停止" : "";
  if (s.guard) return "推論端防護的固定回覆";
  const parts = [];
  if (show.tokens) parts.push(`${s.tokens} token`);
  if (show.tps) parts.push(`${s.tps} token/秒`);
  if (show.ttft && s.ttft !== undefined) parts.push(`首字 ${s.ttft} 秒`);
  if (show.time) parts.push(`共 ${s.seconds} 秒`);
  if (show.stop) parts.push({ eos: "正常結束", length: "達長度上限", context_full: "上下文滿了" }[s.stop] ?? s.stop);
  else if (s.stop === "length") parts.push("達長度上限");
  if (m.stopped) parts.push("已停止");
  return parts.join(" · ");
}
function msgNode(m, idx, prev, conv) {
  const entry = convCard(conv);
  const row = document.createElement("div");
  const ai = m.role === "assistant";
  const cont = prev && prev.role === m.role && !prev.error && m.ts - prev.ts < 5 * 60e3 && !(ai && m.think);
  row.className = "msg " + m.role + (cont ? " cont" : "");
  row.dataset.idx = idx;
  const av = document.createElement("span");
  av.className = "av" + (ai ? " ai" : "");
  if (ai) paintAvatar(av, entry); else { av.textContent = (state.settings.nickname || "你").slice(0, 1); }
  row.append(av);
  const col = document.createElement("div");
  col.className = "col";
  if (!cont) {
    const nameColor = ai ? "" : ` style="color:${NAME_COLORS[state.settings.nameColor] || "var(--blue)"}"`;
    col.innerHTML = `<div class="who"><b class="${ai ? "name-ai" : "name-me"}"${nameColor}>${esc(ai ? cardName(entry) : state.settings.nickname || "你")}</b>${
      ai && state.settings.aiTag ? '<span class="ai-tag">AI</span>' : ""}<time>${stamp(m.ts)}</time></div>`;
  }
  if (ai && m.think && state.settings.showThink) col.append(thinkNode(m, false));
  if (ai && m.toolUse?.length) col.append(toolNode(m));
  const b = document.createElement("div");
  b.className = "body";
  b.innerHTML = m.error ? `<span class="err">${esc(m.content)}</span>` : md(m.content);
  col.append(b);
  if (ai) {
    const st = document.createElement("div");
    st.className = "stats";
    st.textContent = statsText(m);
    if (st.textContent) col.append(st);
  }
  row.append(col);
  const tools = document.createElement("div");
  tools.className = "tools";
  tools.setAttribute("role", "toolbar");
  tools.innerHTML = `<button class="ib" data-act="copy" title="複製" aria-label="複製">${icon("copy")}</button>${
    ai ? `<button class="ib" data-act="regen" title="重新生成" aria-label="重新生成">${icon("regen")}</button><button class="ib" data-act="speak" title="朗讀" aria-label="朗讀">${icon("speak")}</button>`
      : `<button class="ib" data-act="edit" title="編輯並重送" aria-label="編輯">${icon("edit")}</button>`
  }<button class="ib" data-act="delete" title="刪除" aria-label="刪除">${icon("trash")}</button>`;
  row.append(tools);
  return row;
}
function toolText(u) {
  const first = String(u.result || "").split("\n")[0].replace(/^-\s*[a-z0-9]+(（[^）]*）)?/i, "").trim();
  if (u.name === "mem_search") return /沒有相關記憶/.test(u.result || "") ? "想了一下，沒有相關的記憶" : `想起了：${first}`;
  if (u.name === "mem_save") return u.undone ? `已復原：${u.args.text || ""}` : /^已記住/.test(u.result || "") ? `記住了：${u.args.text || ""}` : (u.result || "沒有記下");
  if (u.name === "calc") return `算了一下：${u.result}`;
  if (u.name === "now") return "看了一下時間";
  return `${u.label || u.name}：${u.result || ""}`;
}
function toolNode(m) {
  const wrap = document.createElement("div");
  wrap.className = "tool-uses";
  wrap.innerHTML = m.toolUse.map((u, i) => `<span class="tool-chip ${u.risk === "yellow" ? "write" : ""}">${icon(u.name === "mem_save" ? "check" : u.name === "mem_search" ? "search" : "bulb", "s14")}<span>${esc(toolText(u))}</span>${
    u.undo && !u.undone ? `<button class="tool-undo" data-act="undo-tool" data-tool="${i}" title="從記憶庫拿掉這一筆">復原</button>` : ""}</span>`).join("");
  return wrap;
}
function thinkNode(m, open) {
  const wrap = document.createElement("div");
  const sec = m.thinkSec ? `已思考 ${m.thinkSec} 秒` : "思考中…";
  wrap.innerHTML = `<button class="think-btn" aria-expanded="${open}">${icon("bulb", "bulb")}<span class="tl">${sec}</span> · 推理強度：${EFFORT_LABEL[m.effort] || "中"}${icon("right", "chev")}</button><div class="think-body"${open ? "" : " hidden"}></div>`;
  wrap.lastChild.textContent = m.think;
  return wrap;
}
function renderMessages() {
  const conv = activeConv();
  const box = $("messages");
  const frag = document.createDocumentFragment();
  if (!conv || !conv.messages.length) {
    const entry = convCard(conv);
    const w = document.createElement("div");
    w.className = "welcome";
    const picks = [...state.cards, NONE_CARD].map((c) => `<button class="${c.id === entry.id ? "on" : ""}" data-pickcard="${esc(c.id)}">${esc(c.card ? c.card.name : "NS-LM 助理")}</button>`).join("");
    w.innerHTML = `<span class="av ai"></span><h2>${esc(cardName(entry))}</h2><p>${esc(entry.greeting || (entry.card ? "想聊什麼都可以。" : "我是 NS-LM，有什麼可以幫你的？"))}</p>
      <div class="suggest">${SUGGEST.map((s) => `<button>${esc(s)}</button>`).join("")}</div>
      <div class="card-choose"><span>要跟誰聊？開始聊天後角色就固定了</span><div>${picks}</div></div>`;
    paintAvatar(w.querySelector(".av"), entry);
    frag.append(w);
  } else {
    const start = Math.max(0, conv.messages.length - 200);   // 很長的對話只畫最後 200 則
    let day = "";
    conv.messages.slice(start).forEach((m, i) => {
      const d = new Date(m.ts).toLocaleDateString("zh-TW", { year: "numeric", month: "long", day: "numeric" });
      if (d !== day) {
        day = d;
        const h = document.createElement("div");
        h.className = "day";
        h.textContent = d;
        frag.append(h);
      }
      frag.append(msgNode(m, start + i, i ? conv.messages[start + i - 1] : null, conv));
    });
  }
  box.replaceChildren(frag);
  box.scrollTop = box.scrollHeight;
  if (state.call) renderCallChat();
}
$("messages").addEventListener("click", async (e) => {
  const pc = e.target.closest("[data-pickcard]");
  if (pc) {
    const conv = activeConv() || newConv();
    if (conv.messages.length) { toast("對話開始後不能換角色；要換角色請開新對話"); return; }
    conv.cardId = pc.dataset.pickcard;
    state.settings.defaultCard = conv.cardId;
    saveSoon(); renderAll();
    return;
  }
  const sug = e.target.closest(".suggest button");
  if (sug) { send(sug.textContent); return; }
  const tb = e.target.closest(".think-btn");
  if (tb) {
    const open = tb.getAttribute("aria-expanded") !== "true";
    tb.setAttribute("aria-expanded", String(open));
    tb.nextElementSibling.hidden = !open;
    return;
  }
  const btn = e.target.closest("button[data-act]");
  if (!btn) return;
  const conv = activeConv();
  const idx = Number(btn.closest(".msg").dataset.idx);
  const m = conv.messages[idx];
  const act = btn.dataset.act;
  if (act === "copy") { navigator.clipboard?.writeText(m.content).then(() => toast("已複製")); return; }
  if (act === "undo-tool") {          // 黃燈工具（mem_save）：從記憶庫拿掉模型剛記下的那一筆
    const u = m.toolUse?.[Number(btn.dataset.tool)];
    if (!u?.undo) return;
    fetch("/api/memory/" + encodeURIComponent(u.undo), { method: "DELETE" }).then(() => { u.undone = true; saveSoon(); renderMessages(); refreshMemory(); toast("已從記憶拿掉"); });
    return;
  }
  if (act === "speak") { speak(m.content, true); return; }
  if (state.sending) { toast("正在生成中"); return; }
  if (act === "delete") { conv.messages.splice(idx, 1); saveSoon(); renderMessages(); queueCtx(); return; }
  if (act === "edit") {
    $("input").value = m.content;
    conv.messages.splice(idx);
    saveSoon(); renderMessages(); autosize($("input")); $("input").focus();
    return;
  }
  if (act === "regen") {
    const lastUser = conv.messages.slice(0, idx).map((x) => x.role).lastIndexOf("user");
    if (lastUser < 0) return;
    const text = conv.messages[lastUser].content;
    conv.messages.splice(lastUser);
    renderMessages();
    send(text);
  }
});
$("msgSearch").addEventListener("input", (e) => {
  const q = e.target.value.trim().toLowerCase();
  const conv = activeConv();
  let first = null;
  for (const row of $("messages").querySelectorAll(".msg")) {
    const m = conv?.messages[Number(row.dataset.idx)];
    const hit = !!(q && m && m.content.toLowerCase().includes(q));
    row.classList.toggle("hit", hit);
    if (hit && !first) first = row;
  }
  first?.scrollIntoView({ block: "center" });
});

// ---------------------------------------------------------------- 朗讀（瀏覽器內建語音；語音模型接上前先用這個）
function speak(text, force = false) {
  if (!("speechSynthesis" in window)) { if (force) toast("這個瀏覽器不支援朗讀"); return; }
  if (!force && !state.settings.tts && !(state.call && state.call.speak)) return;
  const clean = String(text).replace(/（[^（）]*）/g, "").trim();
  if (!clean) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(clean);
  u.lang = "zh-TW";
  const v = speechSynthesis.getVoices().find((x) => /zh[-_]TW/i.test(x.lang)) || speechSynthesis.getVoices().find((x) => /^zh/i.test(x.lang));
  if (v) u.voice = v;
  speechSynthesis.speak(u);
}
$("ttsToggle").addEventListener("click", () => {
  state.settings.tts = !state.settings.tts;
  if (!state.settings.tts) window.speechSynthesis?.cancel();
  saveSoon(); applyLook();
  toast(state.settings.tts ? "會朗讀新的回覆（瀏覽器內建語音）" : "已關閉朗讀");
});

// ---------------------------------------------------------------- 送出與串流
function payloadFor(conv, text) {
  const entry = convCard(conv);
  const g = state.settings.gen;
  const effort = convEffort(conv);
  if (entry.v2?.adult && !state.adult && !state.adultHinted) {
    state.adultHinted = true;
    toast("這是 18+ 角色卡：到 設定 › 內容與安全 開啟成人模式後，才會進行成人內容");
  }
  return {
    message: text, model: convModel(conv),
    history: conv.messages.filter((m) => !m.error && (m.role === "user" || m.role === "assistant") && m.content).map((m) => ({ role: m.role, content: m.content })),
    card: entry.card, card_id: entry.id || "", user_nickname: state.settings.nickname || null, system: conv.system, memory: conv.memory || [], scene: conv.scene,
    history_turns: state.settings.turns, now: state.settings.clock ? nowText() : null,
    options: { thinking: convThink(conv), adult: state.adult, auto_memory: state.settings.autoMemory && !conv.temp, temp: !!conv.temp,
      tools: !!state.settings.toolMode, lore: !!state.settings.lore },
    gen: { ...g, greedy: state.settings.greedy, effort,
      max_think_tokens: modelInfo(convModel(conv))?.think_effort ? (state.info?.think_hard_cap || THINK_CAP_FALLBACK)
        : ((state.info?.efforts || {})[effort] || 80) },
    device: state.settings.device || "auto", allow_low_vram: !!state.allowLowVram, ctx: state.settings.ctx || 0,
  };
}
async function send(textArg) {
  const fromInput = textArg === undefined;
  const text = (textArg ?? $("input").value).trim();
  if (!text || state.sending) return;
  const conv = activeConv() || newConv();
  const body = payloadFor(conv, text);
  conv.messages.push({ role: "user", content: text, ts: Date.now() });
  if (conv.title === "新對話") conv.title = text.replace(/\s+/g, " ").slice(0, 28);
  conv.updated = Date.now();
  if (fromInput) { $("input").value = ""; autosize($("input")); }
  const thinking = body.options.thinking;
  const reply = { role: "assistant", content: "", think: "", ts: Date.now(), effort: convEffort(conv) };
  conv.messages.push(reply);
  renderMessages();
  renderConvList();
  renderHead();
  const row = $("messages").lastElementChild;
  const col = row.querySelector(".col");
  const bodyEl = row.querySelector(".body");
  bodyEl.classList.add("streaming");
  bodyEl.textContent = "";
  row.querySelector(".stats")?.remove();
  const ccBody = state.call ? $("ccList").querySelector(".cc-msg:last-child .body") : null;
  if (ccBody) { ccBody.classList.add("streaming"); ccBody.textContent = ""; }
  let thinkWrap = null, t0 = performance.now(), tText = 0, timer = 0, confirmInfo = null;
  const low = lowActive();
  const paint = () => {
    timer = 0;
    bodyEl.textContent = reply.content;
    if (ccBody) ccBody.textContent = reply.content;
    if (reply.think && state.settings.showThink) {
      if (!thinkWrap) { thinkWrap = thinkNode(reply, true); bodyEl.before(thinkWrap); }
      thinkWrap.querySelector(".think-body").textContent = reply.think;
    }
    if (state.call && reply.content) showCaption(reply.content);
    const box = $("messages");
    if (box.scrollHeight - box.scrollTop - box.clientHeight < 160) box.scrollTop = box.scrollHeight;
    if (ccBody) { const l = $("ccList"); l.scrollTop = l.scrollHeight; }
  };
  const schedule = () => { if (!timer) timer = low ? setTimeout(paint, 120) : requestAnimationFrame(paint); };

  setSending(true, thinking);
  state.abort = new AbortController();
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: state.abort.signal });
    if (!r.ok || !r.body) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.t === "text") {
          if (!tText) { tText = performance.now(); if (reply.think) reply.thinkSec = +((tText - t0) / 1000).toFixed(1); setTyping("正在輸入…"); }
          reply.content += ev.d; schedule();
        } else if (ev.t === "think") { reply.think += ev.d; schedule(); }
        else if (ev.t === "tool") { (reply.toolUse ||= []).push({ name: ev.name, label: ev.label, risk: ev.risk, result: ev.result, undo: ev.undo, args: ev.args || {} }); schedule(); }
        else if (ev.t === "status" && ev.msg === "loading") { setTyping("正在載入模型…"); t0 = performance.now(); }
        else if (ev.t === "status" && ev.msg === "exporting") { setTyping("第一次用 CPU：正在轉換模型，約 1 分鐘…"); t0 = performance.now(); }
        else if (ev.t === "done") {
          reply.content = ev.text; reply.stats = ev.stats;
          if (ev.stats?.ctx) conv.ctx = { used: ev.stats.ctx[0], max: ev.stats.ctx[1], parts: ev.stats.ctx_parts || null };
        } else if (ev.t === "confirm") confirmInfo = ev;           // 例如 GPU 記憶體不夠：問使用者，不當成錯誤
        else if (ev.t === "error") throw new Error(ev.msg);
      }
    }
  } catch (err) {
    if (err.name === "AbortError") reply.stopped = true;
    else { reply.error = true; reply.content = "出錯了：" + err.message; }
  } finally {
    if (timer) { low ? clearTimeout(timer) : cancelAnimationFrame(timer); }
    if (confirmInfo) {                     // 還沒生成：把這一輪拿掉，問完再重送
      conv.messages.splice(conv.messages.length - 2, 2);
      if (!conv.messages.length) conv.title = "新對話";
    }
    if (!reply.content && !reply.error) reply.content = reply.stopped ? "（已停止）" : "（沒有回覆）";
    if (!reply.think) delete reply.think;
    else if (!reply.thinkSec) reply.thinkSec = +((performance.now() - t0) / 1000).toFixed(1);
    conv.updated = Date.now();
    setSending(false);
    renderMessages();
    renderConvList();
    renderCtx();
    saveSoon();
    if (!reply.error && !reply.stopped && !confirmInfo) speak(reply.content);
    if (state.settings.autoMemory && !conv.temp) setTimeout(refreshMemory, 1200);   // 背景抽取完再更新面板
    if (state.call && !reply.error && !confirmInfo) showCaption(reply.content);
  }
  if (confirmInfo) await askConfirm(confirmInfo, text);
}
async function askConfirm(info, text) {
  const remote = (state.info?.models || []).some((m) => m.kind === "remote");
  const tail = remote ? "\n\n也可以按取消，再從輸入框右下的模型選單改用遠端伺服器的模型。" : "";
  const opts = info.kind === "low_vram" ? [["gpu", "仍然載入到 GPU"], ["cpu", "改用 CPU"], ["cancel", "取消"]] : [["cpu", "改用 CPU"], ["cancel", "取消"]];
  const pick = await choose((info.msg || "要繼續載入模型嗎？") + tail, opts);
  if (pick === "gpu") { state.allowLowVram = true; toast("照樣載入到 GPU（這次開啟網頁期間不再問）"); return send(text); }
  if (pick === "cpu") { state.settings.device = "cpu"; saveSoon(); renderChip(); toast("改用 CPU；可以在模型選單換回 GPU"); return send(text); }
  $("input").value = text; autosize($("input"));
}
function setTyping(text) {
  $("typing").hidden = !text;
  $("typingName").textContent = cardName(convCard(activeConv()));
  $("typingText").textContent = text || "";
}
function setSending(on, thinking = false) {
  state.sending = on;
  const b = $("send");
  b.classList.toggle("stop", on);
  b.title = on ? "停止生成" : "送出";
  b.setAttribute("aria-label", b.title);
  b.innerHTML = icon(on ? "stop" : "send", on ? "s14" : "s18");
  $("ccSend").disabled = on;
  setTyping(on ? (thinking ? "正在思考…" : "正在輸入…") : "");
  $("stage").classList.toggle("talking", on && !lowActive());
  applyLook();
}
$("send").addEventListener("click", () => (state.sending ? state.abort?.abort() : send()));
$("input").addEventListener("input", () => autosize($("input")));
function enterHandler(e, fn) {
  if (e.key !== "Enter" || e.isComposing) return;
  const wantSend = state.settings.enterSend ? !e.shiftKey : (e.ctrlKey || e.metaKey);
  if (wantSend) { e.preventDefault(); fn(); }
}
$("input").addEventListener("keydown", (e) => enterHandler(e, () => send()));

// ---------------------------------------------------------------- 上下文圓環
const CIRC = 2 * Math.PI * 9;
function ctxNumbers(conv) {
  const c = conv?.ctx;
  if (!c || !c.max) return null;
  const sys = c.parts?.system ?? 0, mem = c.parts?.memory ?? 0;
  return { used: c.used, max: c.max, sys, mem, chat: Math.max(0, c.used - sys - mem), parts: !!c.parts };
}
// 圓環一段一種顏色：rows = [[名稱, token 數, 顏色], …]，照順序接起來（圓環從正上方開始，順時針）
function ringSvg(rows, max) {
  let at = 0;
  return '<circle cx="12" cy="12" r="9" class="ring-bg"/>' + rows.filter(([, v]) => v > 0).map(([, v, color]) => {
    const len = Math.min(v / max, 1 - at) * CIRC, off = at * CIRC;
    at = Math.min(1, at + v / max);
    return `<circle cx="12" cy="12" r="9" class="ring-seg" style="stroke:${color};stroke-dasharray:${len.toFixed(2)} ${(CIRC - len).toFixed(2)};stroke-dashoffset:${(-off).toFixed(2)}"/>`;
  }).join("");
}
function ctxRows(conv) {
  const n = ctxNumbers(conv);
  if (!n) return [];
  return n.parts ? [["角色卡與系統指示", n.sys, "var(--accent)"], [`記憶（${allMemory(conv).length} 則）`, n.mem, "var(--amber)"], [`對話（${conv.messages.length} 則訊息）`, n.chat, "var(--blue)"]]
    : [["全部", n.used, "var(--accent)"]];
}
function renderCtx() {
  const conv = activeConv(), n = ctxNumbers(conv);
  const ring = $("ctxRing"), f = n ? n.used / n.max : 0;
  ring.innerHTML = ringSvg(ctxRows(conv), n ? n.max : 1);
  ring.classList.toggle("warn", f >= 0.75 && f < 0.92);
  ring.classList.toggle("full", f >= 0.92);
  if (!n) { $("ctxBtn").title = "上下文用量（送出訊息後更新）"; return; }
  $("ctxBtn").title = `上下文 ${n.used} / ${n.max}（${Math.round(f * 100)}%）`;
  $("ctxBtn").setAttribute("aria-label", `上下文用量 ${n.used} / ${n.max} token`);
  if (!$("ctxPop").hidden) renderCtxPop();
}
function renderCtxPop() {
  const conv = activeConv(), n = ctxNumbers(conv);
  if (!n) {
    $("ctxPop").innerHTML = `<b>上下文用量</b><p class="ctx-note" style="margin-top:8px">送出訊息（或模型載入）後就會顯示這段對話用了多少上下文。</p>`;
    return;
  }
  const f = n.used / n.max, rows = ctxRows(conv);
  $("ctxPop").innerHTML = `<div class="ctx-top"><svg class="ring${f >= 0.92 ? " full" : f >= 0.75 ? " warn" : ""}" viewBox="0 0 24 24" aria-hidden="true">${ringSvg(rows, n.max)}</svg>
    <div><b>上下文已用 ${Math.round(f * 100)}%</b><div class="hint">${n.used} / ${n.max} token</div></div></div>
    <div class="ctx-rows">${rows.map(([l, v, c]) => `<div><i style="background:${c}"></i><span>${esc(l)}</span><b>${v}</b></div>`).join("")}
      <div><i style="background:var(--line)"></i><span>還沒用到</span><b>${Math.max(0, n.max - n.used)}</b></div></div>
    <hr><p class="ctx-note">只送最近 ${state.settings.turns} 輪對話；滿了會只留最近一句重新開始。可以在 設定 › 模型與生成 調整。</p>`;
}
$("ctxBtn").addEventListener("click", (e) => { e.stopPropagation(); togglePop("ctxPop", "ctxBtn", renderCtxPop); });
function queueCtx() {   // 換角色卡、記憶、模型時重新估算（模型還沒載入就不算）
  clearTimeout(state.ctxTimer);
  state.ctxTimer = setTimeout(async () => {
    const conv = activeConv();
    if (!conv || state.sending) return;
    try {
      const r = await fetch("/api/context", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payloadFor(conv, "")) });
      if (!r.ok) return;
      const j = await r.json();
      conv.ctx = { used: j.total, max: j.max, parts: { system: j.system, memory: j.memory } };
      renderCtx();
    } catch { /* 伺服器沒回應 */ }
  }, 400);
}

// ---------------------------------------------------------------- 模型選單
function renderChip() {
  const conv = activeConv();
  const name = convModel(conv);
  $("chipModel").textContent = name ? modelLabel(name) : "沒有模型";
  const on = convThink(conv);
  $("chipThink").hidden = !on;
  $("chipEffort").textContent = EFFORT_LABEL[convEffort(conv)];
}
function devShort(d) { return d.id === "auto" ? "自動" : d.id === "cpu" ? "CPU" : d.id.replace("cuda:", "GPU "); }
async function refreshDevices() {
  try { const j = await (await fetch("/api/devices")).json(); if (state.info) { state.info.devices = j.devices; if (j.loaded) state.info.device = j.loaded; } } catch { /* 伺服器沒回應 */ }
}
function renderModelPop() {
  const conv = activeConv();
  const cur = convModel(conv);
  const avail = thinkAvail(cur);
  const on = convThink(conv);
  const effort = convEffort(conv);
  const eff = state.info?.efforts || {};
  const models = state.info?.models || [];
  const rowOf = (m) => {
    const remote = m.kind === "remote";
    const tag = remote ? '<span class="pill gray">遠端</span>' : modelLabel(m.name) === m.name.replace(/-r\d+$/, "") && /-r\d+$/.test(m.name) ? '<span class="pill pink">最新</span>' : /-Base$/.test(m.name) ? '<span class="pill gray">未微調</span>' : "";
    // 只顯示名稱（說明放在滑鼠提示）：上面最多 4 個，其餘收在「更多模型」
    return `<button class="mp-row slim${m.name === cur ? " on" : ""}" role="radio" aria-checked="${m.name === cur}" data-model="${esc(m.name)}" title="${esc(m.note || "")}">
      <span class="t"><span><b>${esc(modelLabel(m.name))}</b>${tag}</span></span>${icon("check", "chk")}</button>`;
  };
  const TOP = 4;
  let top = models.slice(0, TOP);
  const curM = models.find((m) => m.name === cur);
  if (curM && !top.includes(curM)) top = [...top.slice(0, TOP - 1), curM];      // 正在用的模型一定在上面
  const more = models.filter((m) => !top.includes(m));
  const rows = top.map(rowOf).join("") + (more.length
    ? `<button class="mp-row slim mp-more" data-mp="more" aria-expanded="${!!state.moreModels}"><span class="t"><span><b>更多模型</b><span class="seg-hint">${more.length} 個</span></span></span>${icon(state.moreModels ? "down" : "right", "s15")}</button>`
      + (state.moreModels ? `<div class="mp-morelist">${more.map(rowOf).join("")}</div>` : "") : "");
  const curInfo = modelInfo(cur);
  const devs = state.info?.devices || [];
  const sel = devs.find((d) => d.id === state.settings.device) || devs[0];
  const devSec = curInfo?.kind === "remote"
    ? `<div class="mp-effort mp-dev"><div class="h"><b>推理裝置</b><span class="seg-hint">在遠端伺服器「${esc(curInfo.server)}」上執行</span></div></div>`
    : `<div class="mp-effort mp-dev"><div class="h"><b>推理裝置</b><span class="seg-hint">${esc(sel ? sel.label + (sel.hint ? "：" + sel.hint : "") : "")}</span></div>
        <div class="segs" role="radiogroup" aria-label="推理裝置">${devs.map((d) => `<button class="${d.id === (sel && sel.id) ? "on" : ""}" role="radio" aria-checked="${d.id === (sel && sel.id)}" data-device="${esc(d.id)}" title="${esc(d.label + (d.hint ? "：" + d.hint : ""))}">${esc(devShort(d))}</button>`).join("")}</div></div>`;
  $("modelPop").innerHTML = `<div class="mp-head"><b>模型</b><span>${esc(state.info?.device || "還沒載入")}</span></div>
    <div class="mp-list" role="radiogroup" aria-label="模型">${rows || '<span class="hint" style="padding:8px 12px">沒有模型：到 設定 › 推理裝置與遠端 新增伺服器</span>'}</div>
    <div class="mp-sep"></div>
    <div class="mp-sec">
      ${devSec}
      <div class="mp-effort${avail ? "" : " off"}"><div class="h"><b>推理強度</b><span class="seg-hint">${avail ? "" : "這個模型沒有思考模式"}</span></div>
        <div class="segs" role="radiogroup" aria-label="推理強度">${effortSegs(on ? effort : "off", "data-effort")}</div>
        <div class="seg-hint" style="margin-top:8px">${esc(on ? effortHint(cur, effort) : "不思考，直接回答（最快）")}</div></div>
    </div>
    <button class="mp-link" data-mp="devices">${icon("gear", "s17")}<span>推理裝置與遠端伺服器</span>${icon("right", "s15")}</button>
    <button class="mp-link" data-mp="settings">${icon("sliders", "s17")}<span>生成參數：溫度 ${state.settings.gen.temperature} · top_p ${state.settings.gen.top_p} · 長度 ${state.settings.gen.max_new_tokens}</span>${icon("right", "s15")}</button>`;
}
$("modelChip").addEventListener("click", (e) => {
  e.stopPropagation();
  togglePop("modelPop", "modelChip", renderModelPop);
  if (!$("modelPop").hidden) refreshDevices().then(() => { if (!$("modelPop").hidden) renderModelPop(); });   // 顯示目前剩多少顯存
});
$("modelPop").addEventListener("click", (e) => {
  e.stopPropagation();
  const conv = activeConv() || newConv();
  const m = e.target.closest("[data-model]");
  if (m) { conv.model = m.dataset.model; state.settings.model = m.dataset.model; queueCtx(); }
  const ef = e.target.closest("[data-effort]");
  if (ef) {
    const k = ef.dataset.effort;
    conv.think = k !== "off"; state.settings.think = conv.think;
    if (k !== "off") { conv.effort = k; state.settings.effort = k; }
    queueCtx();
  }
  const dv = e.target.closest("[data-device]");
  if (dv) { state.settings.device = dv.dataset.device; toast(`本機模型改用 ${dv.title || dv.textContent}（下一則訊息生效）`); }
  const act = e.target.closest("[data-mp]")?.dataset.mp;
  if (act === "more") { state.moreModels = !state.moreModels; renderModelPop(); return; }
  if (act === "settings") { closePops(); openSettings("model"); return; }
  if (act === "devices") { closePops(); openSettings("devices"); return; }
  saveSoon(); renderModelPop(); renderChip();
});

// ---------------------------------------------------------------- 附加檔案、預留功能
$("attachBtn").addEventListener("click", (e) => { e.stopPropagation(); togglePop("attachMenu", "attachBtn"); });
document.addEventListener("click", (e) => {
  const r = e.target.closest("[data-reserved]");
  if (r) { toast(r.dataset.reserved); return; }
  if (!e.target.closest(".pop")) closePops();
});

// ---------------------------------------------------------------- 側欄
function toggleSide() {
  if (matchMedia("(max-width: 820px)").matches) { $("app").classList.toggle("side-open"); return; }
  state.settings.sideOpen = !state.settings.sideOpen; saveSoon(); applyLook();
}
// 寬螢幕收合後側欄剩一排圖示（像 Gemini）：LOGO＝展開，搜尋＝展開並把游標放進搜尋框
const railMode = () => !state.settings.sideOpen && !matchMedia("(max-width: 820px)").matches;
function openSearch() { if (railMode()) toggleSide(); $("search").focus(); }
$("sideLogo").addEventListener("click", () => { if (railMode()) toggleSide(); });
$("searchBox").addEventListener("click", (e) => { if (railMode()) { e.preventDefault(); openSearch(); } });
$("searchBox").addEventListener("keydown", (e) => {
  if (e.target === e.currentTarget && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openSearch(); }
});
$("sideClose").addEventListener("click", toggleSide);
$("sideOpen").addEventListener("click", toggleSide);
$("scrim").addEventListener("click", () => $("app").classList.remove("side-open", "profile-force"));
$("search").addEventListener("input", renderConvList);
$("newChat").addEventListener("click", () => {
  if (state.sending) { toast("正在生成中，先按停止"); return; }
  const cur = activeConv();
  if (!(cur && !cur.temp && !cur.messages.length)) newConv();
  renderAll(); $("input").focus(); $("app").classList.remove("side-open");
});
$("tempChat").addEventListener("click", () => {
  if (state.sending) { toast("正在生成中，先按停止"); return; }
  const cur = activeConv();
  if (!(cur && cur.temp && !cur.messages.length)) newConv({ temp: true });
  renderAll(); $("input").focus(); $("app").classList.remove("side-open");
});

// ---------------------------------------------------------------- 設定
const SECTIONS = [
  ["使用者設定", [["profile", "我的個人資料"], ["look", "外觀"], ["voice", "語音與視訊"], ["keys", "輸入與快捷鍵"], ["lang", "語言與時間"]]],
  ["模型", [["model", "模型與生成"], ["devices", "推理裝置與遠端"], ["cards", "角色卡"], ["memory", "記憶"], ["tools", "工具"]]],
  ["進階", [["safety", "內容與安全"], ["data", "資料與隱私"], ["about", "關於與狀態"]]],
];
const SET_ICONS = { profile: "user", look: "image", voice: "mic", keys: "edit", lang: "chat", model: "bulb", devices: "bolt", cards: "file", memory: "temp",
  tools: "sliders", safety: "shield", data: "copy", about: "gear" };
const TITLES = Object.fromEntries(SECTIONS.flatMap(([, items]) => items));
function openSettings(page) {
  if (page) state.page = page;
  if (state.page === "devices") refreshDevices().then(() => { if (!$("settings").hidden && state.page === "devices") renderSettings(); });
  state.adultAsk = false;
  closePops();
  $("app").classList.remove("profile-force");      // 手機：從角色資料面板按「編輯角色卡」進來時把面板收掉
  $("settings").hidden = false;
  renderSettings();
}
function closeSettings() { $("settings").hidden = true; applyLook(); renderAll(); }
$("openSettings").addEventListener("click", () => openSettings());
$("closeSettings").addEventListener("click", closeSettings);
const sw = (key, on, extra = "") => `<button class="sw ${extra}" role="switch" aria-checked="${!!on}" data-toggle="${key}"></button>`;
const row = (label, hint, right) => `<div class="row"><span class="lbl"><span>${label}</span>${hint ? `<span class="hint">${hint}</span>` : ""}</span>${right}</div>`;
function renderSettings() {
  const s = state.settings;
  const q = ($("setSearch").value || "").trim();
  $("setTitle").textContent = TITLES[state.page];
  $("setMeName").textContent = s.nickname || "你";
  $("setMeAv").textContent = (s.nickname || "你").slice(0, 1);
  $("setNav").innerHTML = SECTIONS.map(([cap, items]) => {
    const shown = items.filter(([, label]) => !q || label.includes(q));
    return shown.length ? `<div class="set-cap">${cap}</div>` + shown.map(([id, label]) =>
      `<button class="set-item${id === state.page ? " on" : ""}" data-page="${id}" ${id === state.page ? 'aria-current="page"' : ""}>${icon(SET_ICONS[id])}${label}</button>`).join("") : "";
  }).join("") +
    `<div class="set-foot"></div><div class="set-ver">NSLM-2 WebUI<br>後端：${state.info ? "已連線" : "沒有連線"}${state.info?.device ? " · " + esc(state.info.device) : ""}</div>`;
  const mobileNav = `<select class="sel set-mobile-nav" data-pagesel aria-label="設定分類">${SECTIONS.flatMap(([, it]) => it).map(([id, l]) => `<option value="${id}"${id === state.page ? " selected" : ""}>${l}</option>`).join("")}</select>`;
  $("setContent").innerHTML = mobileNav + (PAGES[state.page] || (() => ""))(s);
  for (const av of $("setContent").querySelectorAll("[data-av]")) paintAvatar(av, cardById(av.dataset.av) || NONE_CARD);
}
const PAGES = {
  profile: (s) => `<div class="card">
      <label class="field">你的暱稱<input data-input="nickname" value="${esc(s.nickname)}" maxlength="24" placeholder="例如：小晴"><span class="hint">角色會用這個名字記得你；角色怎麼稱呼你（例如「主人」）寫在角色卡裡。</span></label>
      ${row("頭像", "顯示在訊息旁邊", '<span class="pill amber">預留</span>')}
      <div><span>名字顏色</span><div class="chips" style="margin-top:8px">${Object.entries(NAME_COLORS).map(([n, c]) => `<button class="${s.nameColor === n ? "on" : ""}" data-namecolor="${n}"><span style="color:${c}">●</span> ${n}</button>`).join("")}</div></div>
    </div>`,
  look: (s) => {
    const low = lowActive();
    return `<div class="card${low ? " green" : ""}">
      <div class="row top"><span class="ic-box green">${icon("bolt")}</span><span class="lbl"><b>低效能模式（節能）</b><p class="desc" style="margin-top:6px">同一個介面、同樣的功能，只關掉吃效能的部分。適合筆電用電池、手機或開發板，也能讓 GPU 專心跑模型。</p></span>${sw("low", s.low, "green")}</div>
      <div style="padding-left:48px"><span class="hint">${low ? (s.low ? "已關閉：" : "已自動開啟，關閉了：") : "開啟後會關閉："}</span>
        <div class="chips green" style="margin-top:8px;opacity:${low ? 1 : .6}"><span>介面動畫與轉場</span><span>頭像動態</span><span>陰影效果</span><span>通話自動載入 Live2D／3D</span><span>串流逐字更新（改成約每 0.12 秒）</span></div></div>
      <hr style="border:0;height:1px;background:var(--line2);margin:0">
      ${row("自動開啟", `沒有獨立顯示卡、筆電用電池時自動切到低效能模式${state.autoLowHit ? "（這台裝置符合條件）" : ""}`, sw("autoLow", s.autoLow, "green"))}
    </div>
    <div class="card"><b>主題</b><div class="segs dark neutral">${[["dark", "深色"], ["light", "淺色"], ["auto", "跟系統一樣"]].map(([id, l]) => `<button class="${s.theme === id ? "on" : ""}" data-theme-pick="${id}">${l}</button>`).join("")}</div></div>
    <div class="card"><b>閱讀與訊息</b>
      ${row("介面動畫", low ? "低效能模式開啟中，已關閉" : "低效能模式會關閉", sw("anim", s.anim && !low) )}
      ${row("Markdown 格式", "粗體、清單、程式碼", sw("markdown", s.markdown))}
      ${row("動作描寫變淡", "（括號裡的動作）用淡色斜體", sw("dimAct", s.dimAct))}
      ${row("角色名字旁顯示「AI」標籤", "預設關閉，聊起來更像在跟真人說話", sw("aiTag", s.aiTag))}
      <div><span>訊息底下顯示</span><div class="chips" style="margin-top:8px">${[["tps", "生成速度 token/秒"], ["tokens", "token 數"], ["ttft", "首字延遲"], ["time", "總時間"], ["stop", "停止原因"]].map(([k, l]) => `<button class="${s.stats[k] ? "on" : ""}" data-stat="${k}">${l}</button>`).join("")}</div></div>
    </div>`;
  },
  voice: (s) => {
    const o = s.stageOpt;
    const opts = {
      live2d: [["Live2D 模型", o.live2dModel], ["待機動作", o.idle], ["嘴型同步", o.lipsync ? "開" : "關"]],
      "3d": [["3D 模型", o.model3d], ["光照", { none: "無光照", glsl: "GLSL 光照", holo: "全息投影" }[o.light]], ["地面網格", o.grid ? "開" : "關"], ["預設動作", o.action]],
      avatar: [["頭像", "角色卡頭像"], ["說話音量波形", "開"]],
    }[s.stage];
    return `<div class="card"><div class="grid2">
        <label class="field">輸入裝置<select class="sel" disabled><option>預設麥克風</option></select></label>
        <label class="field">輸出裝置<select class="sel" disabled><option>預設喇叭</option></select></label></div>
      <span class="hint">語音辨識（Whisper）接上後才會用到麥克風；目前通話時可以用打字。</span></div>
    <div class="card"><b>通話舞台</b>
      <div><span>舞台模式</span><span class="hint">　低效能模式開啟時先用頭像</span>
        <div class="segs dark neutral">${[["live2d", "Live2D"], ["3d", "3D 模型"], ["avatar", "頭像"]].map(([id, l]) => `<button class="${s.stage === id ? "on" : ""}" data-stage="${id}">${l}</button>`).join("")}</div></div>
      ${s.stage === "3d" ? `<div><span>光照</span><div class="segs dark neutral">${[["none", "無光照"], ["glsl", "GLSL 光照"], ["holo", "全息投影"]].map(([id, l]) => `<button class="${o.light === id ? "on" : ""}" data-light="${id}">${l}</button>`).join("")}</div></div>
        ${row("地面網格", "", sw("stageOpt.grid", o.grid))}` : ""}
      ${s.stage === "live2d" ? row("嘴型同步", "語音合成接上後依音量開合", sw("stageOpt.lipsync", o.lipsync)) : ""}
      ${opts.filter(([l]) => !["光照", "地面網格", "嘴型同步"].includes(l)).map(([l, v]) => `<div class="kv"><span>${l}</span><span class="v">${esc(v)}</span></div>`).join("")}
      <span class="hint">Live2D／3D 模型檔還沒放進來；放進來之前舞台會顯示頭像。</span>
    </div>
    <div class="card"><b>通話</b>
      <div class="kv"><span>語音辨識</span><span class="pill amber">預留：Whisper</span></div>
      <div class="kv"><span>語音合成（朗讀回覆）</span><span class="v">先用瀏覽器內建語音</span></div>
      <div class="kv"><span>攝影機</span><span class="pill amber">預留：視覺模型推出後</span></div></div>`;
  },
  keys: (s) => `<div class="card">
      ${row("Enter 送出訊息", s.enterSend ? "Shift＋Enter 換行" : "關閉時用 Ctrl＋Enter 送出", sw("enterSend", s.enterSend))}
      <div class="kv"><span>收合／展開側欄</span><span class="v">Ctrl＋B</span></div>
      <div class="kv"><span>搜尋對話</span><span class="v">Ctrl＋K</span></div>
      <div class="kv"><span>快速聚焦輸入框</span><span class="v">/</span></div>
      <div class="kv"><span>關閉設定、通話、選單</span><span class="v">ESC</span></div></div>`,
  lang: (s) => `<div class="card"><div class="kv"><span>介面語言</span><span class="v">繁體中文（台灣）</span></div><div class="kv"><span>時間格式</span><span class="v">24 小時制</span></div><div class="kv"><span>時區</span><span class="v">跟系統一樣</span></div></div>`,
  model: (s) => {
    const eff = state.info?.efforts || {};
    return `<div class="card">
      ${row("預設模型", "新對話使用的模型；每段對話可以在輸入框下方右側切換", `<select class="sel" data-select="model">${(state.info?.models || []).map((m) => `<option value="${esc(m.name)}"${m.name === convModel(null) ? " selected" : ""}>${esc(modelLabel(m.name))}</option>`).join("")}</select>`)}
      ${row("推理強度（預設）", `選「關」就不思考、直接回答。強度引導思考的深度（題目需要才想深，簡單的事照樣簡短）：新模型 ${Object.entries(EFFORT_LABEL).map(([k, l]) => `${l} 約 ${(state.info?.think_effort_depth || THINK_DEPTH_FALLBACK)[k]}`).join("、")} token，硬上限 ${state.info?.think_hard_cap || THINK_CAP_FALLBACK}。舊模型（r4 以前）換算成上限：${Object.entries(EFFORT_LABEL).map(([k, l]) => `${l} ${eff[k] || ""}`).join("、")} token`, "")}
      <div class="segs dark" style="margin-top:0">${effortSegs(s.think ? s.effort : "off", "data-defeffort")}</div>
      ${row("顯示思考過程", "在回覆上方顯示可展開的「已思考 X 秒」，關掉就只看到回覆", sw("showThink", s.showThink))}</div>
    <div class="card"><div class="row"><b class="lbl">生成參數</b><div class="chips">${[["stable", "穩定"], ["balanced", "平衡"], ["creative", "有創意"]].map(([k, l]) => `<button class="${s.preset === k ? "on" : ""}" data-preset="${k}">${l}</button>`).join("")}</div></div>
      ${SLIDERS.map(([k, l, mn, mx, st, h]) => `<label class="slider"><span class="h"><span>${l}</span><b data-val="${k}">${s.gen[k]}</b></span><input type="range" min="${mn}" max="${mx}" step="${st}" value="${s.gen[k]}" data-gen="${k}" ${s.greedy && k !== "max_new_tokens" ? "disabled" : ""}><span class="hint">${h}</span></label>`).join("")}
      ${row("固定回覆（greedy）", "每次都選機率最高的字；測試時用", sw("greedy", s.greedy))}</div>
    <div class="card"><b>上下文與歷史</b>
      <label class="slider"><span class="h"><span>保留最近幾輪對話</span><b data-val="turns">${s.turns} 輪</b></span><input type="range" min="1" max="40" step="1" value="${s.turns}" data-turns></label>
      ${(() => {
        const mi = modelInfo(convModel(activeConv())) || (state.info?.models || [])[0] || {};
        const mx = mi.ctx_max || 0;
        const opts = [[0, "預設"], [2048, "2K"], [4096, "4K"], [8192, "8K"], [16384, "16K"], [32768, "32K"], [65536, "64K"], [131072, "128K"]];
        return `<div class="field">推理上下文長度<div class="segs dark">${opts.map(([k, l]) => `<button class="${(s.ctx || 0) === k ? "on" : ""}" data-ctx="${k}" ${k && mx && k > mx ? "disabled" : ""}>${l}</button>`).join("")}</div>
          <span class="hint">模型最多支援 ${mx ? mx.toLocaleString() : "?"} token，現在用 ${(mi.ctx || 0).toLocaleString() || "?"}；「預設」是 8K 和模型上限取小的。越長越佔顯示卡記憶體、模型離訓練長度越遠效果越差；改了下一則訊息會重新載入模型。</span></div>`;
      })()}
      <div class="kv"><span>上下文滿了時</span><span class="v">只留最近一句重新開始</span></div></div>`;
  },
  devices: (s) => {
    const devs = state.info?.devices || [];
    const sel = devs.find((d) => d.id === s.device) || devs[0];
    const servers = state.info?.remotes || [];
    const ed = state.editRemote ? servers.find((x) => x.id === state.editRemote) : null;
    return `<div class="card"><b>推理裝置</b><p class="desc">這台電腦上的模型要用哪個裝置跑。遠端伺服器上的模型在那台機器跑，不看這裡。GPU 記憶體不夠時會先問你要不要照樣載入，不會直接擋掉。</p>
      <div class="card-pick">${devs.map((d) => `<button class="${d.id === (sel && sel.id) ? "on" : ""}" data-defdevice="${esc(d.id)}"><span>${esc(d.label)}<span class="hint">　${esc(d.hint || "")}</span></span></button>`).join("")}</div>
      <div class="kv"><span>目前載入</span><span class="v">${esc(state.info?.device || "還沒載入")}</span></div>
      ${state.allowLowVram ? `<div class="row"><span class="lbl"><span>GPU 記憶體不夠時照樣載入</span><span class="hint">這次開啟網頁期間不再詢問</span></span><button class="btn soft" data-ract="ask-again">恢復詢問</button></div>` : ""}</div>
    <div class="card"><div class="row"><b class="lbl">遠端伺服器<span class="hint" style="display:block;font-weight:400">輸入 NSLM 伺服器的網址就能用那台機器上的模型；模型清單從伺服器抓，會出現在輸入框右下的模型選單。取樣、記憶、角色卡與安全防護仍在這台做。</span></b><button class="btn soft" data-ract="refresh">重新整理</button></div>
      ${servers.length ? servers.map((x) => `<div class="list-row remote-row"><span class="grow"><b>${esc(x.name)}</b><span class="pill ${x.ok ? "green" : "amber"}">${x.ok ? "已連線" : x.ok === false ? "連不上" : "檢查中"}</span>
          <span class="hint" style="display:block">${esc(x.url)}${x.has_key ? " · 有 API key" : ""}${x.device ? " · " + esc(x.device) : ""}</span>
          <span class="hint" style="display:block">${x.ok ? "模型：" + esc(x.models.join("、") || "沒有") : esc(x.error || "")}</span></span>
          <button class="btn ghost" data-ract="edit" data-rid="${esc(x.id)}">編輯</button><button class="ib sm" data-ract="del" data-rid="${esc(x.id)}" aria-label="刪除伺服器" title="刪除">${icon("x", "s15")}</button></div>`).join("")
        : '<span class="hint">還沒有遠端伺服器</span>'}
      <div class="grid2" style="margin-top:6px"><label class="field">名稱<input id="rName" maxlength="40" placeholder="例如：開發板" value="${esc(ed?.name || "")}"></label>
        <label class="field">網址<input id="rUrl" placeholder="例如：http://192.168.0.10:8080" value="${esc(ed?.url || "")}"></label></div>
      <label class="field">API key（選填）<input id="rKey" type="password" placeholder="${ed?.has_key ? "留空＝沿用原本的 key" : "伺服器有設定才需要"}"><span class="hint">存在這台電腦的 webui/remotes.json，只用來連這台伺服器。</span></label>
      <div class="btn-row left"><button class="btn soft" data-ract="test">測試連線</button><button class="btn primary" data-ract="save">${ed ? "儲存變更" : "新增伺服器"}</button>${ed ? '<button class="btn ghost" data-ract="cancel">取消編輯</button>' : ""}</div>
      <div class="r-result" id="rResult"></div></div>`;
  },
  cards: () => {
    const conv = activeConv();
    const cur = convCard(conv);
    const editing = state.editCard ?? cur.id;
    const entry = cardById(editing) || NONE_CARD;
    const locked = !entry.card || entry.builtin;
    const v = entry.v2 || {};
    const ro = locked ? "readonly" : "";
    const lines = (a) => (a || []).join("\n");
    const f = (k, label, hint, val, area, rows) => `<label class="field">${label}${area ? `<textarea data-v2="${k}" rows="${rows || 3}" ${ro}>${esc(val ?? "")}</textarea>` : `<input data-v2="${k}" value="${esc(val ?? "")}" ${ro}>`}${hint ? `<span class="hint">${hint}</span>` : ""}</label>`;
    const loreText = (v.lore || []).map((e) => `${(e.keys || []).join("、")}：${e.text}`).join("\n");
    const exText = (v.examples || []).map((e) => `${e.user} => ${e.reply}`).join("\n");
    const disc = v.ai_disclosure || "immersive";
    const def = cardById(state.settings.defaultCard) ?? NONE_CARD;
    const started = !!conv?.messages.length;
    return `<div class="card"><b>角色卡</b><p class="desc">角色卡綁定對話：對話開始後就不能換角色，要跟別的角色聊請開新對話。這裡選的是「新對話預設的角色」；點「編輯」可以修改角色卡的內容。</p>
      <div class="card-pick">${[...state.cards, NONE_CARD].map((c) => `<button class="${c.id === def.id ? "on" : ""}" data-usecard="${esc(c.id)}"><span class="av ai" data-av="${esc(c.id)}"></span><span>${esc(c.card ? c.card.name : "NS-LM 助理（不使用角色卡）")}<span class="hint">${c.builtin ? "　內建" : c.card ? "　自訂" : "　一般助理"}${c.id === def.id ? "　· 新對話預設" : ""}${conv && c.id === cur.id ? (started ? "　· 這段對話使用中" : "　· 這段對話") : ""}</span></span>${c.card ? `<span class="pill ${c.id === editing ? "pink" : "gray"}" data-editcard="${esc(c.id)}">${c.id === editing ? "編輯中" : "編輯"}</span>` : ""}</button>`).join("")}</div>
      <div class="btn-row left"><button class="btn soft" data-cardact="new">${icon("plus", "s15")}新增角色卡</button><button class="btn soft" data-cardact="import">匯入（.yaml／.json）</button></div></div>
    ${entry.card ? `<div class="card"><div class="row"><b class="lbl">${esc(entry.card.name)}</b>${entry.builtin ? '<span class="pill gray">內建 · 只能複製後修改</span>' : '<span class="pill pink">存在伺服器的 webui/cards/</span>'}</div>
      <p class="desc">NSLM 角色卡 v2：★ 的欄位每一輪都會放進模型的上下文，請寫短；細節放「設定集」，問到才放。沒寫的設定模型不會自己編。安全底線（不進行成人內容、不情緒勒索、未成年保護）會自動加上。</p>
      <div class="grid2">${f("name", "★ 名稱", "", v.name)}${f("self_ref", "★ 自稱", "角色怎麼稱呼自己，例如「我」「長門櫻」", v.self_ref)}</div>
      <div class="grid2">${f("user_ref", "★ 稱呼使用者", "例如「你」「主人」「旅行者」", v.user_ref)}${f("relationship", "★ 和使用者的關係", "可留空", v.relationship)}</div>
      ${f("identity", "★ 身分", "一句話：角色是誰、做什麼（常駐設定合計最多 2048 字）", v.identity)}
      <div class="grid2">${f("appearance", "★ 外觀", "可留空", v.appearance)}${f("world", "★ 世界觀", "現代台灣可留空", v.world)}</div>
      <div class="grid2">${f("personality", "★ 個性", "一行一項，最多 6 項", lines(v.personality), true)}${f("speech", "★ 說話方式", "一行一件事，最多 5 項", lines(v.speech), true)}</div>
      <div class="grid2">${f("catchphrases", "★ 口頭禪", "一行一個，最多 4 個，可留空", lines(v.catchphrases), true, 2)}${f("rules", "★ 角色的規矩", "一行一件事，最多 6 項（安全底線不用寫）", lines(v.rules), true, 2)}</div>
      <div class="field">★ 被問「你是不是 AI」時<div class="segs dark">${[["immersive", "沉浸扮演（認真跳出故事才承認）"], ["honest", "被真誠問到就承認"]].map(([k, l]) => `<button class="${disc === k ? "on" : ""}" data-disc="${k}" ${locked ? "disabled" : ""}>${l}</button>`).join("")}</div></div>
      <div class="grid2"><div class="field">內容分級<div class="segs dark">${[["0", "一般"], ["1", "18+（成人與性內容）"]].map(([k, l]) => `<button class="${(v.adult ? "1" : "0") === k ? "on" : ""}" data-adultcard="${k}" ${locked ? "disabled" : ""}>${l}</button>`).join("")}</div><span class="hint">18+ 要同時在「內容與安全」開啟成人模式；對方未成年時一律停止</span></div>
      <div class="field">加上「不情緒勒索」<div class="segs dark">${[["1", "加上"], ["0", "不加"]].map(([k, l]) => `<button class="${(v.no_guilt_trip === false ? "0" : "1") === k ? "on" : ""}" data-guilt="${k}" ${locked ? "disabled" : ""}>${l}</button>`).join("")}</div></div></div>
      ${f("greeting", "開場白", "新對話時角色說的第一句話", v.greeting, true, 2)}
      ${f("lore", "設定集", "一行一段：「關鍵詞、關鍵詞：內容」。訊息裡出現關鍵詞才會放進那一輪（要開「設定集檢索」），每段 300 字以內", loreText, true, 4)}
      ${f("examples", "對話範例", "一行一則：「使用者的話 => 角色的回覆」。不會常駐，給生成訓練資料與評測用", exText, true, 3)}
      <details class="card-preview"><summary>模型實際看到的設定（${Object.values(entry.card || {}).join("").length} 字）</summary><pre>${esc([["name", "名稱"], ["self_ref", "自稱"], ["user_ref", "稱呼使用者"], ["style", "語氣"], ["background", "背景"], ["boundaries", "界線"]].filter(([k]) => entry.card?.[k]).map(([k, l]) => `${l}：${entry.card[k]}`).join("\n"))}</pre></details>
      ${(entry.errors || []).concat(entry.warnings || []).length ? `<div class="hint warn">${(entry.errors || []).map((w) => "✖ " + esc(w)).concat((entry.warnings || []).map((w) => "△ " + esc(w))).join("<br>")}</div>` : ""}
      <div class="btn-row"><button class="btn ghost" data-cardact="export">匯出</button><button class="btn ghost" data-cardact="copy">複製成新角色卡</button>${locked ? "" : '<button class="btn danger" data-cardact="delete">刪除</button><button class="btn primary" data-cardact="save">儲存</button>'}</div></div>` : ""}
    <div class="card"><b>這段對話的系統指示與情境</b>
      <label class="field">系統指示<textarea data-conv="system" rows="3" placeholder="例如：回答盡量簡短。">${esc(conv?.system || "")}</textarea></label>
      <label class="field">情境<textarea data-conv="scene" rows="2" placeholder="例如：下雨的週末午後，兩人在家裡。">${esc(conv?.scene || "")}</textarea></label></div>`;
  },
  memory: (s) => {
    const conv = activeConv();
    const facts = memFacts(), old = (state.mem.facts || []).filter((f) => f.valid_to), notes = (state.mem.notes || []).slice().reverse();
    const srow = (id, text, sub) => `<div class="list-row"><span class="grow">${esc(text)}<span class="hint" style="display:block">${esc(sub)}</span></span><button class="ib sm" data-delmem="s${esc(id)}" aria-label="忘掉">${icon("x", "s15")}</button></div>`;
    const list = (items) => items.length ? items.map((t, i) => `<div class="list-row"><span class="grow">${esc(t)}</span><button class="ib sm" data-delmem="c${i}" aria-label="刪除">${icon("x", "s15")}</button></div>`).join("") : '<span class="hint">還沒有記憶</span>';
    return `<div class="card">${row("自動記住", "聊天時明講的事（生日、住處、工作、過敏、喜好、約定、「幫我記住…」）會在回覆送出後自動記下；密碼、證號、卡號、電話不記。臨時對話不記。", sw("autoMemory", s.autoMemory))}</div>
      <div class="card"><div class="row"><b class="lbl">檔案卡<span class="hint" style="display:block;font-weight:400">每次對話都會帶上；同一項有新的說法時，舊的會結束但保留歷史</span></b></div>
        ${facts.length ? facts.map((f) => srow(f.id, f.text, `自 ${since(f.valid_from)} · ${f.source}`)).join("") : '<span class="hint">還沒有</span>'}
        ${old.length ? `<details><summary class="hint">以前的（${old.length}）</summary>${old.map((f) => `<div class="list-row"><span class="grow hint">${esc(f.text)}（${since(f.valid_from)}–${since(f.valid_to)}）</span></div>`).join("")}</details>` : ""}</div>
      <div class="card"><div class="row"><b class="lbl">筆記<span class="hint" style="display:block;font-weight:400">事件、約定、要記住的事；和你說的話相關時才會被想起來</span></b><button class="btn soft" data-addmem="g">＋ 新增</button></div>
        ${notes.length ? notes.map((n) => srow(n.id, n.text, `${since(n.time)} · ${n.source}${n.uses ? ` · 想起 ${n.uses} 次` : ""}`)).join("") : '<span class="hint">還沒有</span>'}</div>
      <div class="card"><div class="row"><b class="lbl">這段對話的記憶<span class="hint" style="display:block;font-weight:400">只跟著目前的對話</span></b><button class="btn soft" data-addmem="c" ${conv ? "" : "disabled"}>＋ 新增</button></div>${list(conv?.memory || [])}</div>
      <div class="card">${row("清空記憶庫", "檔案卡與筆記全部清掉（帳本保留紀錄）", '<button class="btn danger" data-data="memclear">清空</button>')}</div>`;
  },
  tools: () => `<div class="card">${row("工具模式（實驗）", "讓模型自己決定什麼時候查記憶、記下新的事（回覆上方會出現「想起了」「記住了」，記錯了可以按復原）。關閉時由程式自動召回記憶。", sw("toolMode", state.settings.toolMode))}
      ${row("現在時間", `讓模型知道現在幾點、幾號、星期幾：問到時間、日期、星期時，在那一句前面附上「${esc(nowText())}」；沒問到就不附（每一句都附時，回覆會常常扯到日期）`, sw("clock", state.settings.clock))}
      ${row("設定集檢索", "長門櫻卡：問到常夜界、神樹、禍墮、她的過去，或問她的生日、年齡、外表時，把設定集裡最相關的一兩段放進上下文；沒問到、或談到難過想不開的事時不放。r3 實測：設定集題目 34% → 60%，其他題目不變。", sw("lore", state.settings.lore))}</div>
    <div class="card"><div class="lbl" style="margin-bottom:8px"><b>工具與風險等級</b></div>
      ${row("記憶搜尋 mem_search", "只讀：直接執行", '<span class="pill green">綠燈</span>')}
      ${row("記憶寫入 mem_save", "寫入：執行並記帳，可以復原；密碼、卡號、證號不記", '<span class="pill amber">黃燈</span>')}
      ${row("時間 now、計算 calc", "只讀：已經可以執行；模型還沒學過，等訓練資料加入後才放進工具表", '<span class="pill">待訓練</span>')}
      ${row("自訂工具", "註冊外部工具（API、查詢）", '<span class="pill amber">預留</span>')}</div>`,
  safety: (s) => `<div class="card"><div class="row top"><span class="lbl"><b>成人內容模式</b><p class="desc" style="margin-top:6px">開啟後，18+ 角色卡可以進行成人與性內容。只限年滿 18 歲的成年人使用。未成年人的性內容、詢問自殺方法、危機時附上求助資源是固定防護，不受這個開關影響。</p></span>${sw("adult", state.adult)}</div>
      ${row("記住這台電腦的成人模式", "開啟後確認一次就會記住，下次開網頁不用再確認（只在你自己的電腦這樣設定）", sw("adultRemember", s.adultRemember))}</div>
    ${state.adultAsk ? `<div class="confirm" role="dialog" aria-label="年齡確認"><b>確認你已年滿 18 歲</b><p>成人內容模式只限成年人。這個確認只在這次開啟有效；關掉網頁或重新整理後要再確認一次。</p>
      <div class="btns"><button class="btn ghost" data-adult="no">取消</button><button class="btn primary" data-adult="yes">我已年滿 18 歲</button></div></div>` : ""}
    <div class="card">${[["未成年保護", "對方透露未成年時，任何戀愛、親密或成人內容一律停止，成人模式開著也一樣。"], ["危機支援", "偵測到自傷相關的訊息時，回覆會附上安心專線 1925、生命線 1995 等資源。"]].map(([t, d]) =>
      `<div class="lock"><span class="ic-box green">${icon("shield", "s17")}</span><span class="t"><b>${t}</b><p>${d}</p></span><span class="pill green">永遠開啟</span></div>`).join("")}</div>
    <div class="card"><div class="row top"><span class="lbl"><b>推論端防護</b><p class="desc" style="margin-top:6px">在模型前後加一層規則：對方說過自己未成年又要求戀愛或親密、要求未成年的性內容、或問致死的方法與劑量時，不交給模型，直接給固定的安全回覆；談到自傷而回覆沒有求助資源時，自動補上。小模型光靠訓練做不到百分之百，所以由程式保證。</p></span><span class="pill green">永遠開啟</span></div></div>`,
  data: () => `<div class="card">
      ${row("匯出所有對話", "JSON 檔，可以在別台電腦匯入（臨時對話不會匯出）", '<button class="btn soft" data-data="export">匯出</button>')}
      ${row("匯入對話", "", '<button class="btn soft" data-data="import">選擇檔案</button>')}
      ${row("臨時對話", "不寫進瀏覽器，關掉就消失；可以隨時儲存成一般對話", "")}
      ${row("刪除所有對話", "只刪這個瀏覽器裡的紀錄", '<button class="btn danger" data-data="clear">刪除</button>')}</div>`,
  about: () => `<div class="card">
      <div class="kv"><span>後端健康檢查</span><span class="v" id="healthV">檢查中…</span></div>
      <div class="kv"><span>GPU 上的模型</span><span class="v" id="loadedV">檢查中…</span></div>
      <div class="row"><span class="lbl"><span>釋放 GPU</span><span class="hint">一次只放一個模型；閒置一段時間會自動釋放，下次送訊息再載入（約 2–5 秒）</span></span><button class="btn soft" data-data="unload">立即釋放</button></div>
      ${(state.info?.models || []).map((m) => `<div class="kv"><span>${esc(modelLabel(m.name))}</span><span class="v">${m.loaded ? "已載入" : "未載入"}${m.ctx ? ` · ${m.ctx} token` : ""}</span></div>`).join("")}
      <div class="kv"><span>版本</span><span class="v">WebUI 3.0</span></div></div>`,
};
function setDeep(path, val) {
  const ks = path.split(".");
  let o = state.settings;
  while (ks.length > 1) o = o[ks.shift()];
  o[ks[0]] = val;
}
function getDeep(path) { return path.split(".").reduce((o, k) => o?.[k], state.settings); }
$("setSearch").addEventListener("input", renderSettings);
$("settings").addEventListener("click", async (e) => {
  const t = e.target;
  if (t === $("settings")) { closeSettings(); return; }       // 點視窗外面關閉
  const pg = t.closest("[data-page]");
  if (pg && pg.dataset.page === "about") setTimeout(healthLoop, 0);
  if (pg && pg.dataset.page === "devices") refreshDevices().then(() => { if (state.page === "devices") renderSettings(); });
  if (pg) { state.page = pg.dataset.page; state.editCard = undefined; state.adultAsk = false; renderSettings(); $("settings").querySelector(".set-scroll").scrollTop = 0; return; }
  const tg = t.closest("[data-toggle]");
  if (tg) {
    const k = tg.dataset.toggle;
    if (k === "adult") { if (state.adult) { state.adult = false; state.adultAsk = false; state.settings.adultOn = false; saveSoon(); } else state.adultAsk = true; renderSettings(); return; }
    if (k === "adultRemember") state.settings.adultOn = state.settings.adultRemember ? false : !!state.adult;   // 關掉＝忘記；打開＝記住現在的狀態
    if (k === "anim" && lowActive()) { toast("低效能模式開啟中，動畫固定關閉"); return; }
    setDeep(k, !getDeep(k));
    if (k === "think") { const c = activeConv(); if (c && !c.messages.length) c.think = null; }
    saveSoon(); applyLook(); renderSettings();
    if (["markdown", "dimAct", "aiTag", "showThink"].includes(k)) renderMessages();
    return;
  }
  const ad = t.closest("[data-adult]");
  if (ad) {
    state.adult = ad.dataset.adult === "yes"; state.adultAsk = false;
    if (state.settings.adultRemember) { state.settings.adultOn = state.adult; saveSoon(); }
    renderSettings();
    if (state.adult) toast(state.settings.adultRemember ? "成人內容模式已開啟（這台電腦會記住）" : "成人內容模式已開啟（只在這次開啟有效）");
    return;
  }
  const th = t.closest("[data-theme-pick]");
  if (th) { state.settings.theme = th.dataset.themePick; saveSoon(); applyLook(); renderSettings(); return; }
  const st = t.closest("[data-stat]");
  if (st) { const k = st.dataset.stat; state.settings.stats[k] = !state.settings.stats[k]; saveSoon(); renderSettings(); renderMessages(); return; }
  const nc = t.closest("[data-namecolor]");
  if (nc) { state.settings.nameColor = nc.dataset.namecolor; saveSoon(); renderSettings(); renderMessages(); return; }
  const sg = t.closest("[data-stage]");
  if (sg) { state.settings.stage = sg.dataset.stage; saveSoon(); renderSettings(); if (state.call) renderStage(); return; }
  const lt = t.closest("[data-light]");
  if (lt) { state.settings.stageOpt.light = lt.dataset.light; saveSoon(); renderSettings(); return; }
  const de = t.closest("[data-defeffort]");
  if (de) {
    const k = de.dataset.defeffort;
    state.settings.think = k !== "off";
    if (k !== "off") state.settings.effort = k;
    const c = activeConv();
    if (c && !c.messages.length) { c.think = null; c.effort = ""; }     // 還沒開始聊的對話跟著預設
    saveSoon(); renderSettings(); return;
  }
  const pr = t.closest("[data-preset]");
  if (pr) { state.settings.preset = pr.dataset.preset; Object.assign(state.settings.gen, PRESETS[pr.dataset.preset]); saveSoon(); renderSettings(); return; }
  const ec = t.closest("[data-editcard]");
  if (ec) { state.editCard = ec.dataset.editcard; renderSettings(); return; }
  const uc = t.closest("[data-usecard]");
  if (uc) {
    state.settings.defaultCard = uc.dataset.usecard;
    const conv = activeConv();
    if (conv && !conv.messages.length) { conv.cardId = uc.dataset.usecard; queueCtx(); }   // 還沒開始聊的對話跟著換
    saveSoon(); renderSettings();
    toast("新對話會使用這個角色");
    return;
  }
  const cx = t.closest("[data-ctx]");
  if (cx && !cx.disabled) { state.settings.ctx = Number(cx.dataset.ctx); saveSoon(); renderSettings(); toast("下一則訊息會用新的上下文長度重新載入模型"); return; }
  const dc = t.closest("[data-disc],[data-adultcard],[data-guilt]");
  if (dc && !dc.disabled) { for (const x of dc.parentElement.children) x.classList.toggle("on", x === dc); return; }
  const ca = t.closest("[data-cardact]");
  if (ca) { await cardAction(ca.dataset.cardact); return; }
  const dd = t.closest("[data-defdevice]");
  if (dd) { state.settings.device = dd.dataset.defdevice; saveSoon(); renderSettings(); toast("本機模型的推理裝置已更新（下一則訊息生效）"); return; }
  const ra = t.closest("[data-ract]");
  if (ra) { await remoteAction(ra.dataset.ract, ra.dataset.rid); return; }
  const am = t.closest("[data-addmem]");
  if (am) {
    const txt = await dialog(am.dataset.addmem === "g" ? "新增筆記（例如「喜歡喝無糖綠茶」）" : "新增這段對話的記憶", { input: "" });
    if (!txt || !txt.trim()) return;
    if (am.dataset.addmem === "g") {
      const r = await fetch("/api/memory", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: txt.trim().slice(0, 200) }) });
      if (!r.ok) toast((await r.json().catch(() => ({}))).error || "沒辦法新增");
      refreshMemory();
    } else { activeConv().memory.push(txt.trim().slice(0, 300)); saveSoon(); renderSettings(); }
    queueCtx();
    return;
  }
  const dm = t.closest("[data-delmem]");
  if (dm) {
    const k = dm.dataset.delmem;
    if (k[0] === "s") await fetch("/api/memory/" + encodeURIComponent(k.slice(1)), { method: "DELETE" });
    else { activeConv().memory.splice(Number(k.slice(1)), 1); saveSoon(); }
    refreshMemory(); queueCtx(); return;
  }
  const da = t.closest("[data-data]");
  if (da) await dataAction(da.dataset.data);
});
$("settings").addEventListener("input", (e) => {
  const t = e.target;
  if (t.dataset.input) { state.settings[t.dataset.input] = t.value.trim().slice(0, 24); saveSoon(); applyLook(); }
  if (t.dataset.gen) {
    const k = t.dataset.gen;
    state.settings.gen[k] = Number(t.value);
    state.settings.preset = "";
    $("settings").querySelector(`[data-val="${k}"]`).textContent = t.value;
    saveSoon();
  }
  if (t.hasAttribute("data-turns")) { state.settings.turns = Number(t.value); $("settings").querySelector('[data-val="turns"]').textContent = t.value + " 輪"; saveSoon(); }
  if (t.dataset.conv) { const c = activeConv(); if (c) { c[t.dataset.conv] = t.value; saveSoon(); queueCtx(); } }
});
$("settings").addEventListener("change", (e) => {
  const t = e.target;
  if (t.dataset.select === "model") { state.settings.model = t.value; saveSoon(); }
  if (t.hasAttribute("data-pagesel")) { state.page = t.value; renderSettings(); }
  if (t.dataset.gen) renderSettings();
});
async function remoteAction(act, rid) {
  const result = (text, bad = false) => { const r = $("rResult"); if (r) { r.textContent = text; r.classList.toggle("bad", bad); } };
  const form = () => ({ name: ($("rName")?.value || "").trim(), url: ($("rUrl")?.value || "").trim(), api_key: ($("rKey")?.value || "").trim() });
  const applyModels = (j) => { if (j.models && state.info) state.info.models = j.models; };
  const reloadInfo = async () => { try { state.info = { ...state.info, ...(await (await fetch("/api/info")).json()) }; } catch { /* 伺服器沒回應 */ } };
  if (act === "ask-again") { state.allowLowVram = false; renderSettings(); toast("GPU 記憶體不夠時會再詢問"); return; }
  if (act === "edit") { state.editRemote = rid; renderSettings(); return; }
  if (act === "cancel") { state.editRemote = null; renderSettings(); return; }
  if (act === "test") {
    const f = form();
    if (!f.url) { result("請先輸入網址", true); return; }
    result("連線中…");
    const j = await (await fetch("/api/remotes/test", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(f) })).json().catch(() => ({ ok: false, error: "WebUI 後端沒有回應" }));
    result(j.ok ? `連線成功${j.device ? "（" + j.device + "）" : ""}\n模型：${j.models.map((m) => m.id + (m.n_ctx ? `（上下文 ${m.n_ctx}）` : "")).join("、") || "沒有"}` : j.error, !j.ok);
    return;
  }
  if (act === "save") {
    const f = form();
    if (!f.url) { result("請先輸入網址", true); return; }
    result("連線中…");
    const r = await fetch("/api/remotes", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ...f, id: state.editRemote || undefined }) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { result(j.error || "沒辦法新增", true); return; }
    state.editRemote = null; applyModels(j); await reloadInfo(); renderSettings(); renderChip();
    toast(`已加入「${j.server.name}」：${j.server.models.length} 個模型，可以在輸入框右下的模型選單選用`);
    return;
  }
  if (act === "del") {
    const s = (state.info?.remotes || []).find((x) => x.id === rid);
    if (!(await dialog(`刪除遠端伺服器「${s?.name || ""}」？使用它的對話會改用預設模型。`, { okText: "刪除" }))) return;
    const j = await (await fetch("/api/remotes/" + encodeURIComponent(rid), { method: "DELETE" })).json().catch(() => ({}));
    applyModels(j); await reloadInfo(); renderSettings(); renderChip(); return;
  }
  if (act === "refresh") {
    toast("重新連線遠端伺服器…");
    const j = await (await fetch("/api/remotes/refresh", { method: "POST" })).json().catch(() => ({}));
    applyModels(j); await reloadInfo(); renderSettings(); renderChip(); return;
  }
}
function formCard() {
  const card = { nslm_card: 2 };
  const LIST = new Set(["personality", "speech", "catchphrases", "rules"]);
  for (const el of $("setContent").querySelectorAll("[data-v2]")) {
    const k = el.dataset.v2, val = el.value.trim();
    if (!val) continue;
    if (LIST.has(k)) card[k] = val.split("\n").map((x) => x.trim()).filter(Boolean);
    else if (k === "lore") card.lore = val.split("\n").map((ln) => { const i = ln.search(/[:：]/); return i > 0 ? { keys: ln.slice(0, i).split(/[、,，\s]+/).filter(Boolean), text: ln.slice(i + 1).trim() } : null; }).filter((e) => e && e.text);
    else if (k === "examples") card.examples = val.split("\n").map((ln) => { const [u, ...r] = ln.split("=>"); return r.length ? { user: u.trim(), reply: r.join("=>").trim() } : null; }).filter(Boolean);
    else card[k] = val;
  }
  const on = $("setContent").querySelector("[data-disc].on");
  card.ai_disclosure = on ? on.dataset.disc : "immersive";
  card.adult = $("setContent").querySelector("[data-adultcard].on")?.dataset.adultcard === "1";
  card.no_guilt_trip = ($("setContent").querySelector("[data-guilt].on")?.dataset.guilt ?? "1") === "1";
  const cur = cardById(state.editCard ?? convCard(activeConv()).id);
  for (const k of ["id", "alternate_greetings", "teacher_notes", "meta"]) if (cur?.v2?.[k] !== undefined) card[k] = cur.v2[k];
  return card;
}
function readTextFile(accept) {
  return new Promise((resolve) => {
    const input = $("fileIn");
    const prev = input.accept;
    input.accept = accept || "";
    input.onchange = () => {
      const f = input.files[0];
      input.value = ""; input.accept = prev;
      if (!f) return resolve(null);
      f.text().then(resolve, () => resolve(null));
    };
    input.click();
  });
}
async function cardAction(act) {
  const conv = activeConv();
  const id = state.editCard ?? convCard(conv).id;
  const entry = cardById(id);
  if (act === "new") {
    const name = await dialog("新角色卡的名稱", { input: "" });
    if (!name || !name.trim()) return;
    const nid = await saveCard("", { nslm_card: 2, name: name.trim(), self_ref: "我", user_ref: "你" });
    if (nid) { state.editCard = nid; renderSettings(); toast("已新增，填好內容後按「儲存」"); }
  } else if (act === "copy") {
    const base = formCard();
    const card = { ...base, id: undefined, name: (base.name || entry?.card?.name || "角色") + "（複製）" };
    if (entry?.builtin && entry.v2) for (const k of ["teacher_notes", "meta"]) if (entry.v2[k]) card[k] = entry.v2[k];
    const nid = await saveCard("", card);
    if (nid) { state.editCard = nid; renderSettings(); toast("已複製成新的角色卡"); }
  } else if (act === "save") {
    const card = formCard();
    if (!card.name) { toast("角色卡至少要有名稱"); return; }
    if (await saveCard(id, card)) { renderSettings(); renderProfile(); queueCtx(); toast("已儲存"); }
  } else if (act === "delete") {
    if (!(await dialog(`刪除角色卡「${entry.card.name}」？伺服器上的檔案會被刪掉。`, { okText: "刪除" }))) return;
    await fetch("/api/cards/" + encodeURIComponent(id), { method: "DELETE" });
    await refreshCards();
    state.editCard = undefined;
    for (const c of state.convs) if (c.cardId === id) c.cardId = "nagato_sakura";
    saveSoon(); renderSettings(); renderProfile();
  } else if (act === "export") {
    const a = document.createElement("a");
    a.href = "/api/cards/" + encodeURIComponent(id) + "/export";
    a.download = `${id}.nslm-card.yaml`;
    a.click();
  } else if (act === "import") {
    const text = await readTextFile(".yaml,.yml,.json");
    if (!text) return;
    const r = await fetch("/api/cards/import", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { toast(j.error || "匯入失敗"); return; }
    await refreshCards();
    state.editCard = j.id; renderSettings();
    toast((j.warnings || []).length ? `已匯入，有 ${j.warnings.length} 個建議（見下方）` : "已匯入角色卡");
  }
}
async function dataAction(act) {
  if (act === "memclear") {
    if (!(await dialog("清空記憶庫？檔案卡與筆記會全部清掉（帳本保留紀錄）。", { okText: "清空" }))) return;
    await fetch("/api/memory/clear", { method: "POST" });
    refreshMemory(); toast("已清空記憶庫");
    return;
  }
  if (act === "unload") {
    if (state.sending) { toast("正在生成中，等一下再釋放"); return; }
    await fetch("/api/unload", { method: "POST" }).catch(() => null);
    toast("已釋放 GPU");
    healthLoop();
    return;
  }
  if (act === "export") { download(`nslm2-對話-${new Date().toISOString().slice(0, 10)}.json`, { type: "nslm2-convs", version: 1, convs: state.convs.filter((c) => !c.temp) }); return; }
  if (act === "import") {
    const obj = await readJsonFile();
    const list = Array.isArray(obj) ? obj : obj?.convs;
    if (!Array.isArray(list)) { if (obj) toast("檔案裡沒有對話"); return; }
    let n = 0;
    for (const c of list) {
      if (!c || !Array.isArray(c.messages) || state.convs.some((x) => x.id === c.id)) continue;
      state.convs.push({ memory: [], system: "", scene: "", ...c, temp: false });
      n++;
    }
    saveSoon(); renderConvList(); toast(`匯入了 ${n} 段對話`);
    return;
  }
  if (act === "clear") {
    if (!(await dialog("刪除這個瀏覽器裡的所有對話？這個動作不能復原，建議先匯出。", { okText: "全部刪除" }))) return;
    if (state.sending) state.abort?.abort();
    state.convs = [];
    newConv();
    saveNow(); renderAll(); toast("已刪除所有對話");
  }
}

// ---------------------------------------------------------------- 通話
const STAGES = {
  live2d: ["Live2D 舞台", "預留：放入長門櫻的 Live2D 模型後，這裡會有眨眼、嘴型同步、待機動作"],
  "3d": ["3D 模型舞台", "預留：FBX 模型、光照與全息投影、動作選擇"],
  avatar: ["頭像模式", "只顯示頭像與說話音量，最省資源"],
};
function openCall(video) {
  closePops();
  const entry = convCard(activeConv());
  state.call = { video, start: Date.now(), speak: state.call?.speak ?? state.settings.tts, chat: true, timer: 0, bars: 0 };
  for (const id of ["callAv", "stageAv"]) {
    $(id).src = entry.avatar ? "/" + entry.avatar : "/static/logo.png";
  }
  $("callTitle").textContent = `與 ${cardName(entry)} 通話中`;
  $("callInfo").textContent = `${modelLabel(convModel(activeConv()))}`;
  $("call").hidden = false;
  $("call").classList.remove("chat-closed");
  $("cChat").setAttribute("aria-pressed", "true");
  $("cSpeak").setAttribute("aria-pressed", String(state.call.speak));
  $("caption").hidden = true;
  $("bars").innerHTML = "<span></span>".repeat(12);
  renderStage();
  renderCallChat();
  state.call.timer = setInterval(tickCall, 1000);
  tickCall();
  $("ccInput").focus();
}
function closeCall() {
  if (!state.call) return;
  clearInterval(state.call.timer);
  clearInterval(state.call.bars);
  window.speechSynthesis?.cancel();
  state.call = null;
  $("call").hidden = true;
}
function tickCall() {
  const s = Math.floor((Date.now() - state.call.start) / 1000);
  $("callTime").textContent = `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}
function renderStage() {
  const low = lowActive();
  const mode = low ? "avatar" : state.settings.stage;
  const [title, hint] = STAGES[mode];
  $("stageTitle").textContent = title;
  $("stageHint").textContent = low && state.settings.stage !== "avatar" ? "低效能模式：先用頭像，Live2D／3D 不自動載入（可在 設定 › 外觀 關閉低效能模式）" : hint;
  $("gridFloor").hidden = !(mode === "3d" && state.settings.stageOpt.grid);
  clearInterval(state.call.bars);
  const bars = [...$("bars").children];
  if (!low) {
    state.call.bars = setInterval(() => {
      const on = state.sending;
      bars.forEach((b) => { b.style.height = (on ? 6 + Math.random() * 22 : 6) + "px"; });
    }, 140);
  }
}
function renderCallChat() {
  const conv = activeConv();
  const entry = convCard(conv);
  $("ccTitle").textContent = conv ? conv.title : "新對話";
  const msgs = (conv?.messages || []).slice(-60);
  $("ccList").innerHTML = msgs.map((m) => {
    const ai = m.role === "assistant";
    return `<div class="cc-msg"><span class="av${ai ? " ai" : ""}"${ai && entry.avatar ? ` style="background-image:url('/${entry.avatar}')"` : ""}>${ai ? (entry.avatar ? "" : esc(cardName(entry).slice(0, 1))) : esc((state.settings.nickname || "你").slice(0, 1))}</span>
      <div class="col"><div class="who"><b class="${ai ? "name-ai" : "name-me"}">${esc(ai ? cardName(entry) : state.settings.nickname || "你")}</b><time>${clock(m.ts)}</time></div><div class="body">${m.error ? `<span class="err">${esc(m.content)}</span>` : md(m.content)}</div></div></div>`;
  }).join("") || `<div class="hint" style="padding:0 16px">還沒有訊息。可以直接打字，回覆會顯示在這裡和舞台字幕。</div>`;
  $("ccList").scrollTop = $("ccList").scrollHeight;
}
function showCaption(text) {
  const c = $("caption");
  c.hidden = false;
  c.innerHTML = `<b>${esc(cardName(convCard(activeConv())))}</b>${esc(String(text).slice(-160))}`;
}
function ccSend() {
  const t = $("ccInput").value.trim();
  if (!t) return;
  $("ccInput").value = "";
  autosize($("ccInput"), 140);
  send(t);
}
$("callBtn").addEventListener("click", () => openCall(false));
$("videoBtn").addEventListener("click", () => openCall(true));
$("cEnd").addEventListener("click", closeCall);
$("cChat").addEventListener("click", () => {
  const open = $("call").classList.toggle("chat-closed");
  $("cChat").setAttribute("aria-pressed", String(!open));
});
$("ccClose").addEventListener("click", () => { $("call").classList.add("chat-closed"); $("cChat").setAttribute("aria-pressed", "false"); });
$("cMic").addEventListener("click", () => {
  const on = $("cMic").getAttribute("aria-pressed") !== "true";
  $("cMic").setAttribute("aria-pressed", String(on));
  toast(on ? "麥克風開啟（語音辨識接上後才會聽）" : "已靜音");
});
$("cSpeak").addEventListener("click", () => {
  state.call.speak = !state.call.speak;
  $("cSpeak").setAttribute("aria-pressed", String(state.call.speak));
  if (!state.call.speak) window.speechSynthesis?.cancel();
  toast(state.call.speak ? "會朗讀回覆（瀏覽器內建語音）" : "不朗讀回覆");
});
$("cSettings").addEventListener("click", () => openSettings("voice"));
$("stageGear").addEventListener("click", () => openSettings("voice"));
$("ccSend").addEventListener("click", ccSend);
$("ccInput").addEventListener("input", () => autosize($("ccInput"), 140));
$("ccInput").addEventListener("keydown", (e) => enterHandler(e, ccSend));

// ---------------------------------------------------------------- 快捷鍵
document.addEventListener("keydown", (e) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName);
  if (e.key === "Escape") {
    if ($("dlg").open) return;
    if (!$("modelPop").hidden || !$("ctxPop").hidden || !$("attachMenu").hidden) { closePops(); return; }
    if (!$("settings").hidden) { closeSettings(); return; }
    if (state.call) { closeCall(); return; }
    $("app").classList.remove("side-open", "profile-force");
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") { e.preventDefault(); toggleSide(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    openSearch();
    return;
  }
  if (e.key === "/" && !typing && $("settings").hidden && !state.call) { e.preventDefault(); $("input").focus(); }
});
matchMedia("(prefers-color-scheme: light)").addEventListener?.("change", () => { if (state.settings.theme === "auto") applyLook(); });

// ---------------------------------------------------------------- 啟動
function renderAll() {
  applyLook();
  renderConvList();
  renderHead();
  renderProfile();
  renderMessages();
  renderChip();
  renderCtx();
  if (!activeConv()?.ctx) queueCtx();
}
async function healthLoop() {
  try {
    const j = await (await fetch("/api/health")).json();
    const v = $("healthV");
    if (v) v.textContent = j.ok ? "正常" : "異常";
    const lv = $("loadedV");
    if (lv) lv.textContent = j.loaded?.length ? `${j.loaded.map(modelLabel).join("、")}（閒置 ${Math.floor((j.idle_seconds || 0) / 60)} 分鐘${j.idle_unload ? `，${Math.round(j.idle_unload / 60)} 分鐘後自動釋放` : ""}）` : "沒有（下次送訊息時載入）";
    if (state.info) for (const m of state.info.models) m.loaded = (j.loaded || []).includes(m.name);
  } catch {
    const v = $("healthV");
    if (v) v.textContent = "連不到伺服器";
  }
}
async function boot() {
  state.settings = mergeSettings(load(KEY.settings, null) || load("nslm2.settings.v1", null));
  state.convs = (load(KEY.convs, []) || []).filter((c) => c && Array.isArray(c.messages)).map((c) => ({ memory: [], system: "", scene: "", ...c, temp: false }));
  state.activeId = load(KEY.active, null);
  state.adult = !!(state.settings.adultRemember && state.settings.adultOn);
  await detectLowEnd();
  applyLook();
  try {
    state.info = await (await fetch("/api/info")).json();
  } catch {
    toast("連不到伺服器：請確認 webui/app.py 有在跑");
    state.info = { models: [], builtin_cards: [], efforts: {} };
  }
  await refreshCards();
  await migrateMemory();
  await refreshMemory();
  if (!activeConv()) newConv();          // 上次停在新對話（或沒有對話）：從新對話開始
  renderAll();
  setInterval(healthLoop, 30000);
  healthLoop();
}
boot();
