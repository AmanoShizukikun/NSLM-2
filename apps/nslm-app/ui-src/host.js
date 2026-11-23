/* NS-LM 應用程式（Tauri）的外殼：把網頁介面（scripts/deploy/nslm_server_ui.html）的連線與儲存換成 Rust 核心。
   這個檔在主程式之前載入，放一個 window.NSLM_HOST；主程式看到它，就不直接 fetch 同源的伺服器、不用 localStorage。

   NSLM_HOST 的介面（網頁版的預設實作在 nslm_server_ui.html 開頭）：
     app            true＝在應用程式裡
     ready          Promise：本機儲存讀完才開始畫面
     storage        getItem／setItem／removeItem（同步；背後寫到 Rust 的 Store，一個鍵一個檔）
     origin()       伺服器網址（顯示用）
     get(path, key) → { ok, status, json }
     chat(body, key, signal) → async generator，一個一個吐伺服器的串流事件（JSON）；錯誤用 throw，停止是 AbortError
   應用程式才有的：
     server()／setServer(text)   伺服器網址（setServer 會正規化；不能用就 throw，訊息給使用者看）
     saveFile(name, text)        匯出檔寫到下載資料夾，回傳路徑
     info                        { version, platform, mobile, data_dir } */
(() => {
  "use strict";
  const T = window.__TAURI__;
  if (!T) return;            // 不在應用程式裡（直接用瀏覽器開 ui/）：照網頁版的方式跑
  const { invoke, Channel } = T.core;
  const SERVER_KEY = "nslmapp.server.v1";
  const ABORTED = "__aborted__";

  // ---------------------------------------------------------------- 儲存：記憶體裡一份，寫入照順序送給 Rust
  const mem = new Map();
  const chains = new Map();
  let storeError = "";
  function persist(key, value) {
    const prev = chains.get(key) || Promise.resolve();
    const next = prev.then(() => (value === null ? invoke("store_remove", { key }) : invoke("store_set", { key, value })))
      .then(() => { storeError = ""; }, (e) => { storeError = String(e); console.error("store", key, e); });
    chains.set(key, next);
  }
  const storage = {
    getItem: (k) => (mem.has(k) ? mem.get(k) : null),
    setItem(k, v) {
      v = String(v);
      if (mem.get(k) === v) return;      // 沒變就不寫（介面每次存檔會把所有鍵都寫一遍）
      mem.set(k, v);
      persist(k, v);
    },
    removeItem(k) { if (mem.delete(k)) persist(k, null); },
  };

  // ---------------------------------------------------------------- 連線
  let server = "";
  let engine = "server";     // 推理放哪裡："server"＝連 NSLM 伺服器；"local"＝在這台裝置上（Rust 的 LocalChat＋ONNX Runtime）
  const ENGINE_KEY = "nslmapp.engine.v1";
  const abortError = () => new DOMException("已停止", "AbortError");
  const needServer = () => { if (!server) throw new Error("還沒有設定伺服器（設定 › 連線與 API）"); };

  const host = {
    app: true,
    info: { version: "", platform: "", mobile: false, data_dir: "" },
    recovered: [],
    storage,
    storeError: () => storeError,
    origin: () => server,
    server: () => server,
    async setServer(text) {
      const url = String(text || "").trim() ? await invoke("normalize_server", { url: String(text) }) : "";
      server = url;
      storage.setItem(SERVER_KEY, JSON.stringify(url));
      return url;
    },
    // 推理放哪裡。兩邊回的資料形狀相同，介面其餘部分不用知道是哪一邊。
    local: () => engine === "local",
    setEngine(mode) {
      engine = mode === "local" ? "local" : "server";
      storage.setItem(ENGINE_KEY, JSON.stringify(engine));
    },
    async get(path, key) {
      const local = engine === "local";
      if (!local) needServer();
      const r = local ? await invoke("local_get", { path }) : await invoke("api_get", { server, key: key || null, path });
      return { ok: r.status >= 200 && r.status < 300, status: r.status, json: r.body };
    },
    async *chat(body, key, signal) {
      const local = engine === "local";
      if (!local) needServer();
      if (signal?.aborted) throw abortError();
      const id = crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
      const queue = [];
      let wake = null, ended = false, settled = false, failure = null;
      const poke = () => { if (wake) { wake(); wake = null; } };
      const ch = new Channel();
      ch.onmessage = (ev) => { if (ev && ev.__end) ended = true; else queue.push(ev); poke(); };
      const cancel = () => { invoke("chat_cancel", { id }).catch(() => {}); };
      signal?.addEventListener("abort", cancel, { once: true });
      (local ? invoke("local_chat_start", { id, body, onEvent: ch }) : invoke("chat_start", { id, server, key: key || null, body, onEvent: ch }))
        .catch((e) => { failure = String(e); })
        .then(() => {
          settled = true; poke();
          setTimeout(() => { ended = true; poke(); }, 1500);   // 保險：結尾的 __end 沒到也不要卡住
        });
      try {
        for (;;) {
          while (queue.length) yield queue.shift();
          if (ended && settled) break;
          await new Promise((r) => { wake = r; });
        }
        if (failure !== null) throw (failure === ABORTED || signal?.aborted ? abortError() : new Error(failure));
      } finally {
        signal?.removeEventListener("abort", cancel);
        if (!settled) cancel();          // 介面提早離開（例外、切換對話）：把連線關掉
      }
    },
    saveFile: (name, text) => invoke("save_export", { name, content: text }),
    exit: () => invoke("app_exit"),
  };

  host.ready = (async () => {
    const dump = await invoke("store_load");
    for (const [k, v] of Object.entries(dump.values)) mem.set(k, v);
    host.recovered = dump.recovered || [];
    try { server = JSON.parse(mem.get(SERVER_KEY) || '""') || ""; } catch { server = ""; }
    try { engine = JSON.parse(mem.get(ENGINE_KEY) || '"server"') === "local" ? "local" : "server"; } catch { engine = "server"; }
    host.info = await invoke("app_info");
    document.documentElement.dataset.platform = host.info.platform;
    document.documentElement.classList.toggle("mobile-app", !!host.info.mobile);
  })();

  // Android 的返回鍵：有開著的東西（設定、選單、側欄抽屜）就關掉它，沒有就結束應用程式
  T.app?.onBackButtonPress?.(() => {
    const open = !document.getElementById("settings").hidden || document.getElementById("dlg").open
      || !document.getElementById("modelPop").hidden || !document.getElementById("ctxPop").hidden
      || document.getElementById("app").matches(".side-open, .profile-force");
    if (document.getElementById("dlg").open) document.getElementById("dlg").close("cancel");
    else if (open) document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    else host.exit();
  })?.catch?.(() => {});

  window.NSLM_HOST = host;
})();
