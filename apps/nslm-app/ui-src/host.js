(() => {
  "use strict";
  const T = window.__TAURI__;
  if (!T) return;
  const { invoke, Channel } = T.core;
  const SERVER_KEY = "nslmapp.server.v1";
  const ABORTED = "__aborted__";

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
      if (mem.get(k) === v) return;
      mem.set(k, v);
      persist(k, v);
    },
    removeItem(k) { if (mem.delete(k)) persist(k, null); },
  };

  let server = "";
  let engine = "server";
  const ENGINE_KEY = "nslmapp.engine.v1";
  const abortError = () => new DOMException("已停止", "AbortError");
  const needServer = () => { if (!server) throw new Error("還沒有設定伺服器（設定 › 連線與 API）"); };
  const TOOL_PATHS = new Set(["/tools", "/v1/tools"]);
  const MODEL_PATHS = new Set(["/models", "/v1/models"]);
  const engineServers = new Map();
  const succeeded = (r) => r.status >= 200 && r.status < 300;
  const asReply = (r) => ({ ok: succeeded(r), status: r.status, json: r.body });
  const noteEngine = (at, props) => { engineServers.set(at, !!props?.nslm_engine); };
  const harnessRemote = () => engine !== "local" && !!server && engineServers.get(server) === true;
  async function engineServer(key) {
    const at = server;
    if (!engineServers.has(at)) {
      const r = await invoke("api_get", { server: at, key: key || null, path: "/props" });
      if (succeeded(r)) noteEngine(at, r.body);
    }
    return engineServers.get(at) === true;
  }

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
    local: () => engine === "local",
    harness: () => engine === "local" || harnessRemote(),
    setEngine(mode) {
      engine = mode === "local" ? "local" : "server";
      storage.setItem(ENGINE_KEY, JSON.stringify(engine));
    },
    async get(path, key) {
      if (engine === "local") return asReply(await invoke("local_get", { path }));
      needServer();
      if (TOOL_PATHS.has(path) && harnessRemote()) return asReply(await invoke("local_get", { path }));
      const at = server;
      if (MODEL_PATHS.has(path)) return asReply(await invoke("remote_models", { server: at, key: key || null }));
      const r = await invoke("api_get", { server: at, key: key || null, path });
      if (path === "/props" && succeeded(r)) noteEngine(at, r.body);
      return asReply(r);
    },
    async *chat(body, key, signal) {
      const local = engine === "local";
      if (!local) needServer();
      const remote = !local && await engineServer(key) ? { url: server, key: key || null, model: body.model || null } : null;
      if (signal?.aborted) throw abortError();
      const id = crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`;
      const queue = [];
      let wake = null, ended = false, settled = false, failure = null;
      const poke = () => { if (wake) { wake(); wake = null; } };
      const ch = new Channel();
      ch.onmessage = (ev) => { if (ev && ev.__end) ended = true; else queue.push(ev); poke(); };
      const cancel = () => { invoke("chat_cancel", { id }).catch(() => {}); };
      signal?.addEventListener("abort", cancel, { once: true });
      (local || remote ? invoke("local_chat_start", { id, body, remote, onEvent: ch }) : invoke("chat_start", { id, server, key: key || null, body, onEvent: ch }))
        .catch((e) => { failure = String(e); })
        .then(() => {
          settled = true; poke();
          setTimeout(() => { ended = true; poke(); }, 1500);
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
        if (!settled) cancel();
      }
    },
    saveFile: (name, text) => invoke("save_export", { name, content: text }),
    perf: (set) => invoke("local_perf", set ? { set } : {}),
    device: (set) => invoke("local_device", { set: set || null }),
    precision: (set) => invoke("local_precision", { set: set || null }),
    preload: (model, nCtx) => invoke("local_preload", { model, nCtx: nCtx || 0 }),
    models: {
      manifest: (url) => invoke("models_manifest", { url }),
      installed: () => invoke("models_installed"),
      download(id, opts, onProgress) {
        const ch = new Channel();
        ch.onmessage = (p) => { if (p) onProgress(p); };
        return invoke("models_download", { id, source: opts.source, sources: opts.sources || {}, optional: !!opts.optional, onProgress: ch });
      },
      cancel: (id) => invoke("models_cancel", { id }),
      remove: (id) => invoke("models_delete", { id }),
      verify: (id) => invoke("models_verify", { id }),
      importFolder: (path) => invoke("models_import", { path }),
    },
    reminders: (op, store, args, now) => invoke("reminders", { op, store, args: args || {}, now }),
    toolDecide: (id, allow, always) => invoke("local_tool_decide", { id, allow, always: !!always }),
    session: {
      get: (id) => invoke("session_get", { id }),
      op: (id, op, to) => invoke("session_op", { id, op, to: to || null }),
      remove: (id) => invoke("session_delete", { id }),
    },
    attention: () => invoke("app_attention").catch(() => {}),
    exit: () => invoke("app_exit"),
  };

  const alarms = window.NSLMReminders;
  if (alarms) {
    host.remindersNative = {
      sync: (list) => alarms.sync(JSON.stringify(list)),
      allowed: () => !!alarms.notifyAllowed(),
      ask: () => alarms.askNotify(),
      dismiss: (id) => { if (typeof alarms.dismiss === "function") alarms.dismiss(String(id)); },
    };
  }

  const native = window.NSLMNative;
  if (native && typeof native.ttsSpeak === "function") {
    let seq = 0, ttsCb = null, sttCb = null, micCb = null;
    window.__nslmSpeech = (kind, data) => {
      if (kind === "tts-start") { if (ttsCb && ttsCb.id === data) ttsCb.onStart?.(); }
      else if (kind === "tts-end") { if (ttsCb && ttsCb.id === data.id) { const cb = ttsCb; ttsCb = null; cb.onEnd?.(!!data.ok); } }
      else if (kind === "stt-partial") sttCb?.onPartial?.(data);
      else if (kind === "stt-final") { const cb = sttCb; sttCb = null; cb?.onFinal?.(data); }
      else if (kind === "stt-error") { const cb = sttCb; sttCb = null; cb?.onError?.(data.message, !!data.fatal); }
      else if (kind === "mic-ready") micCb?.onReady?.();
      else if (kind === "mic-speech") micCb?.onSpeech?.(!!data);
      else if (kind === "mic-partial") micCb?.onPartial?.(data);
      else if (kind === "mic-final") micCb?.onFinal?.(data);
      else if (kind === "mic-nomatch") micCb?.onFinal?.("");
      else if (kind === "mic-error") { const cb = micCb; if (data.fatal) micCb = null; cb?.onError?.(data.message, !!data.fatal); }
      else if (kind === "mic-fallback") { const cb = micCb; micCb = null; cb?.onFallback?.(); }
      else if (kind === "test-played") window.__nslmTestPlayed?.(data);
      else if (kind.startsWith("seg-")) window.__nslmSeg?.(kind, data);
    };
    host.speech = {
      tts: {
        label: "手機系統的語音合成",
        available: () => !!native.ttsAvailable(),
        speak(text, cb = {}) { const id = "u" + (++seq); ttsCb = { id, ...cb }; native.ttsSpeak(id, String(text)); },
        stop() { ttsCb = null; native.ttsStop(); },
      },
      stt: {
        label: "手機系統的語音辨識",
        available: () => !!native.sttAvailable(),
        start(opts = {}) { sttCb = opts; native.sttStart(opts.lang || "zh-TW"); },
        stop() { sttCb = null; native.sttStop(); },
      },
    };
    if (typeof native.micOpen === "function") {
      host.speech.mic = {
        label: "手機的連續收音（麥克風只開一次）",
        available: () => !!native.micSupported(),
        open(opts = {}) { micCb = opts; native.micOpen(opts.lang || "zh-TW"); },
        close() { micCb = null; native.micClose(); },
        gate(speaking) { native.micGate(!!speaking); },
      };
    }
  }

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

  T.app?.onBackButtonPress?.(() => {
    const open = !document.getElementById("settings").hidden || document.getElementById("dlg").open || !document.getElementById("call").hidden
      || !document.getElementById("modelPop").hidden || !document.getElementById("ctxPop").hidden || !document.getElementById("slashMenu").hidden
      || document.getElementById("app").matches(".side-open, .profile-force");
    if (document.getElementById("dlg").open) document.getElementById("dlg").close("cancel");
    else if (open) document.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape" }));
    else host.exit();
  })?.catch?.(() => {});

  window.NSLM_HOST = host;
})();
