import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import vm from "node:vm";

const HOST_JS = readFileSync(new URL("../ui-src/host.js", import.meta.url), "utf8");
const plain = (v) => JSON.parse(JSON.stringify(v));

function loadHost(engine, handlers) {
  const calls = [];
  class Channel { onmessage = null; }
  const base = {
    store_load: () => ({ values: { "nslmapp.server.v1": JSON.stringify("http://192.168.0.10:8080"), "nslmapp.engine.v1": JSON.stringify(engine) }, recovered: [] }),
    app_info: () => ({ version: "0.1.0", platform: "windows", mobile: false, data_dir: "" }),
    ...handlers,
  };
  const invoke = async (cmd, args = {}) => {
    calls.push([cmd, args]);
    if (!base[cmd]) throw new Error(`沒有 ${cmd}`);
    return base[cmd](args);
  };
  const window = { __TAURI__: { core: { invoke, Channel } } };
  const document = { documentElement: { dataset: {}, classList: { toggle() {} } } };
  vm.runInNewContext(HOST_JS, { window, document, crypto: globalThis.crypto, DOMException, setTimeout, console });
  const named = (cmd) => calls.filter(([c]) => c === cmd).map(([, a]) => a);
  return { host: window.NSLM_HOST, calls, named };
}

const reply = (text) => ({ choices: [{ delta: { content: text } }] });
const answer = (text) => ({ onEvent }) => {
  onEvent.onmessage(reply(text));
  onEvent.onmessage({ __end: true });
  return { finish_reason: "stop" };
};

async function collect(stream) {
  const out = [];
  for await (const ev of stream) out.push(plain(ev));
  return out;
}

test("連 NS-LM 伺服器時 harness 在應用程式這邊跑：工具清單讀本機、聊天走 local_chat_start 並帶 remote", async () => {
  const { host, named } = loadHost("server", {
    api_get: ({ path }) => (path === "/props" ? { status: 200, body: { nslm_engine: true, model: "m1" } } : { status: 404, body: {} }),
    local_get: () => ({ status: 200, body: { tools: [{ name: "calc" }] } }),
    remote_models: () => ({ status: 200, body: { data: [{ id: "m1", nslm_engine: true, meta: { tools: ["calc"] } }] } }),
    local_chat_start: answer("嗨"),
  });
  await host.ready;
  assert.equal(host.harness(), false, "還沒看過 /props");
  assert.equal((await host.get("/props", "k")).json.nslm_engine, true);
  assert.equal(host.harness(), true);
  assert.equal((await host.get("/v1/tools")).json.tools[0].name, "calc");
  assert.deepEqual(plain(named("local_get")), [{ path: "/v1/tools" }]);
  assert.equal((await host.get("/v1/models", "k")).json.data[0].meta.tools[0], "calc");
  assert.deepEqual(plain(named("remote_models")), [{ server: "http://192.168.0.10:8080", key: "k" }]);

  assert.deepEqual(await collect(host.chat({ model: "m1", messages: [] }, "k")), [reply("嗨")]);
  const [start] = named("local_chat_start");
  assert.deepEqual(plain(start.remote), { url: "http://192.168.0.10:8080", key: "k", model: "m1" });
  assert.equal(named("chat_start").length, 0);
  assert.equal(named("api_get").length, 1, "已經知道是 NS-LM 伺服器，不用再問一次");
});

test("一般 OpenAI 相容伺服器維持轉送：先問 /props，沒有 nslm_engine 就走 chat_start", async () => {
  const { host, named } = loadHost("server", {
    api_get: () => ({ status: 200, body: { model: "gpt" } }),
    remote_models: () => ({ status: 200, body: { data: [{ id: "gpt" }] } }),
    chat_start: answer("hello"),
  });
  await host.ready;
  assert.deepEqual(await collect(host.chat({ model: "gpt", messages: [] }, "")), [reply("hello")]);
  assert.deepEqual(plain(named("api_get")), [{ server: "http://192.168.0.10:8080", key: null, path: "/props" }]);
  assert.equal(named("chat_start").length, 1);
  assert.equal(named("local_chat_start").length, 0);
  assert.equal(host.harness(), false);
  assert.equal((await host.get("/v1/tools")).status, 200);
  assert.equal(named("local_get").length, 0, "不是 NS-LM 伺服器時工具清單照舊問伺服器");
});

test("這台裝置推理：harness 永遠在本機，聊天不帶 remote", async () => {
  const { host, named } = loadHost("local", {
    local_get: ({ path }) => ({ status: 200, body: { path } }),
    local_chat_start: answer("本機"),
  });
  await host.ready;
  assert.equal(host.harness(), true);
  assert.equal((await host.get("/v1/models")).json.path, "/v1/models");
  assert.deepEqual(await collect(host.chat({ model: "m1", messages: [] }, "")), [reply("本機")]);
  assert.equal(named("local_chat_start")[0].remote, null);
  assert.equal(named("api_get").length + named("remote_models").length, 0);
});
