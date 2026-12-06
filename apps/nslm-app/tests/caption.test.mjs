import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const C = require("../../../webui/static/caption.js");

function setup(opts = {}) {
  let t = 0;
  const log = [];
  const cap = C.create({ now: () => t, onChange: (line) => log.push(line ? `${line.owner}:${line.text}` : "-"), ...opts });
  return { cap, log, at: (ms) => { t = ms; cap.tick(); }, add: (ms) => { t += ms; cap.tick(); } };
}

test("回覆進行中，自言自語不顯示也不排隊；結束後的安靜時間內也不顯示", () => {
  const { cap, log, add } = setup();
  cap.busy(true);
  cap.set("reply", "主人好");
  assert.equal(cap.set("ambient", "書好看～"), false);
  cap.set("reply", "主人好呀，今天");
  assert.deepEqual(log, ["reply:主人好", "reply:主人好呀，今天"]);
  cap.busy(false);
  add(1500);
  assert.equal(cap.set("ambient", "書好看～"), false, "結束後 4 秒內");
  cap.clear("reply");
  add(3000);
  assert.equal(cap.set("ambient", "書好看～"), true);
  assert.equal(log.at(-1), "ambient:書好看～");
  assert.ok(!log.slice(0, -1).some((l) => l.startsWith("ambient")));
});

test("使用者說的話蓋掉回覆；清掉後回到回覆，但要先顯示夠久", () => {
  const { cap, log, add } = setup();
  cap.set("reply", "正在說的回覆");
  cap.set("user", "等一下");
  assert.equal(cap.current.owner, "user");
  cap.clear("user");
  assert.equal(cap.current.owner, "user");
  add(600);
  assert.equal(cap.current.owner, "user");
  add(700);
  assert.deepEqual(cap.current, { owner: "reply", text: "正在說的回覆", who: "" });
  assert.deepEqual(log, ["reply:正在說的回覆", "user:等一下", "reply:正在說的回覆"]);
});

test("同一個擁有者更新文字（串流）不受最短時間限制；高的蓋低的不用等", () => {
  const { cap, log } = setup();
  cap.set("ambient", "嗯");
  cap.set("reply", "a");
  cap.set("reply", "ab");
  cap.set("reply", "abc");
  cap.set("user", "停");
  assert.deepEqual(log, ["ambient:嗯", "reply:a", "reply:ab", "reply:abc", "user:停"]);
});

test("自言自語顯示幾秒後自己消失；回覆清掉後不會跳回舊的自言自語", () => {
  const { cap, log, add } = setup();
  cap.set("ambient", "今天天氣真好");
  add(3000);
  assert.equal(cap.current.owner, "ambient");
  add(200);
  assert.equal(cap.current, null);
  cap.set("ambient", "要不要看書呢");
  cap.busy(true);
  cap.set("reply", "回覆");
  cap.busy(false);
  cap.clear("reply");
  add(10000);
  assert.equal(cap.current, null, "被回覆蓋掉的自言自語已經丟掉了");
  assert.deepEqual(log, ["ambient:今天天氣真好", "-", "ambient:要不要看書呢", "reply:回覆", "-"]);
});

test("三邊高頻交替呼叫：畫面不會跟著閃", () => {
  const { cap, log, add } = setup();
  cap.busy(true);
  for (let i = 0; i < 200; i++) {
    cap.set("reply", "回".repeat((i % 30) + 1));
    cap.set("ambient", `自言自語 ${i}`);
    if (i % 50 === 10) cap.set("user", "使用者");
    if (i % 50 === 14) cap.clear("user");
    add(100);
  }
  const owners = log.map((l) => l.split(":")[0]);
  const switches = owners.filter((o, i) => i && o !== owners[i - 1]).length;
  assert.ok(!owners.includes("ambient"), "對話中完全沒有自言自語");
  assert.ok(switches <= 8, `擁有者只換了 ${switches} 次（4 次辨識進出）`);
});

test("不認得的擁有者是程式錯誤；reset 清乾淨", () => {
  const { cap } = setup();
  assert.throws(() => cap.set("system", "x"));
  cap.set("reply", "x");
  cap.reset();
  assert.equal(cap.current, null);
});
