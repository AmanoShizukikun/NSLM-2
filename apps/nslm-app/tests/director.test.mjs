import assert from "node:assert/strict";
import { test } from "node:test";
import { createDirector } from "../../../webui/static/stage3d/director.js";
import { buildActivities } from "../../../webui/static/stage3d/activities.js";

function fakeRoom() {
  const state = { chair: 0, wardrobe: 0, quilt: 0 }, log = [];
  return {
    log,
    home: { pos: [-1.9, 2.25], yaw: -Math.PI / 4 },
    path: (from, to) => [to.slice()],
    spots: {
      desk: { pos: [-3, 0.54, 0.97], yaw: Math.PI, approach: [-2.31, 1.25], surface: "chair" },
      bedSit: { pos: [-1.2, 0.56, 1.36], yaw: 0, approach: [-1.2, 1.9], surface: "bed" },
      bedLie: { pos: [-0.97, 0.55, 0.7], yaw: -Math.PI / 2, approach: [-1.2, 1.9], surface: "bed" },
      shelf: { pos: [-0.82, 0, 2.55], yaw: Math.PI / 2, approach: [-0.82, 2.55] },
      wardrobe: { pos: [-1.23, 0, 3.65], yaw: Math.PI / 2, approach: [-1.23, 3.65] },
      stretch: { pos: [-2.45, 0, 2.95], yaw: -Math.PI / 4, approach: [-2.45, 2.95] },
    },
    furniture: {
      get: (n) => state[n],
      set: (n, k) => { state[n] = k; },
      seatAt: (k) => [-3, 0.54, 0.97 + 0.36 * k],
    },
    state,
  };
}
function fakeRig() {
  const posesSet = [], clipsPlayed = [], layers = [];
  const DUR = { sit_stand: 6.5, lie_down: 5, get_up: 5 };
  return {
    posesSet, clipsPlayed,
    root: { position: { x: 0, y: 0, z: 0, set(x, y, z) { this.x = x; this.y = y; this.z = z; } }, rotation: { y: 0 } },
    setPose(fn) { posesSet.push(fn.poseName || "attend"); },
    hasClip: () => true,
    playClip(name, o = {}) {
      for (const l of layers) l.want = 0;
      if (!name) return null;
      const c = { name, duration: DUR[name] ?? 3 };
      const l = { c, t: o.from ?? 0, to: o.to ?? c.duration, rate: o.rate ?? 1, want: 1, hold: !!o.hold };
      layers.push(l); clipsPlayed.push(`${name}@${(o.from ?? 0).toFixed(1)}`);
      return l;
    },
    get clipLayers() { return layers; },
    update(dt) { for (const l of layers) { l.t = Math.min(l.to, l.t + dt * l.rate); if (l.t >= l.to && !l.hold) l.want = 0; } },
    look: null,
  };
}
const POSES = Object.fromEntries(["stand", "walk", "sit", "type", "write", "read", "lie", "asleep", "stretch", "tidy", "reach", "pat"].map((n) => {
  const fn = () => ({});
  fn.poseName = n;
  return [n, fn];
}));
function setup({ hour = 14, only = null, idleSeconds = 180, bedClips = false, interactionClips = false } = {}) {
  const room = fakeRoom(), rig = fakeRig(), said = [];
  let acts = buildActivities(room, { bedClips, interactionClips });
  if (only) acts = { [only]: acts[only] };
  const attendPose = () => ({});
  const d = createDirector({ rig, room, poses: POSES, activities: acts, attendPose, say: (t) => said.push(t), random: () => 0.5, hour: () => hour, idleSeconds });
  const run = (seconds, active = false) => { for (let i = 0; i < Math.round(seconds * 30); i++) d.update(1 / 30, active); };
  const until = (pred, max = 120) => { let t = 0; while (!pred() && t < max) { d.update(1 / 30, false); t += 1 / 30; } return t; };
  return { d, room, rig, said, run, until };
}
const near = (p, [x, z], eps = 0.05) => Math.hypot(p.x - x, p.z - z) < eps;

test("一開始是待命：站在定位點、面對鏡頭；3 分鐘內不會自己走開", () => {
  const { d, room, run } = setup();
  assert.equal(d.state, "attend");
  assert.ok(d.talkReady());
  run(170);
  assert.equal(d.state, "attend");
  assert.ok(near(d.position, room.home.pos) && Math.abs(d.yaw - room.home.yaw) < 0.05);
  run(12);
  assert.equal(d.state, "auto", "閒置滿 180 秒才自己去做事");
});

test("你有動作就重新計時；對話進行中（active）永遠不會走開", () => {
  const { d, run } = setup();
  run(170); d.userActive(); run(170);
  assert.equal(d.state, "attend");
  run(600, true);
  assert.equal(d.state, "attend");
});

test("用筆電：椅子先拉出才坐下、推進去才打字；被打斷時推出來、站起來、把椅子推回去，回到定位點才算待命", () => {
  const { d, room, rig, run, until } = setup({ only: "laptop" });
  run(181);
  until(() => d.phase === "loop");
  assert.equal(d.activity, "laptop");
  const order = rig.posesSet.join(",");
  assert.match(order, /reach.*sit.*type/, `姿勢的順序：${order}`);
  assert.ok(Math.abs(room.state.chair - 0.28) < 0.01, "坐著推進桌子");
  assert.equal(d.upright, false);
  assert.equal(d.talkReady(), false);

  d.userActive();
  assert.equal(d.state, "return");
  assert.equal(d.talkReady(), false, "還坐著：不能回話");
  const t = until(() => d.talkReady());
  assert.ok(t > 0.5 && t < 3, `站起來花了 ${t.toFixed(1)} 秒`);
  assert.equal(d.upright, true);
  until(() => d.state === "attend");
  assert.equal(room.state.chair, 0, "椅子推回去了");
  assert.ok(near(d.position, room.home.pos) && Math.abs(d.yaw - room.home.yaw) < 0.05, "回到定位點、面對鏡頭");
});

test("坐下坐到一半被打斷：先坐完再站起來，椅子照樣推回去", () => {
  const { d, room, rig, until } = setup({ only: "laptop" });
  until(() => d.state === "auto", 200);
  until(() => rig.posesSet.includes("sit"));
  d.userActive();
  until(() => d.state === "attend");
  assert.equal(room.state.chair, 0);
  assert.equal(d.upright, true);
});

test("整理衣櫃：門打開才整理，被打斷會關門", () => {
  const { d, room, until } = setup({ only: "tidy" });
  until(() => d.phase === "loop", 300);
  assert.equal(room.state.wardrobe, 1);
  d.userActive();
  until(() => d.state === "attend");
  assert.equal(room.state.wardrobe, 0);
});

test("看書：從書櫃拿書、先把椅子拉出來再坐在桌前看；被打斷會先站起來、推回椅子、把書放回書櫃再回來", () => {
  const { d, room, rig, until } = setup({ only: "read" });
  until(() => d.phase === "loop", 300);
  assert.equal(d.prop, "book");
  const order = rig.posesSet.join(",");
  assert.match(order, /reach.*reach.*sit.*read/, `拿書、拉椅子、坐下、看書：${order}`);
  assert.ok(Math.abs(room.state.chair - 0.28) < 0.01, "坐在椅子上、推進桌子");
  d.userActive();
  until(() => d.talkReady());
  assert.equal(d.prop, "book", "站起來了，書還在手上（要走回書櫃放）");
  until(() => d.prop === null);
  assert.equal(room.state.chair, 0, "椅子推回去了");
  assert.ok(near(d.position, room.spots.shelf.approach), "書是在書櫃前放下的");
  until(() => d.state === "attend");
});

test("半夜閒置會去睡：先坐在床沿再躺下、拉上被子；睡著時你有動作——掀開被子、坐起來、下床、走回來，站起來之前不能回話", () => {
  const { d, rig, room, until } = setup({ hour: 1 });
  until(() => d.phase === "loop", 300);
  assert.equal(d.activity, "sleep");
  assert.ok(d.sleeping);
  assert.equal(room.state.quilt, 1, "蓋著被子");
  const order = rig.posesSet.join(",");
  assert.match(order, /sit.*lie/, "躺下之前先坐在床沿");
  d.userActive();
  assert.equal(d.talkReady(), false, "躺著不能回話");
  let saw = [];
  until(() => { saw.push(d.upright); return d.talkReady(); });
  assert.ok(saw.filter((u) => !u).length > 20, "起身需要時間");
  assert.equal(rig.posesSet.at(-1), "stand");
  assert.equal(room.state.quilt, 0, "被子掀開了");
  until(() => d.state === "attend");
  assert.equal(d.sleeping, false);
});

test("（躺下／起床片段，bedClips）躺下的片段先坐床沿再躺、蓋被子時停在躺好的那一格；起床的片段從躺著到站起", () => {
  const { d, rig, room, until } = setup({ hour: 1, bedClips: true });
  until(() => d.phase === "loop", 300);
  assert.equal(room.state.quilt, 1, "蓋著被子");
  assert.match(rig.clipsPlayed.join(","), /lie_down@0\.0,lie_down@1\.6$/, `坐上床沿、躺下：${rig.clipsPlayed.join(",")}`);
  assert.ok(rig.clipLayers.some((l) => l.c.name === "lie_down" && l.want > 0 && l.t >= 5), "蓋被子、睡著時停在躺好的那一格");
  assert.equal(rig.posesSet.at(-1), "asleep");
  d.userActive();
  assert.equal(d.talkReady(), false, "躺著不能回話");
  until(() => d.talkReady());
  assert.match(rig.clipsPlayed.join(","), /get_up@0\.0,get_up@3\.4/, `從躺著起來、從床沿站起：${rig.clipsPlayed.join(",")}`);
  assert.equal(room.state.quilt, 0, "被子掀開了");
});

test("（bedClips）躺到一半被叫：不用先躺完，從那個姿勢接著起床（起床的片段從對稱的時間開始）", () => {
  const { d, rig, until, run } = setup({ hour: 1, bedClips: true });
  until(() => rig.clipsPlayed.includes("lie_down@1.6"), 300);
  run(1.0);
  d.userActive();
  until(() => rig.clipsPlayed.some((c) => c.startsWith("get_up")), 2);
  const first = rig.clipsPlayed.find((c) => c.startsWith("get_up"));
  const from = Number(first.split("@")[1]);
  assert.ok(Math.abs(from - 2.4) < 0.15, `起床從 ${first} 開始（躺下停在約 2.6 秒）`);
  const t = until(() => d.talkReady());
  assert.ok(t < 3.5, `站起來花了 ${t.toFixed(1)} 秒`);
});

test("（interactionClips）書桌坐下與站起疊上 sit_stand 片段：坐下用前段、站起用後段", () => {
  const { d, rig, until } = setup({ only: "laptop", interactionClips: true });
  until(() => d.phase === "loop", 300);
  assert.ok(rig.clipsPlayed.includes("sit_stand@0.3"), rig.clipsPlayed.join(","));
  d.userActive();
  until(() => d.talkReady());
  assert.ok(rig.clipsPlayed.includes("sit_stand@4.0"), rig.clipsPlayed.join(","));
});

test("白天不會去睡；點家具（request）馬上去做那件事；摸頭只在待命時有反應", () => {
  const { d, until, run } = setup({ hour: 14 });
  for (let i = 0; i < 6; i++) { until(() => d.state === "auto", 200); assert.notEqual(d.activity, "sleep"); d.userActive(); until(() => d.state === "attend"); }
  assert.equal(d.react("pat"), true);
  run(3);
  assert.equal(d.request("tidy"), true);
  until(() => d.activity === "tidy", 5);
  assert.equal(d.activity, "tidy");
  assert.equal(d.react("pat"), false, "不在待命");
});

test("互動的片段預設不用（角色模型重做中）：書桌、拿書、衣櫃都照程式的姿勢做，順序不變", () => {
  for (const only of ["laptop", "read", "tidy"]) {
    const { d, rig, until } = setup({ only });
    until(() => d.phase === "loop", 300);
    d.userActive();
    until(() => d.state === "attend");
    assert.ok(!rig.clipsPlayed.some((c) => /^(sit_stand|take_book|tidy_wardrobe|lie_down|get_up)@/.test(c)), `${only}：${rig.clipsPlayed.join(",")}`);
  }
});
