import assert from "node:assert/strict";
import { createRequire } from "node:module";
import { test } from "node:test";

const require = createRequire(import.meta.url);
const S = require("../../../webui/static/stage.js");

function seeded(seed = 1) {
  let x = seed;
  return () => { x = (x * 1103515245 + 12345) % 2147483648; return x / 2147483648; };
}

function run(p, seconds) {
  const out = [];
  for (let i = 0; i < Math.round(seconds * 60); i++) out.push(p.tick(1 / 60));
  return out;
}

test("表情和協定的 12 個表情 token 同名、同順序", () => {
  assert.deepEqual(S.EMOTIONS, ["neutral", "happy", "sad", "angry", "surprised", "relaxed", "shy", "worried", "playful", "sleepy", "serious", "love"]);
  assert.deepEqual(S.MOTIONS, ["nod", "shake", "tilt", "bow", "wave", "jump"]);
  for (const e of S.EMOTIONS) assert.ok(S.LABEL[e], e);
});

test("待機：會眨眼、會呼吸、嘴巴閉著、頭不會亂轉", () => {
  const p = new S.Performer({ random: seeded(7) });
  const frames = run(p, 20);
  const blinks = frames.filter((f, i) => f.blink > 0.9 && frames[i - 1]?.blink <= 0.9).length;
  assert.ok(blinks >= 3 && blinks <= 9, `20 秒眨了 ${blinks} 次`);
  assert.ok(frames.every((f) => f.mouth === 0));
  assert.ok(Math.max(...frames.map((f) => f.body.breath)) > 0.95 && Math.min(...frames.map((f) => f.body.breath)) < 0.05);
  assert.ok(frames.every((f) => Math.abs(f.head.yaw) < 0.4 && Math.abs(f.head.pitch) < 0.3 && Math.abs(f.head.roll) < 0.2));
  assert.equal(frames.at(-1).top, "neutral");
});

test("表情淡入、維持時間到了回到底色；不認得的表情不動", () => {
  const p = new S.Performer({ random: seeded() });
  assert.equal(p.setExpression("furious"), false);
  assert.equal(p.setExpression("happy", { hold: 2 }), true);
  const early = run(p, 0.1).at(-1);
  assert.ok(early.expression.happy > 0.3 && early.expression.happy < 0.9 && early.expression.neutral > 0.1, "淡入中");
  const held = run(p, 1.5).at(-1);
  assert.equal(held.top, "happy");
  assert.ok(held.expression.happy > 0.99 && !("neutral" in held.expression));
  assert.equal(run(p, 2).at(-1).top, "neutral");
  p.setExpression("relaxed", { base: true });
  p.setExpression("surprised", { hold: 0.5 });
  assert.equal(run(p, 0.4).at(-1).top, "surprised");
  assert.equal(run(p, 2).at(-1).top, "relaxed");
});

test("嘴型：音量要持續餵，停了就合起來", () => {
  const p = new S.Performer({ random: seeded() });
  for (let i = 0; i < 30; i++) { p.setMouth(0.8); p.tick(1 / 60); }
  assert.ok(Math.abs(p.tick(1 / 60).mouth - 0.8) < 0.05);
  const after = run(p, 0.8);
  assert.ok(after.at(-1).mouth < 0.01, "0.25 秒沒有新的音量就合起來");
  p.setMouth(7);
  assert.ok(run(p, 0.2).at(-1).mouth <= 1);
});

test("照文字的節奏動嘴：長度和文字成比例，念完合起來，括號裡的動作不念", () => {
  const p = new S.Performer({ random: seeded(3) });
  const short = p.speak("主人好呀");
  const long = new S.Performer().speak("主人好呀，長門櫻在這裡。今天想聊什麼呢？");
  assert.ok(short > 0.6 && short < 1.0 && long > short * 3, `${short} / ${long}`);
  assert.equal(new S.Performer().speak("（狐耳輕輕抖了抖）"), 0);
  assert.equal(new S.Performer().speak("（狐耳輕輕抖了抖）主人好呀"), short);
  const talking = run(p, short);
  assert.ok(talking.filter((f) => f.mouth > 0.2).length > talking.length * 0.25, "說話時嘴有在動");
  assert.ok(new Set(talking.filter((f) => f.mouth > 0.12).map((f) => f.viseme)).size >= 3, "嘴型有變化");
  assert.ok(run(p, 0.6).at(-1).mouth < 0.02);
  p.speak("很長很長很長很長很長的一句話");
  p.stopSpeaking();
  assert.ok(run(p, 0.5).at(-1).mouth < 0.02);
});

test("視線：平滑地轉過去、超出範圍會夾住、null 回到游移；想事情時往上看", () => {
  const p = new S.Performer({ random: seeded() });
  p.lookAt(5, -5);
  const f = run(p, 1.5).at(-1);
  assert.ok(Math.abs(f.look.x - 1) < 0.02 && Math.abs(f.look.y + 1) < 0.02);
  assert.ok(f.head.yaw > 0.3 && f.head.pitch < -0.2, "頭跟著視線轉一點");
  p.lookAt(null);
  assert.ok(Math.abs(run(p, 3).at(-1).look.x) < 0.5);
  p.setState("thinking");
  const t = run(p, 2).at(-1);
  assert.ok(t.look.y > 0.3 && t.head.roll > 0.1 && t.state === "thinking");
  p.setState("bogus");
  assert.equal(p.tick(0.01).state, "thinking");
});

test("動作：做完回到原位；不認得的動作不做", () => {
  const p = new S.Performer({ random: seeded() });
  p.lookAt(0, 0);
  run(p, 1);
  assert.equal(p.play("backflip"), false);
  assert.equal(p.play("nod"), true);
  const frames = run(p, 0.9);
  assert.ok(frames.some((f) => f.motion === "nod" && f.head.pitch < -0.3), "點頭時頭往下");
  const rest = run(p, 0.5).at(-1);
  assert.ok(rest.motion === null && Math.abs(rest.head.pitch) < 0.1);
  p.play("jump");
  assert.ok(run(p, 0.35).some((f) => f.body.lift > 0.8));
  p.play("wave");
  assert.ok(run(p, 0.7).some((f) => f.wave > 0.9));
});

test("Live2D：姿勢換成 Cubism 的標準參數", () => {
  const p = new S.Performer({ random: seeded() });
  p.lookAt(1, 0);
  p.setExpression("happy");
  let pose;
  for (let i = 0; i < 120; i++) { p.setMouth(0.5); pose = p.tick(1 / 60); }
  const params = S.live2dParams({ ...pose, blink: 0 });
  assert.ok(Math.abs(params.ParamMouthOpenY - 0.5) < 0.05);
  assert.ok(params.ParamMouthForm > 0.9 && params.ParamEyeLSmile > 0.9 && params.ParamCheek > 0.25, "開心：嘴角上揚、笑眼");
  assert.ok(params.ParamAngleX > 10 && params.ParamAngleX <= 30 && Math.abs(params.ParamEyeBallX - 1) < 0.05);
  assert.ok(Math.abs(params.ParamEyeLOpen - 1) < 0.01 && params.ParamBreath >= 0 && params.ParamBreath <= 1);
  assert.equal(S.live2dParams({ ...pose, blink: 1 }).ParamEyeLOpen, 0, "眨眼時眼睛閉上");
  const wink = S.live2dParams({ ...pose, blink: 0, expression: { playful: 1 } });
  assert.ok(wink.ParamEyeLOpen < 0.2 && wink.ParamEyeROpen > 0.9);
  assert.ok(S.live2dParams({ ...pose, blink: 0, expression: { sleepy: 1 } }).ParamEyeROpen < 0.5);
});

test("3D：照模型有的形狀鍵挑對照表；表情、眨眼、嘴型", () => {
  assert.equal(S.pickMorphPreset(["V40_Blink", "V40_Smile", "Ear_Alert_L"]), "v40");
  assert.equal(S.pickMorphPreset(["happy", "aa", "blink"]), "vrm");
  assert.equal(S.pickMorphPreset(["Fcl_ALL_Joy"]), "generic");
  assert.equal(S.pickMorphPreset(undefined), "generic");
  const pose = { expression: { happy: 1 }, blink: 0.7, mouth: 0.6, viseme: 2 };
  const vrm = S.morphWeights(pose, "vrm");
  assert.deepEqual([vrm.happy, vrm.blink, +vrm.ou.toFixed(3), vrm.aa], [1, 0.7, 0.33, 0]);
  assert.ok(S.morphWeights({ ...pose, viseme: 0 }, "vrm").aa < 0.3, "aa 張嘴最小");
  const v40 = S.morphWeights(pose, "v40");
  assert.ok(v40.V40_Joy > 0.7 && v40.Ear_Alert_L > 0.4 && v40.V40_Blink === 0.7 && v40.V40_U > 0.5 && v40.V40_A === 0);
  for (const preset of ["vrm", "v40"]) {
    for (const e of S.EMOTIONS) {
      const w = S.morphWeights({ expression: { [e]: 1 }, blink: 0, mouth: 0, viseme: 0 }, preset);
      assert.ok(Object.values(w).every((v) => v >= 0 && v <= 1), `${preset}/${e}`);
    }
  }
  assert.ok(S.morphWeights({ expression: { sleepy: 1 }, blink: 0.1, mouth: 0, viseme: 0 }, "v40").V40_Blink >= 0.45);
});

test("從回覆文字猜表情：保守，猜不到就不動", () => {
  for (const [text, want] of [
    ["（狐耳開心地豎起來，尾巴輕快地左右搖晃）主人今天看起來超有幹勁的！", "happy"],
    ["（臉紅地低下頭）主、主人不要突然這樣說啦……", "shy"],
    ["主人，請打安心專線 1925，長門櫻很擔心您。", "worried"],
    ["（狐耳一下子豎直）主人，這個不行喔。", "surprised"],
    ["（耳朵瞬間豎直，尾巴開心地左右甩動）今天也見到面了呢 🌸", "happy"],
    ["嗚……長門櫻好難過。", "sad"],
    ["台灣最高的山是玉山，主峰海拔 3,952 公尺。", null],
    ["", null],
  ]) assert.equal(S.emotionFromText(text), want, text);
});

function fakeDoc() {
  const make = (tag) => {
    const cls = new Set();
    const e = {
      tagName: tag, children: [], style: {}, dataset: {}, hidden: false, textContent: "", title: "", src: "", alt: "", removed: false,
      classList: { toggle: (c, on) => (on ? cls.add(c) : cls.delete(c)), contains: (c) => cls.has(c) },
      set className(v) { cls.clear(); String(v).split(/\s+/).filter(Boolean).forEach((c) => cls.add(c)); },
      get className() { return [...cls].join(" "); },
      append(...kids) { e.children.push(...kids); },
      remove() { e.removed = true; },
      cloneNode() { return make(tag); },
      replaceWith(other) { e.replaced = other; },
    };
    return e;
  };
  const doc = { createElement: make };
  const container = make("div");
  container.ownerDocument = doc;
  return container;
}

function fakeRuntime(kind, log, morphs) {
  return {
    async load(canvas, url, opts) {
      log.push(["load", url, !!opts?.low]);
      if (url === "bad") throw new Error("檔案壞了");
      return kind === "live2d"
        ? { setParam: (id, v) => log.push(["param", id, v]), update: () => {}, draw: () => log.push(["draw"]), resize: () => {}, dispose: () => log.push(["dispose"]) }
        : { morphs, setMorph: (n, v) => log.push(["morph", n, v]), setHead: (...a) => log.push(["head", ...a]), setLook: (...a) => log.push(["look", ...a]),
            setPose: (p) => log.push(["pose", p.wave]),
            playClip: (n) => log.push(["clip", n]), update: () => {}, render: () => log.push(["render"]), dispose: () => log.push(["dispose"]) };
    },
  };
}

test("舞台：角色沒有模型檔、渲染器沒接上、載入失敗都退回頭像並說明原因；低效能模式照樣載入模型", async () => {
  S.registerRuntime("live2d", null);
  S.registerRuntime("3d", null);
  const c = fakeDoc();
  const stage = S.create(c, { mode: "live2d", avatar: "/static/avatar.png", name: "長門櫻", auto: false, random: seeded() });
  assert.deepEqual(await stage.ready, { mode: "avatar", fallback: stage.fallback });
  assert.match(stage.fallback, /這個角色還沒有 Live2D 模型檔/);
  assert.equal(stage.wanted, "live2d");
  assert.equal(c.dataset.stage, "avatar");
  stage.setExpression("happy");
  stage.setState("speaking");
  for (let i = 0; i < 60; i++) { stage.setMouth(0.7); stage.tick(1 / 60); }
  assert.equal(c.classList.contains("talking"), true);
  assert.equal(c.dataset.emotion, "happy");
  assert.equal(c.dataset.state, "speaking");
  const log = [];
  S.registerRuntime("live2d", fakeRuntime("live2d", log));
  assert.match((await stage.setMode("live2d")).fallback, /這個角色還沒有 Live2D 模型檔/);
  assert.equal((await stage.setMode("avatar")).fallback, null);
  const none = S.create(fakeDoc(), { mode: "3d", model: { "3d": { model: "m.glb" } }, auto: false });
  assert.match((await none.ready).fallback, /3D 的渲染器還沒接上/);
  assert.throws(() => S.registerRuntime("vrm", {}));
  stage.dispose();
  assert.equal(c.dataset.stage, undefined);

  const bad = S.create(fakeDoc(), { mode: "live2d", model: { live2d: "bad" }, auto: false });
  assert.match((await bad.ready).fallback, /模型載入失敗（檔案壞了）/);
  const low = S.create(fakeDoc(), { mode: "live2d", model: { live2d: "m.moc3" }, low: true, auto: false });
  assert.deepEqual(await low.ready, { mode: "live2d", fallback: null });
  assert.deepEqual(log.at(-1), ["load", "m.moc3", true], "低效能模式：照樣載入，渲染器收到 low");
  S.registerRuntime("live2d", null);
});

test("舞台：接上渲染器之後，同一套指令驅動 Live2D 的參數與 3D 的形狀鍵", async () => {
  const log = [];
  S.registerRuntime("live2d", fakeRuntime("live2d", log));
  const stage = S.create(fakeDoc(), { mode: "live2d", model: { live2d: "sakura.model3.json" }, auto: false, random: seeded() });
  assert.deepEqual(await stage.ready, { mode: "live2d", fallback: null });
  stage.setExpression("happy");
  for (let i = 0; i < 90; i++) { stage.setMouth(0.6); stage.tick(1 / 60); }
  const lastParam = (id) => log.filter((x) => x[0] === "param" && x[1] === id).at(-1)[2];
  assert.ok(Math.abs(lastParam("ParamMouthOpenY") - 0.6) < 0.05 && lastParam("ParamMouthForm") > 0.9);
  assert.ok(log.filter((x) => x[0] === "draw").length === 90);

  const log3 = [];
  S.registerRuntime("3d", fakeRuntime("3d", log3, ["V40_Blink", "V40_Smile", "V40_A"]));
  assert.match((await stage.setMode("3d")).fallback, /這個角色還沒有 3D 模型檔/);
  assert.ok(log.some((x) => x[0] === "dispose"), "換模式時釋放原本的模型");
  const three = S.create(fakeDoc(), { mode: "3d", model: { "3d": "sakura.glb" }, auto: false, random: seeded() });
  assert.equal((await three.ready).mode, "3d");
  three.setExpression("sad");
  three.play("nod");
  for (let i = 0; i < 60; i++) three.tick(1 / 60);
  three.play("wave");
  for (let i = 0; i < 40; i++) three.tick(1 / 60);
  assert.ok(log3.some((x) => x[0] === "pose" && x[1] > 0.5), "整個姿勢（揮手）也交給渲染器");
  const lastMorph = (n) => log3.filter((x) => x[0] === "morph" && x[1] === n).at(-1)?.[2];
  assert.ok(lastMorph("V40_Sad") > 0.6 && lastMorph("Ear_Relax_L") > 0.9, "用長門櫻模型的形狀鍵命名");
  assert.ok(log3.some((x) => x[0] === "clip" && x[1] === "nod") && log3.some((x) => x[0] === "head") && log3.some((x) => x[0] === "render"));
  S.registerRuntime("live2d", null);
  S.registerRuntime("3d", null);
});

test("舞台：容器的大小變了（視窗縮放、旁邊的面板開關、轉向），下一格就告訴渲染器新的大小；沒變就不吵它", async () => {
  const sizes = [];
  S.registerRuntime("3d", { async load() { return { morphs: [], setMorph() {}, setHead() {}, setLook() {}, update() {}, render() {}, resize: (w, h) => sizes.push([w, h]), dispose() {} }; } });
  const box = fakeDoc();
  let rect = { width: 1200, height: 660 };
  box.getBoundingClientRect = () => rect;
  const stage = S.create(box, { mode: "3d", model: { "3d": "x.glb" }, auto: false, random: seeded() });
  await stage.ready;
  assert.deepEqual(sizes, [[1200, 660]], "載入後量一次");
  for (let i = 0; i < 30; i++) stage.tick(1 / 60);
  assert.equal(sizes.length, 1, "大小沒變：不重設");
  rect = { width: 600, height: 660 };
  stage.tick(1 / 60);
  assert.deepEqual(sizes.at(-1), [600, 660]);
  rect = { width: 660, height: 380 };
  stage.tick(1 / 60);
  stage.tick(1 / 60);
  assert.deepEqual(sizes, [[1200, 660], [600, 660], [660, 380]]);
  stage.dispose();
  S.registerRuntime("3d", null);
});
