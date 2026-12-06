import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const app = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const out = join(app, "stage-assets");
const at = process.argv.indexOf("--site");
if (at < 0 || !process.argv[at + 1]) {
  console.error("用法：node scripts/stage-assets.mjs --site <放模型與函式庫的資料夾>");
  process.exit(2);
}
const site = resolve(process.argv[at + 1]);
const opt = (name) => { const i = process.argv.indexOf(name); return i >= 0 && process.argv[i + 1] ? resolve(process.argv[i + 1]) : null; };
const override = { "3d/room/model.glb": opt("--room"), "3d/nagato/model.glb": opt("--character") };
for (const [to, file] of Object.entries(override)) {
  if (file && !existsSync(file)) { console.error(`找不到 ${file}（${to}）`); process.exit(1); }
}

const COPY = [
  ["assets/live2d/live2dcubismcore.min.js", "live2d/live2dcubismcore.min.js"],
  ["assets/live2d/model/NS-V5-Ver1.2/NS-V5-Ver1.2.moc3", "live2d/nagato/model.moc3"],
  ["assets/live2d/model/NS-V5-Ver1.2/NS-V5-Ver1.2.physics3.json", "live2d/nagato/physics3.json"],
  ["assets/live2d/web/ns-v5-hi.webp", "live2d/nagato/texture.webp"],
  ["assets/live2d/web/ns-v5-lo.webp", "live2d/nagato/texture-low.webp"],
  ["assets/models/nagato-sakura/model.glb", "3d/nagato/model.glb"],
  ["assets/models/ns-room/model.glb", "3d/room/model.glb"],
  ["assets/vendor/three/three.module.js", "vendor/three/three.module.js"],
  ["assets/vendor/three/three.core.js", "vendor/three/three.core.js"],
  ["assets/vendor/three/LICENSE", "vendor/three/LICENSE"],
];
const ADDONS = ["loaders/GLTFLoader.js", "utils/BufferGeometryUtils.js", "utils/SkeletonUtils.js", "controls/OrbitControls.js", "environments/RoomEnvironment.js"];

const missing = [...COPY.map(([from]) => from), ...ADDONS.map((f) => `assets/vendor/three/addons/${f}`)].filter((f) => !existsSync(join(site, f)));
if (missing.length) {
  console.error(`${site} 裡少了這些檔：\n  ${missing.join("\n  ")}`);
  process.exit(1);
}

rmSync(out, { recursive: true, force: true });
let bytes = 0;
const put = (to, write) => { mkdirSync(dirname(join(out, to)), { recursive: true }); write(join(out, to)); bytes += statSync(join(out, to)).size; };
for (const [from, to] of COPY) put(to, (dst) => copyFileSync(override[to] || join(site, from), dst));
for (const [to, file] of Object.entries(override)) if (file) console.log(`${to} ← ${file}`);
const clipsDir = opt("--clips");
let hasClips = false;
if (clipsDir) {
  const list = JSON.parse(readFileSync(join(clipsDir, "clips.json"), "utf8"));
  put("3d/nagato/clips/clips.json", (dst) => copyFileSync(join(clipsDir, "clips.json"), dst));
  for (const c of Object.values(list)) put(`3d/nagato/clips/${c.file}`, (dst) => copyFileSync(join(clipsDir, c.file), dst));
  hasClips = true;
  console.log(`3d/nagato/clips ← ${clipsDir}（${Object.keys(list).length} 段）`);
}
for (const f of ADDONS) {
  const src = readFileSync(join(site, "assets/vendor/three/addons", f), "utf8");
  const fixed = src.replace(/from\s+'three'/g, "from '../../three.module.js'");
  if (fixed === src) { console.error(`${f} 裡找不到 from 'three'：three 的版本變了，檢查匯入的寫法`); process.exit(1); }
  put(`vendor/three/addons/${f}`, (dst) => writeFileSync(dst, fixed));
}

const manifest = {
  format: "nslm-stage/1",
  characters: {
    nagato: {
      live2d: {
        core: "live2d/live2dcubismcore.min.js",
        moc: "live2d/nagato/model.moc3",
        physics: "live2d/nagato/physics3.json",
        texture: "live2d/nagato/texture.webp",
        textureLow: "live2d/nagato/texture-low.webp",
        crop: 1,
        pose: { ParamCloth: 1 },
        wave: { raise: { ParamArmRAngle: 30, ParamForearmRAngle: 30, ParamHandRB: 10 }, swing: { ParamForearmRAngle: 8, ParamHandRB: 20 } },
      },
      "3d": {
        three: "vendor/three/three.module.js",
        loader: "vendor/three/addons/loaders/GLTFLoader.js",
        model: "3d/nagato/model.glb",
        room: "3d/room/model.glb",
        controls: "vendor/three/addons/controls/OrbitControls.js",
        environment: "vendor/three/addons/environments/RoomEnvironment.js",
        utils: "vendor/three/addons/utils/BufferGeometryUtils.js",
        ...(hasClips ? { clips: "3d/nagato/clips/clips.json" } : {}),
      },
    },
  },
};
put("manifest.json", (dst) => writeFileSync(dst, JSON.stringify(manifest, null, 2) + "\n"));
console.log(`stage-assets/ 已準備好（${(bytes / 1048576).toFixed(1)} MB）：${out}`);
