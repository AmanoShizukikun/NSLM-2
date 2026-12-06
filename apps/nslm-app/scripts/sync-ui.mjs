import { copyFileSync, cpSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const app = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const repo = resolve(app, "..", "..");
const out = join(app, "ui");
const MARK = "<!-- NSLM_HOST -->";

const page = readFileSync(join(repo, "scripts", "deploy", "nslm_server_ui.html"), "utf8");
if (page.split(MARK).length !== 2) {
  console.error(`nslm_server_ui.html 裡要剛好有一個 ${MARK}（host.js 插在那裡）`);
  process.exit(1);
}
if (!page.includes("window.NSLM_HOST")) {
  console.error("nslm_server_ui.html 沒有讀 window.NSLM_HOST：應用程式會直接連不存在的同源伺服器");
  process.exit(1);
}

rmSync(out, { recursive: true, force: true });
mkdirSync(join(out, "static"), { recursive: true });
writeFileSync(join(out, "index.html"), page.replace(MARK, '<script src="/host.js"></script>'));
copyFileSync(join(app, "ui-src", "host.js"), join(out, "host.js"));
for (const f of ["style.css", "stage.js", "stage-live2d.js", "stage-3d.js", "caption.js", "logo.png", "logo-256.png", "avatar.png"]) {
  copyFileSync(join(repo, "webui", "static", f), join(out, "static", f));
}
cpSync(join(repo, "webui", "static", "stage3d"), join(out, "static", "stage3d"), { recursive: true });
const stage = join(app, "stage-assets");
const hasStage = existsSync(join(stage, "manifest.json"));
if (hasStage) cpSync(stage, join(out, "stage"), { recursive: true });
console.log(`ui/ 已更新（${out}）${hasStage ? "，含角色舞台的模型檔" : "；沒有 stage-assets/：Live2D／3D 舞台會改用頭像"}`);
