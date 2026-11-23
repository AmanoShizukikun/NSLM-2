// 產生應用程式的前端（ui/）：介面只有一份——scripts/deploy/nslm_server_ui.html（開發板的網頁介面，桌面 WebUI 的精簡版）
// 與 webui/static 的樣式表、圖檔。這裡把它們複製過來，並在主程式前面插入 host.js（把連線與儲存換成 Rust 核心）。
// 改介面請改原本那幾個檔，不要改 ui/（每次建置都會重新產生）。
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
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
for (const f of ["style.css", "logo.png", "logo-256.png", "avatar.png"]) {
  copyFileSync(join(repo, "webui", "static", f), join(out, "static", f));
}
console.log(`ui/ 已更新（${out}）`);
