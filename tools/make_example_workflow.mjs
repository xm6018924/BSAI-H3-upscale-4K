// 重新生成 60 个参数位的新版示例工作流（v2.13.1 布局），并用真实前端校验。
//
// 用法：node tools/make_example_workflow.mjs [chromePath] [url]
// 产出：workflows/BSAI-H3-v2.13.1-最佳效果.json
// 旧文件 workflows/BSAI-H3-v2.7.0-最佳效果.json 保留作历史参考，不再作为入口示例。

import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = process.argv[2] ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const URL_BASE = process.argv[3] ?? "http://127.0.0.1:8181/";
const PORT = 9334;

const PLUGIN = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const OLD_FILE = path.join(PLUGIN, "workflows", "BSAI-H3-v2.7.0-最佳效果.json");
const NEW_FILE = path.join(PLUGIN, "workflows", "BSAI-H3-v2.13.1-最佳效果.json");
const SPEC = JSON.parse(readFileSync(path.join(PLUGIN, "tools", "_node_spec.json"), "utf8"));

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// 示例档位：自动路由（面板只展开 9 行），其余取插件默认值
const OVERRIDES = {
    model_name: "Auto Route (content-based)",
    auto_prefer: "Quality",
    scale: 4.0,
    detail_amount: 0.5,
    detail_mode: "smart",
    softness: 0.1,
    face_restore: "Off",
};

const values = SPEC.order.map((name) => (name in OVERRIDES ? OVERRIDES[name] : SPEC.fields[name].default));

const graph = JSON.parse(readFileSync(OLD_FILE, "utf8"));
const node = graph.nodes.find((n) => n.type === "BSAI_H3_Upscale4K");
if (!node) throw new Error("旧示例里没有 BSAI_H3_Upscale4K");
node.widgets_values = values;
const loader = graph.nodes.find((n) => n.type === "LoadImage");
if (loader) loader.widgets_values = ["bsai_h3_example.png", "image"];
node.size = [430, 520];

const profile = mkdtempSync(path.join(os.tmpdir(), "bsai-wf-"));
const chrome = spawn(CHROME, [
    "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
    "--disable-extensions", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
    "--window-size=1600,1000", URL_BASE,
], { stdio: "ignore" });

function cleanup(code) {
    try { chrome.kill("SIGKILL"); } catch { /* ignore */ }
    try { rmSync(profile, { recursive: true, force: true, maxRetries: 3 }); } catch { /* ignore */ }
    process.exit(code);
}

async function pageTarget() {
    const deadline = Date.now() + 60_000;
    while (Date.now() < deadline) {
        try {
            const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
            const page = list.find((t) => t.type === "page" && t.url.startsWith(URL_BASE.replace(/\/$/, "")));
            if (page?.webSocketDebuggerUrl) return page.webSocketDebuggerUrl;
        } catch { /* retry */ }
        await sleep(500);
    }
    throw new Error("找不到页面调试目标");
}

class Cdp {
    constructor(ws) {
        this.ws = ws;
        this.id = 0;
        this.pending = new Map();
        ws.addEventListener("message", (event) => {
            const msg = JSON.parse(event.data);
            const slot = this.pending.get(msg.id);
            if (!slot) return;
            this.pending.delete(msg.id);
            msg.error ? slot.reject(new Error(JSON.stringify(msg.error))) : slot.resolve(msg.result);
        });
    }

    static async connect(url) {
        const ws = new WebSocket(url);
        await new Promise((resolve, reject) => {
            ws.addEventListener("open", resolve, { once: true });
            ws.addEventListener("error", reject, { once: true });
        });
        return new Cdp(ws);
    }

    send(method, params = {}) {
        const id = ++this.id;
        return new Promise((resolve, reject) => {
            this.pending.set(id, { resolve, reject });
            this.ws.send(JSON.stringify({ id, method, params }));
        });
    }

    async evaluate(expression, attempt = 0) {
        try {
            const result = await this.send("Runtime.evaluate", {
                expression, awaitPromise: true, returnByValue: true, timeout: 180_000,
            });
            if (result.exceptionDetails) {
                throw new Error(result.exceptionDetails.exception?.description ?? JSON.stringify(result.exceptionDetails));
            }
            return result.result?.value;
        } catch (error) {
            if (attempt < 4 && /context was destroyed|Cannot find context/i.test(error.message)) {
                await sleep(1500);
                return this.evaluate(expression, attempt + 1);
            }
            throw error;
        }
    }
}

const PROBE = `(async () => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const t0 = Date.now();
  while (!(window.app && window.app.graph) && Date.now() - t0 < 120000) await wait(400);
  if (!window.app) return { error: "前端未就绪" };
  try { app.graph.clear(); } catch {}
  app.graph.configure(${JSON.stringify(graph)});
  await wait(1500);

  const node = app.graph._nodes.find((n) => n.type === "BSAI_H3_Upscale4K");
  if (!node) return { error: "节点未创建" };

  const bad = [];
  for (const w of node.widgets) {
    const opts = Array.isArray(w.options?.values) ? w.options.values : null;
    if (!opts) continue;
    if (!opts.includes(w.value)) bad.push({ name: w.name, value: w.value });
  }
  const shown = node.widgets.filter((w) => !w.hidden && !(w.options && w.options.hidden)).map((w) => w.name);
  const serialized = app.graph.serialize();
  return {
    bad,
    shown,
    height: Math.round(node.size[1]),
    width: Math.round(node.size[0]),
    slots: node.widgets_values?.length ?? 0,
    nodes: app.graph._nodes.map((n) => n.type),
    serialized,
  };
})()`;

try {
    const cdp = await Cdp.connect(await pageTarget());
    await cdp.send("Runtime.enable");
    for (let i = 0; i < 80; i += 1) {
        const state = await cdp.evaluate("({ready: document.readyState, hasApp: Boolean(window.app && window.app.graph)})");
        if (state?.ready === "complete" && state?.hasApp) break;
        await sleep(1000);
    }
    const result = await cdp.evaluate(PROBE);
    if (result?.error) throw new Error(result.error);
    if (result.bad.length) throw new Error(`选项不合法: ${JSON.stringify(result.bad)}`);
    if (result.slots !== 60) throw new Error(`widgets_values 长度 ${result.slots}`);
    if (result.shown.length !== 9) throw new Error(`自动路由应显示 9 行，实际 ${result.shown.length}: ${result.shown.join(",")}`);

    const out = result.serialized;
    const target = out.nodes.find((n) => n.type === "BSAI_H3_Upscale4K");
    target.size = [result.width, result.height];
    writeFileSync(NEW_FILE, `${JSON.stringify(out, null, 2)}\n`, "utf8");

    // 二次校验：把刚写出的文件内容再读回前端加载一遍
    const reread = JSON.parse(readFileSync(NEW_FILE, "utf8"));
    const verify = await cdp.evaluate(`(async () => {
      const wait = (ms) => new Promise((r) => setTimeout(r, ms));
      try { app.graph.clear(); } catch {}
      app.graph.configure(${JSON.stringify(reread)});
      await wait(1200);
      const n = app.graph._nodes.find((x) => x.type === "BSAI_H3_Upscale4K");
      if (!n) return { error: "重载失败" };
      const bad = [];
      for (const w of n.widgets) {
        const opts = Array.isArray(w.options?.values) ? w.options.values : null;
        if (opts && !opts.includes(w.value)) bad.push({ name: w.name, value: w.value });
      }
      return {
        bad,
        shown: n.widgets.filter((w) => !w.hidden && !(w.options && w.options.hidden)).map((w) => w.name),
        height: Math.round(n.size[1]),
        scale: n.widgets.find((w) => w.name === "scale")?.value,
        model: n.widgets.find((w) => w.name === "model_name")?.value,
      };
    })()`);
    if (verify?.error) throw new Error(verify.error);
    if (verify.bad.length) throw new Error(`重载后选项不合法: ${JSON.stringify(verify.bad)}`);

    console.log(JSON.stringify({
        file: NEW_FILE,
        nodes: result.nodes,
        widgets: result.slots,
        shownRows: result.shown.length,
        size: [result.width, result.height],
        model: verify.model,
        scale: verify.scale,
        reloadShownRows: verify.shown.length,
        reloadHeight: verify.height,
    }, null, 2));
    console.log("\nOK: 新版示例工作流已生成并双次加载校验通过");
    cleanup(0);
} catch (error) {
    console.error("FAIL:", error.message);
    cleanup(1);
}
