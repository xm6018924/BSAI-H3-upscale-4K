// 真实前端验证：无头 Chrome 打开 ComfyUI，加载 RelayVSR 批量超分工作流，
// 断言「导入目录 / 输出目录两行下面各多出一个目录选择按钮」，并且：
//   1) 按钮是 serialize:false 的 widget —— widgets_values 仍是 17 位，老工作流不错位；
//   2) 点按钮 → 走 /bsai/folder-picker → 回填路径；
//   3) 选取消 → 值不变；
//   4) 接口报错 → 值不变（只弹提示）；
//   5) 保存 → 重载后按钮还在、不重复、值不丢。
//
// 用法：node tools/verify_folder_picker.mjs [chromePath] [url]
// 需要本机 ComfyUI 已在 url 上运行（默认 http://127.0.0.1:8185/）。

import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync, readFileSync, existsSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const CHROME = process.argv[2] ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const URL_BASE = process.argv[3] ?? "http://127.0.0.1:8185/";
const PORT = 9334;

const here = path.dirname(fileURLToPath(import.meta.url));
const WORKFLOW = path.join(here, "..", "workflows", "BSAI-RelayVSR批量超分-示例.json");
const SHOT = path.join(here, "..", "_verify_folder_picker.png");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const profile = mkdtempSync(path.join(os.tmpdir(), "bsai-fp-cdp-"));
const chrome = spawn(CHROME, [
    "--headless=new",
    "--disable-gpu",
    "--no-first-run",
    "--no-default-browser-check",
    "--disable-extensions",
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${profile}`,
    "--window-size=1600,1000",
    URL_BASE,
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
        } catch { /* 还没起来 */ }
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
                expression,
                awaitPromise: true,
                returnByValue: true,
                timeout: 180_000,
            });
            if (result.exceptionDetails) {
                throw new Error(result.exceptionDetails.exception?.description
                    ?? JSON.stringify(result.exceptionDetails));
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

const workflow = JSON.parse(readFileSync(WORKFLOW, "utf8"));

const PROBE = `(async () => {
  const wait = (ms) => new Promise((r) => setTimeout(r, ms));
  const t0 = Date.now();
  while (!(window.app && window.app.graph && window.LiteGraph) && Date.now() - t0 < 120000) await wait(400);
  if (!window.app) return { error: "ComfyUI 前端未就绪" };

  // 真实示例工作流（17 位 widgets_values 的老档）
  app.graph.configure(${JSON.stringify(workflow)});
  await wait(1200);

  const node = app.graph._nodes.find((n) => n.type === "BSAI_RelayVSR_BatchUpscale");
  if (!node) return { error: "节点未创建", types: app.graph._nodes.map((n) => n.type) };

  const names = () => node.widgets.map((w) => w.name);
  const idx = (name) => names().indexOf(name);
  const widget = (name) => node.widgets.find((w) => w.name === name || w.name.includes(name));

  const out = {
    widgetCount: node.widgets.length,
    noSerialize: node.widgets.filter((w) => w.serialize === false).map((w) => w.name),
    afterInput: node.widgets[idx("input_folder") + 1]?.name ?? null,
    afterOutput: node.widgets[idx("output_folder") + 1]?.name ?? null,
    slots: node.serialize().widgets_values.length,
    values: { input: widget("input_folder")?.value, output: widget("output_folder")?.value },
    steps: [],
  };

  // 用假的 fetch 顶掉真实弹框，验证「点按钮 → 回填」这条链路
  const realFetch = window.fetch;
  const stub = (payload, status = 200) => {
    window.fetch = async () => ({ ok: status < 400, status, json: async () => payload });
  };

  const click = async (label, payload, status) => {
    stub(payload, status);
    const btn = widget(label);
    if (!btn) return { error: "找不到按钮 " + label };
    btn.callback?.(btn.value, app.canvas, node, [0, 0], {});
    await wait(600);
    window.fetch = realFetch;
    return { input: widget("input_folder")?.value, output: widget("output_folder")?.value };
  };

  out.steps.push({ tag: "pick-input", ...(await click("选择导入目录", { ok: true, path: "D:\\\\素材\\\\077\\\\960-544", backend: "stub" })) });
  out.steps.push({ tag: "pick-output", ...(await click("选择输出目录", { ok: true, path: "D:\\\\素材\\\\077\\\\960-544\\\\1920X1088", backend: "stub" })) });
  out.steps.push({ tag: "cancel", ...(await click("选择输出目录", { ok: false, cancelled: true, path: "" })) });
  out.steps.push({ tag: "error", ...(await click("选择输出目录", { ok: false, error: "boom" }, 500)) });
  await wait(9000); // 等提示条自己消失，截图里只留干净节点

  // 保存 → 重载：按钮还在、不重复、路径不丢、槽位仍是 17
  const saved = app.graph.serialize();
  app.graph.clear();
  app.graph.configure(saved);
  await wait(1200);
  const n2 = app.graph._nodes.find((n) => n.type === "BSAI_RelayVSR_BatchUpscale");
  out.reload = n2 ? {
    widgetCount: n2.widgets.length,
    buttons: n2.widgets.filter((w) => w.serialize === false).map((w) => w.name),
    slots: n2.serialize().widgets_values.length,
    input: n2.widgets.find((w) => w.name === "input_folder")?.value,
    output: n2.widgets.find((w) => w.name === "output_folder")?.value,
  } : { error: "重载后节点丢失" };

  // 拍照：把节点居中按 1:1 画出来，整屏截一张
  const n3 = n2;
  if (n3) {
    app.canvas.ds.scale = 1;
    app.canvas.setDirty(true, true);
    app.canvas.centerOnNode(n3);
    app.canvas.setDirty(true, true);
    app.canvas.draw(true, true);
    await wait(600);
    out.shot = { scale: app.canvas.ds.scale, size: [Math.round(n3.size[0]), Math.round(n3.size[1])] };
  }
  return out;
})()`;

try {
    const cdp = await Cdp.connect(await pageTarget());
    await cdp.send("Runtime.enable");
    await cdp.send("Page.enable");
    for (let i = 0; i < 80; i += 1) {
        const state = await cdp.evaluate("({ready: document.readyState, hasApp: Boolean(window.app && window.app.graph)})");
        if (state?.ready === "complete" && state?.hasApp) break;
        await sleep(1000);
    }
    const result = await cdp.evaluate(PROBE);
    console.log(JSON.stringify(result, null, 2));
    if (result?.error) cleanup(1);

    const fail = (msg) => { throw new Error(msg); };
    if (result.widgetCount !== 19) fail(`widget 数 ${result.widgetCount}，应为 19（17 + 2 按钮）`);
    if (result.slots !== 17) fail(`widgets_values 长度 ${result.slots}，应为 17（按钮不该进槽位）`);
    if (!result.afterInput?.includes("选择导入目录")) fail("input_folder 后面不是导入目录按钮");
    if (!result.afterOutput?.includes("选择输出目录")) fail("output_folder 后面不是输出目录按钮");
    if (!result.noSerialize?.some((n) => n.includes("选择导入目录")) || !result.noSerialize?.some((n) => n.includes("选择输出目录"))) {
        fail("按钮没有标记 serialize:false");
    }
    const step = (tag) => result.steps.find((s) => s.tag === tag);
    if (step("pick-input")?.input !== "D:\\素材\\077\\960-544") fail("点导入目录按钮没有回填路径");
    if (step("pick-output")?.output !== "D:\\素材\\077\\960-544\\1920X1088") fail("点输出目录按钮没有回填路径");
    if (step("cancel")?.output !== "D:\\素材\\077\\960-544\\1920X1088") fail("取消竟然改了值");
    if (step("error")?.output !== "D:\\素材\\077\\960-544\\1920X1088") fail("接口报错竟然改了值");
    if (result.reload?.slots !== 17) fail(`重载后槽位 ${result.reload?.slots}，应为 17`);
    if (result.reload?.buttons?.length !== 2) fail(`重载后按钮 ${result.reload?.buttons?.length} 个，应为 2（不重复）`);
    if (result.reload?.input !== "D:\\素材\\077\\960-544") fail("重载后导入目录丢了");

    if (result.shot) {
        const shot = await cdp.send("Page.captureScreenshot", { format: "png" });
        writeFileSync(SHOT, Buffer.from(shot.data, "base64"));
        console.log(`\n截图: ${SHOT}` + (existsSync(SHOT) ? "" : "（写入失败）"));
    }
    console.log("\nOK: 目录选择按钮前后端链路验证通过");
    cleanup(0);
} catch (error) {
    console.error("FAIL:", error.message);
    cleanup(1);
}