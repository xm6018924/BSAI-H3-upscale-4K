// 端到端跑一遍新版示例工作流：加载 JSON → graphToPrompt → /prompt → 轮询 /history。
//
// 用法：node tools/run_example_workflow.mjs [chromePath] [url]
// 依赖：本机 ComfyUI 已启动（默认 8181），示例图已在 ComfyUI/input/。

import { spawn } from "node:child_process";
import { readFileSync, mkdtempSync, rmSync } from "node:fs";
import { fileURLToPath } from "node:url";
import os from "node:os";
import path from "node:path";

const CHROME = process.argv[2] ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const BASE = (process.argv[3] ?? "http://127.0.0.1:8181").replace(/\/$/, "");
const PORT = 9335;
const PLUGIN = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const WORKFLOW = path.join(PLUGIN, "workflows", "BSAI-H3-v2.13.1-最佳效果.json");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const graph = JSON.parse(readFileSync(WORKFLOW, "utf8"));

const profile = mkdtempSync(path.join(os.tmpdir(), "bsai-run-"));
const chrome = spawn(CHROME, [
    "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
    "--disable-extensions", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
    "--window-size=1600,1000", `${BASE}/`,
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
            const page = list.find((t) => t.type === "page" && t.url.startsWith(BASE));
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
                expression, awaitPromise: true, returnByValue: true, timeout: 120_000,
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

try {
    const cdp = await Cdp.connect(await pageTarget());
    await cdp.send("Runtime.enable");
    for (let i = 0; i < 80; i += 1) {
        const state = await cdp.evaluate("({ready: document.readyState, hasApp: Boolean(window.app && window.app.graph)})");
        if (state?.ready === "complete" && state?.hasApp) break;
        await sleep(1000);
    }

    const queued = await cdp.evaluate(`(async () => {
      const wait = (ms) => new Promise((r) => setTimeout(r, ms));
      try { app.graph.clear(); } catch {}
      app.graph.configure(${JSON.stringify(graph)});
      await wait(1200);
      const { output } = await app.graphToPrompt();
      const node = output["2"];
      const res = await fetch("/prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: output, client_id: "bsai-example-verify" }),
      });
      const data = await res.json();
      return { data, engine: node?.inputs?.model_name, scale: node?.inputs?.scale };
    })()`);

    if (!queued?.data?.prompt_id) throw new Error(`提交失败: ${JSON.stringify(queued)}`);
    console.log(`queued prompt_id=${queued.data.prompt_id} engine=${queued.engine} scale=${queued.scale}`);

    const deadline = Date.now() + 15 * 60_000;
    let entry = null;
    while (Date.now() < deadline) {
        await sleep(5000);
        const history = await (await fetch(`${BASE}/history/${queued.data.prompt_id}`)).json();
        entry = history[queued.data.prompt_id];
        if (entry) break;
        const q = await (await fetch(`${BASE}/queue`)).json();
        const running = q.queue_running?.length ?? 0;
        process.stdout.write(`  ...running=${running}\r`);
    }
    if (!entry) throw new Error("15 分钟内没有拿到执行结果");

    const status = entry.status ?? {};
    const outputs = Object.values(entry.outputs ?? {}).flatMap((o) => [
        ...(o.images ?? []).map((i) => i.filename),
        ...(o.gifs ?? []).map((i) => i.filename),
    ]);
    console.log(JSON.stringify({ status: status.status_str, completed: status.completed, messages: status.messages?.slice?.(-3), outputs }, null, 2));

    if (status.status_str !== "success") throw new Error(`执行状态 ${status.status_str}`);
    if (!outputs.length) throw new Error("执行成功但没有输出文件");
    console.log("\nOK: 示例工作流端到端跑通");
    cleanup(0);
} catch (error) {
    console.error("FAIL:", error.message);
    cleanup(1);
}
