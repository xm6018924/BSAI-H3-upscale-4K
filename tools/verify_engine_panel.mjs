// 真实前端验证：无头 Chrome 打开 ComfyUI，加载 BSAI_H3_Upscale4K 节点，
// 断言「切引擎只显示该引擎参数、其他自动隐藏、节点高度随之收缩」。
//
// 用法：node tools/verify_engine_panel.mjs [chromePath] [url]
// 需要本机 ComfyUI 已在 url 上运行（默认 http://127.0.0.1:8181/）。

import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";

const CHROME = process.argv[2] ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const URL_BASE = process.argv[3] ?? "http://127.0.0.1:8181/";

const PORT = 9333;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const profile = mkdtempSync(path.join(os.tmpdir(), "bsai-panel-cdp-"));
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
                throw new Error(result.exceptionDetails.exception?.description ?? JSON.stringify(result.exceptionDetails));
            }
            return result.result?.value;
        } catch (error) {
            // 页面导航会销毁执行上下文，等它稳定后重试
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
  while (!(window.app && window.app.graph && window.LiteGraph) && Date.now() - t0 < 120000) await wait(400);
  if (!window.app) return { error: "ComfyUI 前端未就绪" };

  const graph = {
    last_node_id: 1, last_link_id: 0, groups: [], links: [], config: {}, extra: {}, version: 0.4,
    nodes: [{
      id: 1, type: "BSAI_H3_Upscale4K", pos: [80, 120], size: [340, 820], flags: {}, order: 0,
      mode: 0, inputs: [], outputs: [], properties: {},
      widgets_values: ["Quality", "Steppe 2x (Wan2.1 latent generative SR)"],
    }],
  };
  app.graph.configure(graph);
  await wait(900);

  const node = app.graph._nodes.find((n) => n.type === "BSAI_H3_Upscale4K");
  if (!node) return { error: "节点未创建", types: app.graph._nodes.map((n) => n.type) };

  const shown = () => node.widgets
    .filter((w) => !w.hidden && !(w.options && w.options.hidden))
    .map((w) => w.name);
  const snapshot = (tag) => ({ tag, shown: shown(), height: Math.round(node.size[1]) });

  const out = { installed: Boolean(node.__bsaiPanelInstalled), steps: [] };
  out.steps.push(snapshot("steppe"));

  const setEngine = (label) => {
    const w = node.widgets.find((x) => x.name === "model_name");
    w.value = label;
    w.callback?.(w.value, app.canvas, node, null, null);
  };

  setEngine("realesr-general-x4v3.pth");
  await wait(250);
  out.steps.push(snapshot("classic"));

  setEngine("KandinskySR 2.0 (auto image/video)");
  await wait(250);
  out.steps.push(snapshot("kandinsky"));

  setEngine("SeedVR2 7B (diffusion video SR)");
  await wait(250);
  out.steps.push(snapshot("seedvr2"));

  setEngine("Auto Route (content-based)");
  await wait(250);
  out.steps.push(snapshot("auto"));

  setEngine("Steppe 2x (Wan2.1 latent generative SR)");
  await wait(250);
  out.steps.push(snapshot("steppe-again"));

  // 人脸组联动
  const face = node.widgets.find((x) => x.name === "face_restore");
  const before = shown().length;
  face.value = "Small-Face (CodeFormer)";
  face.callback?.(face.value, app.canvas, node, null, null);
  await wait(250);
  out.faceOn = { added: shown().length - before, hasDetBackend: shown().includes("face_det_backend") };
  face.value = "Off";
  face.callback?.(face.value, app.canvas, node, null, null);
  await wait(250);
  out.faceOff = { hasDetBackend: shown().includes("face_det_backend") };

  return out;
})()`;

try {
    const cdp = await Cdp.connect(await pageTarget());
    await cdp.send("Runtime.enable");
    await cdp.send("Page.enable");
    // 等 SPA 导航结束、前端脚本稳定
    for (let i = 0; i < 80; i += 1) {
        const state = await cdp.evaluate("({ready: document.readyState, hasApp: Boolean(window.app && window.app.graph)})");
        if (state?.ready === "complete" && state?.hasApp) break;
        await sleep(1000);
    }
    const result = await cdp.evaluate(PROBE);
    console.log(JSON.stringify(result, null, 2));

    if (result?.error) cleanup(1);
    const byTag = Object.fromEntries((result.steps ?? []).map((s) => [s.tag, s]));
    const expectOnly = (tag, prefix, extra = []) => {
        const bad = byTag[tag].shown.filter((name) => {
            if (extra.includes(name)) return false;
            if (name.startsWith("steppe_")) return prefix !== "steppe_";
            if (name.startsWith("kand_")) return prefix !== "kand_";
            if (name.startsWith("sv2_")) return prefix !== "sv2_";
            return false;
        });
        if (bad.length) throw new Error(`${tag} 仍露出别家参数: ${bad.join(", ")}`);
    };
    expectOnly("steppe", "steppe_");
    expectOnly("kandinsky", "kand_");
    expectOnly("seedvr2", "sv2_");
    if (!byTag.steppe.shown.includes("steppe_model")) throw new Error("steppe 档没有 steppe_model");
    if (byTag.classic.shown.includes("steppe_model")) throw new Error("classic 档仍显示 steppe_model");
    if (!byTag.classic.shown.includes("tile_size")) throw new Error("classic 档没有 tile_size");
    if (byTag.steppe.shown.includes("tile_size")) throw new Error("steppe 档仍显示 tile_size");
    if (!result.installed) throw new Error("扩展未挂载（__bsaiPanelInstalled 为空）");
    if (!result.faceOn.hasDetBackend || result.faceOn.added <= 0) throw new Error("人脸组未联动展开");
    if (result.faceOff.hasDetBackend) throw new Error("人脸组未收起");
    const heights = new Set(result.steps.map((s) => s.height));
    if (heights.size < 2) throw new Error(`切引擎后节点高度没变化: ${[...heights].join(",")}`);

    // 关键回归：隐藏参数后保存 → 重载，值一个都不能丢位
    const ROUNDTRIP = `(async () => {
      const wait = (ms) => new Promise((r) => setTimeout(r, ms));
      const node = app.graph._nodes.find((n) => n.type === "BSAI_H3_Upscale4K");
      if (!node) return { error: "没有可用的节点" };
      const set = (name, value) => {
        const w = node.widgets.find((x) => x.name === name);
        if (!w) return;
        w.value = value;
        w.callback?.(value, app.canvas, node, null, null);
      };
      set("model_name", "Steppe 2x (Wan2.1 latent generative SR)");
      set("scale", 3);
      set("steppe_steps", 2);
      set("steppe_hff", 0.75);
      set("detail_amount", 0.35);
      set("tile_size", 1024);   // 当前被隐藏，重载后必须还在
      set("vosr_steps", 9);     // 同上
      await wait(300);
      const before = Object.fromEntries(node.widgets.map((w) => [w.name, w.value]));
      const saved = app.graph.serialize();
      app.graph.clear();
      app.graph.configure(saved);
      await wait(1200);
      const n2 = app.graph._nodes.find((n) => n.type === "BSAI_H3_Upscale4K");
      if (!n2) return { error: "重载后节点丢失" };
      const after = Object.fromEntries(n2.widgets.map((w) => [w.name, w.value]));
      const diff = Object.keys(before).filter((k) => JSON.stringify(before[k]) !== JSON.stringify(after[k]));
      return {
        diff,
        shown: n2.widgets.filter((w) => !w.hidden && !(w.options && w.options.hidden)).map((w) => w.name),
        slots: n2.widgets_values?.length ?? 0,
        pick: { model: after.model_name, scale: after.scale, tile: after.tile_size, vosr: after.vosr_steps, steps: after.steppe_steps, hff: after.steppe_hff, detail: after.detail_amount },
      };
    })()`;
    const roundtrip = await cdp.evaluate(ROUNDTRIP);
    console.log(JSON.stringify({ roundtrip }, null, 2));
    if (roundtrip?.error) throw new Error(roundtrip.error);
    if (roundtrip.diff.length) throw new Error(`保存→重载后值变了: ${roundtrip.diff.join(", ")}`);
    if (roundtrip.pick.model !== "Steppe 2x (Wan2.1 latent generative SR)") throw new Error("重载后档位丢失");
    if (roundtrip.pick.tile !== 1024) throw new Error("隐藏参数 tile_size 未随工作流保存");
    if (roundtrip.pick.steps !== 2 || roundtrip.pick.hff !== 0.75) throw new Error("steppe 参数未保存");
    if (roundtrip.slots !== 60) throw new Error(`widgets_values 长度 ${roundtrip.slots}，应为 60`);
    if (!roundtrip.shown.includes("steppe_steps") || roundtrip.shown.includes("tile_size")) throw new Error("重载后可见集不对");
    console.log("\nOK: 真实前端面板行为验证通过");
    cleanup(0);
} catch (error) {
    console.error("FAIL:", error.message);
    cleanup(1);
}
