// 把历史示例工作流里 BSAI_H3_Upscale4K 的旧参数位重排成当前 60 位布局。
//
// 用法：node tools/rebuild_legacy_workflows.mjs [chromePath] [url]
// 只改我们自己的节点的 widgets_values 与 size，其它节点原样保留；
// 逐个在真实前端加载单节点校验下拉值，再写回文件。

import { spawn } from "node:child_process";
import { readdirSync, readFileSync, writeFileSync, mkdtempSync, rmSync } from "node:fs";
import { fileURLToPath } from "node:url";
import os from "node:os";
import path from "node:path";

const CHROME = process.argv[2] ?? "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe";
const BASE = (process.argv[3] ?? "http://127.0.0.1:8181").replace(/\/$/, "");
const PORT = 9336;
const PLUGIN = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const WF_DIR = path.join(PLUGIN, "workflows");
const SPEC = JSON.parse(readFileSync(path.join(PLUGIN, "tools", "_node_spec.json"), "utf8"));

// 旧布局（33 位）：只到 sv2_color 为止
const COMMON_TAIL = [
    "tile_size", "tile_pad", "batch_frames", "use_fp16", "use_compile", "temporal_strength",
    "detail_amount", "detail_radius", "softness", "face_restore",
    "face_det_conf", "face_blend", "face_fidelity", "detail_mode", "input_adaptive",
    "face_temporal",
];
const DLSS_VOSR = [
    "dlss_style", "dlss_intensity", "dlss_detail", "dlss_motion",
    "vosr_cfg", "vosr_steps", "vosr_scale", "dlss_chain_scale", "rtx_chain_scale",
    "sv2_steps", "sv2_cfg", "sv2_sampler", "sv2_scheduler", "sv2_color",
];
// era B：auto_prefer 在最前（v2.8.x 之后）
const ERA_B = ["auto_prefer", "model_name", "scale", ...COMMON_TAIL, ...DLSS_VOSR];
// era A：model_name 在最前、auto_prefer 在 face_temporal 之后（v2.7.0）
const ERA_A = [
    "model_name", "scale", ...COMMON_TAIL.slice(0, 16), "auto_prefer", ...DLSS_VOSR,
];

const NORMALIZE = {
    auto_prefer: { "质量优先": "Quality", "速度优先": "Speed", "人像": "Portrait", "动漫": "Anime", "超高清": "UHD" },
    input_adaptive: { "自动": "Auto", "关闭": "Off" },
    face_restore: {
        "小脸增强(CodeFormer)": "Small-Face (CodeFormer)",
        "SmallFace Enhance (CodeFormer)": "Small-Face (CodeFormer)",
        "关闭": "Off",
    },
    model_name: {
        "自动路由 (按内容/输入推荐)": "Auto Route (content-based)",
        "FlashVSR-v1.1 (扩散视频超分)": "FlashVSR-v1.1 (diffusion video SR)",
        "RelayVSR 4倍 (Wan一步超分)": "RelayVSR (one-step Wan VSR)",
        "KandinskySR 2.0 (视频超分)": "KandinskySR 2.0 (auto image/video)",
        "KandinskySR 2.0 (2步视频超分)": "KandinskySR 2.0 (2-step video SR)",
        "KandinskySR 2.0 (图像视频自动)": "KandinskySR 2.0 (auto image/video)",
        "SeedVR2 7B (扩散视频超分)": "SeedVR2 7B (diffusion video SR)",
        "SeedVR2 7B INT8 (ComfyUI原生)": "SeedVR2 7B INT8 (native ComfyUI)",
        "DLSS 5 (NVIDIA 神经渲染超分)": "DLSS 5 (NVIDIA neural SR)",
        "VOSR 2.0 (CVPR2026生成式超分)": "VOSR 2.0 (CVPR2026 generative SR)",
        "VOSR 2.0 + DLSS 5 (双引擎完美档)": "VOSR 2.0 + DLSS 5 (dual-engine)",
        "VOSR 2.0 + RTX (视频推荐两级放大)": "VOSR 2.0 + RTX (recommended 2-stage)",
        "Topaz 星光 2.6 (生成式完美档)": "Topaz Starlight 2.6 (generative)",
        "Topaz Astra (生成式)": "Topaz Astra (generative)",
        "Topaz Wonder 3.5 (生成式)": "Topaz Wonder 3.5 (generative)",
        "NVIDIA RTX VSR - 去噪/去模糊 (VFX)": "NVIDIA RTX VSR - Denoise/Deblur (VFX)",
    },
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const norm = (name, value) => NORMALIZE[name]?.[value] ?? value;

function buildValues(oldValues) {
    const engineIsSecond = typeof oldValues[1] === "string" && !Number.isFinite(oldValues[1]);
    const order = engineIsSecond ? ERA_B : ERA_A;
    const map = {};
    order.forEach((name, i) => {
        if (i < oldValues.length) map[name] = oldValues[i];
    });
    return SPEC.order.map((name) => {
        if (name in map) return norm(name, map[name]);
        return SPEC.fields[name].default;
    });
}

function invalidCombos(values) {
    const bad = [];
    SPEC.order.forEach((name, i) => {
        const field = SPEC.fields[name];
        if (field.type !== "COMBO") return;
        if (!field.options.includes(values[i])) bad.push({ name, value: values[i] });
    });
    return bad;
}

// 已由 v2.13.1 版取代的旧文件保持原样（README 标注为历史参考），不参与重排
const SKIP = new Set(["BSAI-H3-v2.7.0-最佳效果.json"]);

const targets = [];
for (const file of readdirSync(WF_DIR).filter((f) => f.endsWith(".json"))) {
    if (SKIP.has(file)) continue;
    const full = path.join(WF_DIR, file);
    const raw = readFileSync(full, "utf8");
    if (!raw.includes("BSAI_H3_Upscale4K")) continue;
    const graph = JSON.parse(raw);
    for (const node of graph.nodes) {
        if (node.type !== "BSAI_H3_Upscale4K") continue;
        const count = node.widgets_values?.length ?? 0;
        if (count === SPEC.order.length && process.env.BSAI_FORCE_SIZE !== "1") continue;
        targets.push({ file, full, graph, node, count });
    }
}

if (!targets.length) {
    console.log("没有需要重排的示例工作流");
    process.exit(0);
}
console.log(targets.map((t) => `${t.file} (node ${t.node.id}, ${t.count} 位)`).join("\n"));

const profile = mkdtempSync(path.join(os.tmpdir(), "bsai-rebuild-"));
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
    const ready = await cdp.evaluate("Boolean(window.app && window.app.graph && window.app.graph.configure)");
    if (!ready) throw new Error("前端 app 未就绪（可能页面还在加载）");

    const results = [];
    for (const target of targets) {
        const already = (target.node.widgets_values ?? []).length === SPEC.order.length;
        const values = already ? target.node.widgets_values : buildValues(target.node.widgets_values ?? []);
        const bad = invalidCombos(values);
        if (bad.length) throw new Error(`${target.file}: 归一化后仍有非法选项 ${JSON.stringify(bad)}`);

        const probe = await cdp.evaluate(`(async () => {
          const wait = (ms) => new Promise((r) => setTimeout(r, ms));
          try { window.app.graph.clear(); } catch {}
          window.app.graph.configure({
            last_node_id: 1, last_link_id: 0, groups: [], links: [], config: {}, extra: {}, version: 0.4,
            nodes: [{
              id: 1, type: "BSAI_H3_Upscale4K", pos: [80, 120], size: [${target.node.size?.[0] ?? 420}, 600],
              flags: {}, order: 0, mode: 0, inputs: [], outputs: [], properties: {},
              widgets_values: ${JSON.stringify(values)},
            }],
          });
          await wait(1000);
          const node = window.app.graph._nodes[0];
          if (!node) return { error: "节点未创建" };
          if (typeof node.computeSize === "function") {
            const cs = node.computeSize();
            if (cs && cs[1]) node.setSize([node.size[0], cs[1]]);
          }
          const bad = [];
          for (const w of node.widgets) {
            const opts = Array.isArray(w.options?.values) ? w.options.values : null;
            if (opts && !opts.includes(w.value)) bad.push({ name: w.name, value: w.value });
          }
          return {
            bad,
            shown: node.widgets.filter((w) => !w.hidden && !(w.options && w.options.hidden)).length,
            size: [Math.round(node.size[0]), Math.round(node.size[1])],
            engine: node.widgets.find((w) => w.name === "model_name")?.value,
            scale: node.widgets.find((w) => w.name === "scale")?.value,
          };
        })()`);
        if (probe?.error) throw new Error(`${target.file}: ${probe.error}`);
        if (probe.bad.length) throw new Error(`${target.file}: 前端判定非法选项 ${JSON.stringify(probe.bad)}`);

        target.node.widgets_values = values;
        target.node.size = [target.node.size?.[0] ?? probe.size[0], probe.size[1]];
        results.push({ file: target.file, node: target.node.id, engine: probe.engine, scale: probe.scale, rows: probe.shown, size: target.node.size });
    }

    for (const target of targets) {
        writeFileSync(target.full, `${JSON.stringify(target.graph, null, 2)}\n`, "utf8");
    }
    console.log(JSON.stringify(results, null, 2));
    console.log("\nOK: 旧参数位已重排为 60 位");
    cleanup(0);
} catch (error) {
    console.error("FAIL:", error.message);
    cleanup(1);
}
