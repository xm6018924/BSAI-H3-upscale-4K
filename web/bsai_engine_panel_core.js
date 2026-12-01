// BSAI H3 upscale 4K — 引擎参数面板规则（纯逻辑，可在 Node 里单测）
//
// 每个引擎只暴露自己真正读取的参数；通用参数（倍率 / 细节 / 柔化 / 自适应 /
// 人脸修复）常驻，人脸细节组与 detail_radius 再按取值二次收敛。
//
// 与 bsai_h3_upscale_4k.py 的 INPUT_TYPES / upscale() 分支一一对应：
//   - tile_size / tile_pad / batch_frames / use_fp16 / use_compile /
//     temporal_strength 只有经典 Real-ESRGAN 路径读取；
//   - sv2_* 只有 SeedVR2 7B INT8 分支读取（fp8 numz 路径不分流这些参数）；
//   - vosr_cfg/vosr_steps 只有纯 VOSR 2.0 读取，串联档各自读 *_chain_scale。

export const NODE_CLASS = "BSAI_H3_Upscale4K";

// 任何档位都显示的通用参数
export const ALWAYS_VISIBLE = [
    "model_name",
    "scale",
    "detail_amount",
    "detail_mode",
    "softness",
    "input_adaptive",
    "face_restore",
];

// face_restore != Off 时才出现
export const FACE_GROUP = [
    "face_det_backend",
    "face_det_conf",
    "face_blend",
    "face_fidelity",
    "face_temporal",
];

// detail_amount > 0 时才出现
export const DETAIL_GROUP = ["detail_radius"];

// 只有经典 Real-ESRGAN 路径读取
export const CLASSIC_GROUP = [
    "tile_size",
    "tile_pad",
    "batch_frames",
    "use_fp16",
    "use_compile",
    "temporal_strength",
];

const KANDINSKY_GROUP = [
    "kand_mode",
    "kand_native",
    "kand_steps",
    "kand_tiles_batch",
    "kand_overlap",
    "kand_use_lu",
    "kand_creativity",
    "kand_kernels",
    "kand_stitch",
    "kand_window",
    "kand_fps",
];

const STEPPE_GROUP = [
    "steppe_model",
    "steppe_temporal",
    "steppe_hff",
    "steppe_guidance",
    "steppe_steps",
    "steppe_seed",
];

const SEEDVR2_GROUP = ["sv2_steps", "sv2_cfg", "sv2_sampler", "sv2_scheduler", "sv2_color"];

const DLSS_GROUP = ["dlss_style", "dlss_intensity", "dlss_detail", "dlss_motion"];

// engine key -> 该引擎专属参数
export const ENGINE_WIDGETS = {
    auto: ["auto_prefer"],
    flashvsr: ["flashvsr_anti_ghost"],
    relayvsr: ["relay_weights", "relay_detail"],
    recavsr: ["recav_color_fix", "recav_kernels", "recav_kv_offload"],
    steppe: STEPPE_GROUP,
    kandinsky: KANDINSKY_GROUP,
    seedvr2: [],
    seedvr2_int8: SEEDVR2_GROUP,
    rtx: [],
    rtx_vfx: ["rtx_vfx_op", "rtx_vfx_level", "rtx_strength"],
    dlss5: DLSS_GROUP,
    vosr2: ["vosr_cfg", "vosr_steps"],
    vosr_dlss: ["vosr_scale", "dlss_chain_scale", ...DLSS_GROUP],
    vosr_rtx: ["vosr_scale", "rtx_chain_scale"],
    topaz: [],
    classic: CLASSIC_GROUP,
};

export const ENGINE_LABELS = {
    auto: "Auto Route",
    flashvsr: "FlashVSR",
    relayvsr: "RelayVSR",
    recavsr: "ReCaVSR 2.0",
    steppe: "Steppe 2x",
    kandinsky: "KandinskySR 2.0",
    seedvr2: "SeedVR2 7B (fp8)",
    seedvr2_int8: "SeedVR2 7B INT8",
    rtx: "NVIDIA RTX VSR",
    rtx_vfx: "NVIDIA RTX VFX",
    dlss5: "DLSS 5",
    vosr2: "VOSR 2.0",
    vosr_dlss: "VOSR + DLSS 5",
    vosr_rtx: "VOSR + RTX",
    topaz: "Topaz",
    classic: "Real-ESRGAN",
};

const ALL_GROUPS = Object.values(ENGINE_WIDGETS).flat();

// 本扩展认识的 widget 全集（其它扩展后挂的 widget 一律不动）
export const KNOWN_WIDGETS = new Set([...ALWAYS_VISIBLE, ...FACE_GROUP, ...DETAIL_GROUP, ...ALL_GROUPS]);

/**
 * 把 model_name 的取值归一成引擎 key（含 v2.9 之前的中文标签）。
 * @param {unknown} name
 * @returns {keyof typeof ENGINE_WIDGETS}
 */
export function engineOf(name) {
    const s = String(name ?? "").toLowerCase();
    if (s.includes("自动路由") || s.includes("auto route")) return "auto";
    if (s.includes("steppe")) return "steppe";
    if (s.includes("flashvsr") || s.includes("扩散视频超分")) return "flashvsr";
    if (s.includes("relayvsr") || s.includes("wan一步")) return "relayvsr";
    if (s.includes("recavsr")) return "recavsr";
    if (s.includes("kandinsky")) return "kandinsky";
    if (s.includes("seedvr2") && s.includes("int8")) return "seedvr2_int8";
    if (s.includes("seedvr2")) return "seedvr2";
    if (s.includes("vfx") || s.includes("去噪/去模糊") || s.includes("去噪") || s.includes("去模糊")) return "rtx_vfx";
    if (s.includes("vosr") && s.includes("dlss")) return "vosr_dlss";
    if (s.includes("vosr") && s.includes("rtx")) return "vosr_rtx";
    if (s.includes("vosr")) return "vosr2";
    if (s.includes("dlss")) return "dlss5";
    if (s.includes("rtx")) return "rtx";
    if (s.includes("topaz") || s.includes("星光")) return "topaz";
    return "classic";
}

/** face_restore 是否开启（兼容旧中文档位） */
export function isFaceOn(value) {
    const v = String(value ?? "").trim();
    return v !== "" && v !== "Off" && v !== "关闭" && v !== "关" && v !== "None";
}

/**
 * 给定引擎，算出应当显示的 widget 名字集合。
 * @param {string} engine
 * @param {{face?: boolean, detail?: boolean}} [state]
 * @returns {Set<string>}
 */
export function visibleWidgets(engine, state = {}) {
    const visible = new Set(ALWAYS_VISIBLE);
    for (const name of ENGINE_WIDGETS[engine] ?? []) visible.add(name);
    if (state.face) for (const name of FACE_GROUP) visible.add(name);
    if (state.detail) for (const name of DETAIL_GROUP) visible.add(name);
    return visible;
}
