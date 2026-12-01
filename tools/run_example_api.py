"""直接按 API 格式提交示例工作流的参数，端到端验证能否跑通。

用法：python tools/run_example_api.py [--server http://127.0.0.1:8181]
读取 workflows/BSAI-H3-v2.13.1-最佳效果.json 的 widgets_values，按
tools/_node_spec.json 的顺序映射成 BSAI_H3_Upscale4K 的 inputs，
与 LoadImage / SaveImage 串成 API prompt 提交并轮询结果。
"""
import argparse
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
PLUGIN = os.path.dirname(HERE)

# 不需要提交的纯前端控件（ComfyUI 不接受这些 key）
SKIP = {"upload"}


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def post(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get(url):
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="http://127.0.0.1:8181")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    base = args.server.rstrip("/")

    spec = load_json(os.path.join(HERE, "_node_spec.json"))
    graph = load_json(os.path.join(PLUGIN, "workflows", "BSAI-H3-v2.13.1-最佳效果.json"))
    node = next(n for n in graph["nodes"] if n["type"] == "BSAI_H3_Upscale4K")
    loader = next(n for n in graph["nodes"] if n["type"] == "LoadImage")
    values = node["widgets_values"]

    if len(values) != len(spec["order"]):
        print(f"FAIL: widgets_values {len(values)} != spec {len(spec['order'])}")
        return 1

    inputs = {name: val for name, val in zip(spec["order"], values) if name not in SKIP}
    inputs["images"] = ["1", 0]

    prompt = {
        "1": {"class_type": "LoadImage", "inputs": {"image": loader["widgets_values"][0]}},
        "2": {"class_type": "BSAI_H3_Upscale4K", "inputs": inputs},
        "3": {
            "class_type": "SaveImage",
            "inputs": {"images": ["2", 0], "filename_prefix": "BSAI-H3-v2131-example-check"},
        },
    }

    print(f"engine={inputs['model_name']} scale={inputs['scale']} detail={inputs['detail_mode']}")
    try:
        queued = post(f"{base}/prompt", {"prompt": prompt, "client_id": "bsai-example-api"})
    except Exception as error:  # noqa: BLE001
        body = getattr(error, "read", lambda: b"")()
        print(f"FAIL: 提交失败 {error} {body[:800]!r}")
        return 1

    prompt_id = queued["prompt_id"]
    print(f"queued prompt_id={prompt_id}")

    started = time.time()
    entry = None
    while time.time() - started < args.timeout:
        time.sleep(5)
        history = get(f"{base}/history/{prompt_id}")
        if prompt_id in history:
            entry = history[prompt_id]
            break
        queue = get(f"{base}/queue")
        print(f"  ...{int(time.time() - started)}s running={len(queue.get('queue_running', []))}", flush=True)

    if entry is None:
        print("FAIL: 超时没有结果")
        return 1

    status = entry.get("status", {})
    outputs = [
        item.get("filename")
        for out in entry.get("outputs", {}).values()
        for item in out.get("images", [])
    ]
    print(json.dumps({"status": status.get("status_str"), "outputs": outputs}, ensure_ascii=False, indent=2))
    if status.get("status_str") != "success" or not outputs:
        print("FAIL: 执行未成功")
        return 1
    print(f"\nOK: 示例工作流跑通，耗时 {round(time.time() - started)}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
