import base64, io, json, os, struct, time, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("API_URL", "http://127.0.0.1:5000/v1/chat/completions")
MODEL = os.environ.get("MODEL", "NemoChonk-Nano-95B-A7B-Preview")
OUT_PATH = os.environ.get("BENCH_OUT", "bench_results.json")

def stream_req(messages, max_tokens=512, temperature=0.0, top_p=1.0, tools=None):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    t_first = None
    usage = {}
    content = []
    reasoning = []
    tool_calls = []
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content")
                tc = delta.get("tool_calls")
                if (c or rc or tc) and t_first is None:
                    t_first = time.perf_counter()
                if c:
                    content.append(c)
                if rc:
                    reasoning.append(rc)
                if tc:
                    tool_calls.extend(tc)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    tot_s = max(t_end - t0, 1e-6)
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 3),
        "gen_s": round(gen_s, 3),
        "total_s": round(tot_s, 3),
        "decode_tps": round(ct / gen_s, 2),
        "e2e_tps": round(ct / tot_s, 2),
        "prefill_tps": round(pt / max(ttft, 1e-6), 1),
        "content_head": "".join(content)[:200],
        "reasoning_head": "".join(reasoning)[:150],
        "tool_calls": tool_calls,
    }

results = {}

# Warmup
stream_req([{"role": "user", "content": "Say ok."}], max_tokens=8, temperature=0.0)

# 1. Single-stream decode across 4 domains
prompts = {
    "code_t0": ("Write a complete, clean Python LRU cache implementation using a doubly linked list and hash map, with O(1) get and put and brief docstrings. Skip long thinking.", 0.0, 512),
    "math_t0": ("Solve step by step: find the sum of all positive integers n <= 200 such that n is divisible by 3 or 5 but not both.", 0.0, 512),
    "prose_t1": ("Write a vivid, atmospheric 400-word essay about a lighthouse keeper maintaining a Fresnel lens during a winter storm.", 1.0, 512),
    "struct_t0": ("Generate a valid JSON array of 12 synthetic GPU specifications with fields name, arch, vram_gb, bandwidth_gbs, fp4_tflops, tdp_w. Output raw JSON only.", 0.0, 512),
}
results["decode_x1"] = {}
for k, (p, temp, mt) in prompts.items():
    r = stream_req([{"role": "user", "content": p}], max_tokens=mt, temperature=temp)
    results["decode_x1"][k] = r
    print(f"[x1 {k}] ct={r['completion_tokens']} ttft={r['ttft_s']}s decode={r['decode_tps']} tok/s e2e={r['e2e_tps']} tok/s", flush=True)

# 2. Concurrency x2 and x4 (coding prompts, 256 tok each)
results["concurrency"] = {}
for n in (2, 4):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(
                stream_req,
                [{"role": "user", "content": f"Task #{i}: Write a clean Python implementation of Dijkstra's shortest path algorithm using heapq with type hints."}],
                256, 1.0,
            )
            for i in range(n)
        ]
        outs = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_ct = sum(o["completion_tokens"] for o in outs)
    mean_stream = sum(o["decode_tps"] for o in outs) / len(outs)
    results["concurrency"][f"x{n}"] = {
        "wall_s": round(wall, 2),
        "total_completion_tokens": tot_ct,
        "aggregate_tps": round(tot_ct / wall, 2),
        "per_stream_mean_tps": round(mean_stream, 2),
        "ttfts_s": [o["ttft_s"] for o in outs],
    }
    print(f"[x{n}] agg={tot_ct/wall:.2f} tok/s | per_stream={mean_stream:.2f} tok/s | wall={wall:.2f}s", flush=True)

# 3. Cold uncached prefill (4K, 16K, 32K)
results["prefill_cold"] = {}
base_para = "Quantum error correction relies on redundant encoding of logical qubits into entangled physical registers while syndrome measurements project continuous errors onto discrete Pauli operators without collapsing encoded information. "
for label, repeats in [("4k", 115), ("16k", 460), ("32k", 920)]:
    # Unique nonce per tier to guarantee 0 cached tokens
    nonce = f"UNIQUE-RUN-{int(time.time())}-{label}-"
    text = nonce + "".join(f"[{i}] {base_para}" for i in range(repeats)) + "\nAnswer with one word: READY."
    r = stream_req([{"role": "user", "content": text}], max_tokens=16, temperature=0.0)
    results["prefill_cold"][label] = r
    print(f"[prefill {label}] pt={r['prompt_tokens']} cached={r['cached_tokens']} ttft={r['ttft_s']}s prefill={r['prefill_tps']} tok/s", flush=True)

# 4. Vision check (minimal valid 64x64 solid red PNG)
def make_png_b64(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()

red_b64 = make_png_b64(64, 64, (220, 20, 20))
try:
    vr = stream_req([{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{red_b64}"}},
            {"type": "text", "text": "What single dominant color fills this image? Answer in one word."},
        ],
    }], max_tokens=64, temperature=0.0)
    results["vision"] = vr
    print(f"[vision] ttft={vr['ttft_s']}s decode={vr['decode_tps']} tok/s content={vr['content_head']!r}", flush=True)
except Exception as e:
    results["vision"] = {"error": str(e)}
    print("[vision] ERR:", e, flush=True)

# 5. Tool calling check
tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]
try:
    tr = stream_req(
        [{"role": "user", "content": "Call get_weather for Paris right now."}],
        max_tokens=128, temperature=0.0, tools=tools,
    )
    results["tools"] = tr
    print(f"[tools] ttft={tr['ttft_s']}s tool_calls={tr['tool_calls']}", flush=True)
except Exception as e:
    results["tools"] = {"error": str(e)}
    print("[tools] ERR:", e, flush=True)

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
print(f"SAVED {OUT_PATH}")
