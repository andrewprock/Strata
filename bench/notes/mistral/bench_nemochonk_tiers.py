#!/usr/bin/env python3
"""Tier PP/TG pass against strata-nemochonk's OpenAI-compatible server.

No /v1/status here — measures from the SSE stream: TTFT for PP,
post-first-token wall for TG. Same fixtures + med-of-4 protocol as bench_strata_tiers.py.
"""
import datetime, json, os, time, uuid
from pathlib import Path
import urllib.request

BASE = os.environ.get("NC_BASE", "http://127.0.0.1:8080")
MODEL = os.environ.get("NC_MODEL", "NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf")
TIERS = [int(t) for t in os.environ.get("TIERS", "16,32,64,128").split(",")]  # fixture sizes in k
NUM_PREDICT = int(os.environ.get("NUM_PREDICT", "345"))
PROMPT_DIR = Path.home() / "git/llm-context-bench/src/llm_context_bench/prompts"
OUT = Path.home() / f"git/llm-benchmark/results/nemochonk_tier_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

def stream_tier(tier):
    text = uuid.uuid4().hex * 3 + "\n\n" + (PROMPT_DIR / f"regular-{tier}k.txt").read_text()
    print(f"[{time.strftime('%H:%M:%S')}] tier {tier}k: prefilling {len(text)} chars ...", flush=True)
    payload = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": NUM_PREDICT, "stream_options": {"include_usage": True},
        "temperature": 0,
        "stream": True,
    }).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", payload,
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = gen_wall = None
    n_gen = 0
    n_streamed = 0
    n_prompt = 0
    cached = None
    finish = None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            if chunk.get("usage"):
                n_prompt = chunk["usage"].get("prompt_tokens", n_prompt)
                if chunk["usage"].get("completion_tokens"):
                    n_gen = chunk["usage"]["completion_tokens"]
                cached = chunk["usage"].get("prompt_tokens_details", {}).get("cached_tokens")
            if chunk.get("choices"):
                c = chunk["choices"][0]
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
                d = c.get("delta", {})
                # NemoChonk is a reasoning model: stream includes reasoning_content
                if d.get("content") is not None or d.get("reasoning_content") is not None:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                        gen_t0 = time.perf_counter()
                    n_streamed += 1
                    gen_wall = time.perf_counter() - gen_t0
    total = time.perf_counter() - t0
    rec = {
        "tier": f"{tier}k", "prompt_chars": len(text),
        "prompt_tokens": n_prompt, "ttft_s": round(ttft, 2) if ttft else None,
        "pp_tps": round(n_prompt / ttft, 1) if ttft and n_prompt else None,
        "gen_tokens": n_gen, "streamed_chunks": n_streamed, "cached_tokens": cached,
        "gen_s": round(gen_wall, 2) if gen_wall else None,
        "tg_tps": round((n_gen - 1) / gen_wall, 1) if gen_wall and n_gen > 1 else None,
        "wall_s": round(total, 1), "finish": finish,
    }
    print(f"[{time.strftime('%H:%M:%S')}] tier {tier}k: PP {rec['pp_tps']} tok/s ({n_prompt} tok in {rec['ttft_s']}s) "
          f"| TG {rec['tg_tps']} tok/s ({n_gen} tok) | wall {rec['wall_s']}s", flush=True)
    return rec

def main():
    runs = {t: [] for t in TIERS}
    for tier in TIERS:
        for _ in range(4):
            runs[tier].append(stream_tier(tier))
    table = {}
    for tier, rs in runs.items():
        pps = sorted(r["pp_tps"] for r in rs if r["pp_tps"])
        tgs = sorted(r["tg_tps"] for r in rs if r["tg_tps"])
        table[tier] = {
            "pp_med": pps[len(pps) // 2] if pps else None,
            "tg_med": tgs[len(tgs) // 2] if tgs else None,
            "tg_runs": [r["tg_tps"] for r in rs],
            "pp_runs": [r["pp_tps"] for r in rs],
        }
    OUT.write_text(json.dumps({"model": MODEL, "protocol": "med-of-4 streaming", "runs": runs, "summary": table}, indent=2))
    print(f"\ntier | PP med | TG med | TG runs")
    for tier, s in table.items():
        print(f"{tier} | {s['pp_med']} | {s['tg_med']} | {s['tg_runs']}")
    print(f"-> {OUT}")

if __name__ == "__main__":
    main()
