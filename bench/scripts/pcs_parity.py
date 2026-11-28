"""Full-text bit-exactness check for STRATA_ROUTE_WINDOW_NATIVE: boot each arm once on :8090, dump full greedy outputs."""
import json, os, subprocess, sys, time, urllib.request, tempfile
from pathlib import Path

ROOT = Path("/home/drewster/git/Strata/terminal")
BASE = json.loads(Path("/tmp/route-window-base.json").read_text())
PROMPTS = [
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "List ten practical tips for learning a new language as an adult, one sentence each.",
    "Explain in three paragraphs how a car battery works.",
    "Describe in detail the steps of making sourdough bread from a starter.",
]

def post(prompt, max_tokens=256):
    req = urllib.request.Request(
        "http://127.0.0.1:8090/v1/chat/completions",
        data=json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                         "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())

def boot(env_extra):
    cfg = dict(BASE); cfg["port"] = 8090
    p = Path(tempfile.gettempdir()) / "rw_parity.json"
    p.write_text(json.dumps(cfg, indent=1))
    env = dict(os.environ, **env_extra)
    proc = subprocess.Popen([sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "strata",
                             "--config", str(p), "--port", "8090"], cwd=str(ROOT), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < 1800:
        if proc.poll() is not None:
            raise RuntimeError("server exited")
        try:
            urllib.request.urlopen("http://127.0.0.1:8090/v1/models", timeout=5)
            break
        except Exception:
            pass
        time.sleep(3)
    return proc

out = {}
for arm, extra in (("A", {}), ("N", {"STRATA_NO_PCIE_STAGING": "1"})):
    proc = boot(extra)
    try:
        texts = []
        for p in PROMPTS:
            r = post(p)
            texts.append(r["choices"][0]["message"]["content"])
            print(f"{arm}: n={r['usage']['completion_tokens']}", flush=True)
        out[arm] = texts
    finally:
        proc.terminate()
        try: proc.wait(60)
        except subprocess.TimeoutExpired: proc.kill()
        time.sleep(5)

Path("/tmp/pcs_parity.json.txt").write_text(json.dumps(out, indent=1))
a, n = out["A"], out["N"]
ok = all(x == y for x, y in zip(a, n))
print("PARITY:", "IDENTICAL" if ok else "DIFFER")
if not ok:
    for i, (x, y) in enumerate(zip(a, n)):
        if x != y:
            k = next(j for j, (p, q) in enumerate(zip(x, y)) if p != q)
            print(f"prompt {i}: first diff at char {k}\n  A: {x[max(0,k-40):k+40]!r}\n  N: {y[max(0,k-40):k+40]!r}")
sys.exit(0 if ok else 1)
