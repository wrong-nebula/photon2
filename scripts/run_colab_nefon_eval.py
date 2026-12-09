"""Headless Google Colab benchmark of Nefon (catonooka/nefon, MIT) against its published claims.

Builds Nefon's C++/CUDA server at a pinned commit on a fresh Colab GPU VM, downloads
Qwen4-35B-A3B EXL3 4bpw and the PHOTON v3 / DFly2 adapters (about 31 GB, on the VM only),
checks the adapters' SHA-256 against the model card, and measures, for each configuration
(plain, --dfly2, --photon):
  - decode speed on three short prompts (skip with SKIP_DECODE=1),
  - recall of 30 passkeys asked for at once (MANY_SIZES, in tokens),
  - prompt (prefill) speed and recall of 6 passkeys at each size in SIZES, sent twice to
    measure the warm prefix cache.
Nefon is driven only through its OpenAI-compatible HTTP API; no Nefon code is copied here.
Every "RESULT " line is a JSON record. Results: docs/nefon_comparison.md.

Usage:
    colab --config /tmp/photon2-colab.json run --gpu A100 --timeout 2400 -s nefon-eval \
        scripts/run_colab_nefon_eval.py
    colab --config /tmp/photon2-colab.json run --gpu A100 --timeout 2400 -s nefon-long \
        --env SIZES=256000,512000,1000000 --env MANY_SIZES=32000,128000 \
        --env CONFIGS=plain,photon --env SKIP_DECODE=1 scripts/run_colab_nefon_eval.py
"""

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

SHA = "19af3c85d5f08f947cd199f681b07b8c4fd79408"
REPO = "https://github.com/catonooka/nefon.git"
MODEL_REPO = "catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw"
ADAPTER_REPO = "catonooka/Qwen4-35B-A3B-Heretic-EXL3-4bpw-HyperFold"
ADAPTER_SHA256 = {
    "photon_qwen4_adapter_v3.hfp": "b0f91ecea23b84d13a7dcc63519e43f0f9d56a966d7f0c37b543967aa1b6062f",
    "dfly2_qwen4_130m.hfd": "2c89a51c492b31871f8e534d8ca43f7136f8cb3fc4c06850db4826c129ed8dfc",
}
W = "/content/nefon_eval"
PORT = 8902
BASE = f"http://127.0.0.1:{PORT}"
ARENA_MIB = os.environ.get("ARENA_MIB", "30720")  # the README's 32 GB (RTX 5090) setting
SIZES = [int(s) for s in os.environ.get("SIZES", "16000,32000,64000,128000").split(",")]
MANY_SIZES = [int(x) for x in os.environ.get("MANY_SIZES", "").split(",") if x]
CONFIGS = os.environ.get("CONFIGS", "plain,dfly2,photon").split(",")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def result(kind, **kv):
    print("RESULT " + json.dumps({"kind": kind, **kv}), flush=True)


def sh(cmd, check=True, tail=40, env=None, echo_every=0):
    """Run a shell command, stream every echo_every-th line (0: none), return (rc, last lines)."""
    log(f"$ {cmd}")
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors="replace", env=env)
    last = []
    n = 0
    for line in p.stdout:
        n += 1
        last.append(line.rstrip())
        last = last[-tail:]
        if echo_every and n % echo_every == 0:
            print("   " + line.rstrip()[:200], flush=True)
    rc = p.wait()
    if rc != 0 and check:
        print("\n".join(last), flush=True)
        raise RuntimeError(f"command failed ({rc}): {cmd}")
    return rc, last


def out(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------- 1. machine
log("machine")
gpu = out("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader")
nvcc = out("nvcc --version | tail -2")
mem_gb = int(out("awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo") or 0)
disk = out("df -BG --output=avail /content | tail -1").strip()
nproc = int(out("nproc") or 4)
print(gpu, nvcc, f"RAM {mem_gb} GiB, disk free {disk}, {nproc} CPUs", out("cmake --version | head -1"), sep="\n", flush=True)
result("machine", gpu=gpu, nvcc=nvcc, ram_gib=mem_gb, disk_free=disk, cpus=nproc)

# ---------------------------------------------------------------- 2. model download (background)
os.makedirs(W, exist_ok=True)
dl_state = {"error": None, "done": False}


def download():
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(ADAPTER_REPO, local_dir=f"{W}/adapters")
        snapshot_download(MODEL_REPO, local_dir=f"{W}/model",
                          ignore_patterns=["*.py", "*.md", ".gitattributes"], max_workers=16)
        dl_state["done"] = True
    except Exception as e:  # noqa: BLE001
        dl_state["error"] = repr(e)


t_dl = time.time()
dl_thread = threading.Thread(target=download, daemon=True)
dl_thread.start()

# ---------------------------------------------------------------- 3. toolchain
ARCH = out("nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1").replace(".", "") or "86"
result("arch", cuda_architectures=ARCH)
m = re.search(r"release (\d+)\.(\d+)", nvcc)
cuda_ok = int(ARCH) < 120 or (m is not None and (int(m.group(1)), int(m.group(2))) >= (12, 8))
cuda_compiler = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
if not cuda_ok:
    log("nvcc older than 12.8 (needed for sm_120): installing cuda-toolkit-12-8")
    sh("wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb"
       " -O /tmp/cuda-keyring.deb && dpkg -i /tmp/cuda-keyring.deb && apt-get update -qq"
       " && apt-get install -y -qq cuda-toolkit-12-8 > /tmp/cuda-install.log 2>&1")
    cuda_compiler = "/usr/local/cuda-12.8/bin/nvcc"
sh("apt-get install -y -qq libpcre2-dev pkg-config > /dev/null 2>&1 || (apt-get update -qq && apt-get install -y -qq libpcre2-dev pkg-config)")
cmake_ver = out("cmake --version | head -1")
mv = re.search(r"(\d+)\.(\d+)", cmake_ver)
if mv is None or (int(mv.group(1)), int(mv.group(2))) < (3, 24):
    sh("pip install -q 'cmake>=3.28'")

# ---------------------------------------------------------------- 4. build
sh(f"rm -rf {W}/src && git clone -q {REPO} {W}/src && git -C {W}/src checkout -q {SHA}")
log("source at " + out(f"git -C {W}/src rev-parse HEAD"))
t_b = time.time()
sh(f"cmake -S {W}/src/nefon -B {W}/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES={ARCH}"
   f" -DCMAKE_CUDA_COMPILER={cuda_compiler}")
rc, last = sh(f"cmake --build {W}/build -j{nproc} 2>&1", check=False, tail=80, echo_every=1)
build_s = time.time() - t_b
binary = f"{W}/build/nefon-serve"
result("build", ok=(rc == 0 and os.path.exists(binary)), seconds=round(build_s, 1),
       warnings=sum("warning" in l for l in last))
if rc != 0 or not os.path.exists(binary):
    print("\n".join(last), flush=True)
    raise SystemExit("build failed")

# ---------------------------------------------------------------- 5. downloads finished?
while dl_thread.is_alive():
    log(f"waiting for the download ({out(f'du -sh {W}/model 2>/dev/null | cut -f1')})")
    dl_thread.join(60)
if dl_state["error"]:
    raise SystemExit("download failed: " + dl_state["error"])
result("download", seconds=round(time.time() - t_dl, 1), size=out(f"du -sh {W}/model | cut -f1"))
for name, want in ADAPTER_SHA256.items():
    h = hashlib.sha256(open(f"{W}/adapters/{name}", "rb").read()).hexdigest()
    result("adapter_sha256", file=name, matches_model_card=(h == want))


# ---------------------------------------------------------------- 6. test material
REQUEST_TIMEOUT_S = int(os.environ.get("REQUEST_TIMEOUT_S", "1800"))


def post(path, body, timeout=REQUEST_TIMEOUT_S):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read())


WORDS = ("pump valve relay feeder filter heater sensor bearing seal gasket compressor turbine "
         "panel breaker inverter battery cable conduit manifold nozzle bracket housing").split()
PLACES = ("north hall, east wing, bay 3, bay 7, the annex, the roof deck, the cold store, "
          "the workshop, the boiler room, the pump house, the west yard").split(", ")
VAULTS = ["Amber", "Birch", "Cobalt", "Delta", "Ember", "Fjord"]


def needle_doc(n_chars, seed):
    rng = random.Random(seed)
    keys = {v: str(rng.randint(1_000_000, 9_999_999)) for v in VAULTS}
    lines = [f"Maintenance log {seed}. Entries are in the order they were written."]
    total = len(lines[0]) + 1
    while total < n_chars:
        lines.append(
            f"Entry {rng.randint(10000, 99999)}: the {rng.choice(WORDS)} in {rng.choice(PLACES)} "
            f"read {rng.randint(1, 999)} units at {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}; "
            f"the {rng.choice(WORDS)} was {rng.choice(['checked', 'replaced', 'cleaned', 'logged', 'tightened'])}.")
        total += len(lines[-1]) + 1
    for frac, v in zip([0.05, 0.22, 0.41, 0.59, 0.78, 0.95], VAULTS):
        lines.insert(max(1, int(len(lines) * frac)), f"Note: the passkey for vault {v} is {keys[v]}.")
    q = ("Give the passkey of each vault (" + ", ".join(VAULTS) + "), one per line as 'Name: number'. "
         "Answer from the log only.")
    return "\n".join(lines) + "\n\n" + q, keys


def many_needle_doc(n_chars, seed, n_keys=30):
    rng = random.Random(seed)
    ids = rng.sample(range(100, 1000), n_keys)
    keys = {i: str(rng.randint(1_000_000, 9_999_999)) for i in ids}
    lines = [f"Maintenance log {seed}. Entries are in the order they were written."]
    total = len(lines[0]) + 1
    while total < n_chars:
        lines.append(
            f"Entry {rng.randint(10000, 99999)}: the {rng.choice(WORDS)} in {rng.choice(PLACES)} "
            f"read {rng.randint(1, 999)} units at {rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}; "
            f"the {rng.choice(WORDS)} was {rng.choice(['checked', 'replaced', 'cleaned', 'logged', 'tightened'])}.")
        total += len(lines[-1]) + 1
    n = len(lines)
    for k, i in enumerate(ids):
        lines.insert(max(1, int(n * (k + 0.5) / n_keys)) + k, f"Note: the passkey for locker {i} is {keys[i]}.")
    q = (f"The log contains passkeys for {n_keys} lockers. List every locker and its passkey, "
         "one per line as 'locker N: number', in the order they appear. Answer from the log only.")
    return "\n".join(lines) + "\n\n" + q, keys


DECODE_PROMPTS = {
    "code": "Write a Python implementation of a thread-safe LRU cache with type hints, docstrings and a short usage example.",
    "prose": "Write a 400-word short story about a lighthouse keeper who finds a message in a bottle.",
    "explain": "Explain in detail how TCP congestion control works, covering slow start, congestion avoidance and fast recovery.",
}


def chat(content, max_tokens, temperature=0.0):
    t = time.time()
    r = post("/v1/chat/completions", {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens, "temperature": temperature, "seed": 1, "enable_thinking": False})
    r["_wall_s"] = time.time() - t
    return r


# ---------------------------------------------------------------- 7. configurations
ADAPTERS = {
    "plain": [],
    "dfly2": ["--dfly2", f"{W}/adapters/dfly2_qwen4_130m.hfd"],
    "photon": ["--photon", f"{W}/adapters/photon_qwen4_adapter_v3.hfp"],
}
ring = [] if mem_gb >= 64 else ["--no-prefix-ring"]
chars_per_token = None

for cfg in CONFIGS:
    log(f"===== configuration: {cfg}")
    srv_log = f"{W}/server-{cfg}.log"
    cmd = [binary, "--model", f"{W}/model", "--host", "127.0.0.1", "--port", str(PORT),
           "--vram-arena-mib", ARENA_MIB] + ring + ADAPTERS[cfg]
    log("start: " + " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=open(srv_log, "w"), stderr=subprocess.STDOUT)
    t_start = time.time()
    health = None
    while time.time() - t_start < 1500:
        if proc.poll() is not None:
            break
        try:
            health = get("/health")
            break
        except Exception:  # noqa: BLE001
            time.sleep(10)
            if int(time.time() - t_start) % 60 < 10:
                log(f"waiting for the server ({int(time.time() - t_start)} s)")
    print(open(srv_log).read()[-4000:], flush=True)
    if health is None:
        result("server", config=cfg, ok=False, exit=proc.poll())
        proc.kill()
        continue
    result("server", config=cfg, ok=True, boot_s=round(time.time() - t_start, 1), health=health,
           nvidia_smi_used=out("nvidia-smi --query-gpu=memory.used --format=csv,noheader"))

    try:
        if chars_per_token is None:
            sample, _ = needle_doc(40000, 99)
            try:
                n = post("/v1/messages/count_tokens", {"model": "x", "messages": [{"role": "user", "content": sample}]})
                chars_per_token = len(sample) / max(1, int(n.get("input_tokens", 0)))
            except Exception as e:  # noqa: BLE001
                log(f"count_tokens failed ({e!r}), assuming 3.5 characters per token")
                chars_per_token = 3.5
            log(f"{chars_per_token:.2f} characters per token")

        # decode: one warm-up, then each prompt once
        chat("Say hello.", 16)
        for name, prompt in ({} if os.environ.get("SKIP_DECODE") else DECODE_PROMPTS).items():
            r = chat(prompt, 512)
            tm = r.get("timings", {})
            result("decode", config=cfg, prompt=name, out_tokens=r["usage"]["completion_tokens"],
                   decode_tok_s=round(tm.get("predicted_per_second", 0), 1),
                   avg_accepted=round(tm.get("avg_accepted", 0), 2), spec_steps=tm.get("spec_steps"),
                   text_head=r["choices"][0]["message"].get("content", "")[:160])

        max_ctx = int(health.get("max_context_tokens", 10**9) or 10**9)
        for size in MANY_SIZES:
            doc, keys = many_needle_doc(int(size * chars_per_token), seed=size + 7)
            try:
                r = chat(doc, 700)
            except Exception as e:  # noqa: BLE001
                result("many_needles", config=cfg, size=size, error=repr(e)[:300])
                continue
            tm = r.get("timings", {})
            ans = r["choices"][0]["message"].get("content", "")
            found = sum(1 for i, k in keys.items() if re.search(rf"\b{i}\b[^\n]*{k}", ans))
            values_anywhere = sum(1 for k in keys.values() if k in ans)
            result("many_needles", config=cfg, size=size, keys=len(keys),
                   prompt_tokens=r["usage"]["prompt_tokens"],
                   prefill_ms=round(tm.get("prompt_ms", 0), 1),
                   found_with_right_locker=found, values_anywhere=values_anywhere,
                   answer_lines=ans.count("\n") + 1, answer_head=ans[:200])

        # prefill + needles, cold then the same prompt again (warm prefix)
        for size in SIZES:
            if size + 512 > max_ctx:
                result("needle", config=cfg, size=size, skipped=f"max_context_tokens {max_ctx}")
                continue
            doc, keys = needle_doc(int(size * chars_per_token), seed=size)
            for attempt in ("cold", "warm"):
                try:
                    r = chat(doc, 160)
                except Exception as e:  # noqa: BLE001
                    result("needle", config=cfg, size=size, attempt=attempt, error=repr(e)[:300])
                    break
                tm = r.get("timings", {})
                ans = r["choices"][0]["message"].get("content", "")
                found = [v for v in VAULTS if keys[v] in ans]
                result("needle", config=cfg, size=size, attempt=attempt,
                       prompt_tokens=r["usage"]["prompt_tokens"],
                       prefill_ms=round(tm.get("prompt_ms", 0), 1),
                       prefill_tok_s=round(tm.get("prompt_per_second", 0), 1),
                       prefix_cached_tokens=tm.get("prefix_cached_tokens"),
                       needles_found=len(found), answer=ans[:300])
    finally:
        proc.terminate()
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            proc.kill()
        reqs = [l for l in open(srv_log).read().splitlines() if l.startswith("[Req") or "error" in l.lower()]
        print("\n".join(reqs[-40:]), flush=True)

log("done")
