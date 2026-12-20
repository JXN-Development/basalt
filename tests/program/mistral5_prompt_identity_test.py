#!/usr/bin/env python3
"""Cold, warm and 8-way burst identical greedy chat requests agree under speculative drafting.

    mistral5_prompt_identity_test.py ENGINE MODEL.basalt [--specs 4] [-- ENGINE/SERVER ARGS...]

Runs the Python server over a real engine with a thinking-budget wrap (a 1571-token prompt, max_tokens 64): the first
request is cold, the second identical request reuses the prompt checkpoint, and eight identical requests run together.
At `--spec 4` the two-pass thinking continuation must give the same content and reasoning hashes on all three paths.
The server runs with every expert on the main card (`--diag-tier-ram 0`), where a placement-dependent prompt threshold
once sent the 33-token continuation suffix through the prompt chunk path on a cold restore and through decode windows on
a warm restore.

Needs a Mistral 5 pack and a GPU; exits 77 when either is missing or the pack is another architecture.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from model_file import ModelFile  # noqa: E402

ALIAS = "nemochonk"
BURST = 8
PROMPT_TOKENS = 1571
COMPLETION_TOKENS = 64
WARM_CACHED = 1570
PROMPT = (
    "Shared context for identity check. "
    + " ".join(f"item {i} value {i * 7919 % 100000}" for i in range(220))
    + "\n\nReply with a numbered list of five facts about this context."
)
PAYLOAD = {
    "model": ALIAS,
    "messages": [{"role": "user", "content": PROMPT}],
    "stream": False,
    "temperature": 0.0,
    "max_tokens": COMPLETION_TOKENS,
}


def gpu_available() -> bool:
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and bool(r.stdout.strip())


def model_arch(path: str) -> str | None:
    try:
        meta = json.loads(ModelFile(path, versions=(1, 2, 3)).read("meta"))
    except (OSError, ValueError, KeyError):
        return None
    return (meta.get("gguf_kv") or {}).get("general.architecture")


class Server:
    def __init__(self, engine: str, model: str, spec: int, extra: list[str], log_path: Path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.log_path = log_path
        self.log = open(log_path, "w")
        cmd = [
            sys.executable, "-m", "serve.server",
            "--engine-bin", engine, "--model", model, "--host", "127.0.0.1", "--port", str(self.port),
            "--alias", ALIAS, "--checkpoint-pool-mib", "4096", "--diag-tier-ram", "0", "--kv", "nvfp4",
            "--max-context", "4096", "--max-running", "16", "--spec", str(spec), "--vram-reserve-mib", "512",
            *extra,
        ]
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=self.log, stderr=subprocess.STDOUT,
                                     **({"start_new_session": True} if os.name == "posix" else {}))

    def wait_ready(self, timeout: int = 1200) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early; log {self.log_path}")
            try:
                urllib.request.urlopen(self.base + "/v1/models", timeout=3).read()
                return
            except (OSError, urllib.error.URLError):
                time.sleep(2)
        raise RuntimeError(f"server not ready in {timeout}s; log {self.log_path}")

    def request(self) -> dict:
        req = urllib.request.Request(self.base + "/v1/chat/completions", json.dumps(PAYLOAD).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                d = json.load(r)
        except (OSError, ValueError, urllib.error.URLError) as e:
            return {"error": str(e)}
        msg = d["choices"][0]["message"]
        usage = d.get("usage") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        return {
            "content": content,
            "reasoning": reasoning,
            "content_sha": hashlib.sha256(content.encode()).hexdigest()[:16],
            "reasoning_sha": hashlib.sha256(reasoning.encode()).hexdigest()[:16],
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
            "finish": d["choices"][0].get("finish_reason"),
        }

    def stop(self) -> None:
        try:
            if self.proc.poll() is None:
                posix = os.name == "posix"
                if posix:
                    os.killpg(self.proc.pid, signal.SIGINT)
                else:
                    self.proc.terminate()
                try:
                    self.proc.wait(120)
                except subprocess.TimeoutExpired:
                    if posix:
                        os.killpg(self.proc.pid, signal.SIGKILL)
                    else:
                        self.proc.kill()
                    self.proc.wait(30)
        finally:
            self.log.close()


def burst_requests(srv: Server, n: int) -> list[dict]:
    barrier = threading.Barrier(n)

    def one() -> dict:
        barrier.wait()
        return srv.request()

    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda _: one(), range(n)))


def check_path_spec(engine: str, model: str, spec: int, extra: list[str], tmp: Path) -> int:
    srv = Server(engine, model, spec, extra, tmp / f"spec{spec}.log")
    try:
        srv.wait_ready()
        cold = srv.request()
        if "error" in cold:
            print(f"FAIL spec {spec}: cold request failed: {cold['error']}")
            return 2
        warm = srv.request()
        if "error" in warm:
            print(f"FAIL spec {spec}: warm request failed: {warm['error']}")
            return 2
        burst = burst_requests(srv, BURST)
    except RuntimeError as e:
        print(f"FAIL spec {spec}: {e}")
        tail = srv.log_path.read_text(errors="replace").splitlines()[-20:]
        print("\n".join(tail), file=sys.stderr)
        return 2
    finally:
        srv.stop()

    failures = 0
    for label, r in (("cold", cold), ("warm", warm), *(("burst", b) for b in burst)):
        if "error" in r:
            print(f"FAIL spec {spec}: {label} request failed: {r['error']}")
            failures += 1
            continue
        print(f"spec {spec} {label:5}: content {r['content_sha']} reasoning {r['reasoning_sha']} "
              f"prompt {r['prompt_tokens']} completion {r['completion_tokens']} cached {r['cached_tokens']} "
              f"finish {r['finish']}", flush=True)
        if r["prompt_tokens"] != PROMPT_TOKENS or r["completion_tokens"] != COMPLETION_TOKENS:
            print(f"FAIL spec {spec}: the thinking-wrap scenario did not run (expected prompt {PROMPT_TOKENS}, "
                  f"completion {COMPLETION_TOKENS})")
            failures += 1
    if failures:
        return 1
    if warm["cached_tokens"] != WARM_CACHED:
        print(f"FAIL spec {spec}: the second request reused {warm['cached_tokens']} prompt tokens, expected {WARM_CACHED}")
        failures += 1
    for label, r in (("warm", warm), *(("burst", b) for b in burst)):
        if r["content_sha"] != cold["content_sha"] or r["reasoning_sha"] != cold["reasoning_sha"]:
            print(f"FAIL spec {spec}: {label} content/reasoning differs from cold "
                  f"(cold {cold['content_sha']}/{cold['reasoning_sha']}, "
                  f"{label} {r['content_sha']}/{r['reasoning_sha']})")
            failures += 1
    if failures:
        print(f"spec {spec}: FAIL ({failures} checks)")
        return 1
    print(f"spec {spec}: cold, warm (cached {warm['cached_tokens']}) and {BURST}-way burst identical: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("--specs", default="4", help="comma-separated --spec values to run (default 4)")
    args, extra = ap.parse_known_args()
    if extra and extra[0] == "--":
        extra = extra[1:]
    if not args.model or not Path(args.model).is_file():
        print("mistral5_prompt_identity_test: skip: no Mistral 5 model pack")
        return 77
    arch = model_arch(args.model)
    if arch != "mistral5":
        print(f"mistral5_prompt_identity_test: skip: model architecture {arch!r} is not mistral5")
        return 77
    if not gpu_available():
        print("mistral5_prompt_identity_test: skip: no GPU")
        return 77
    specs = [int(x) for x in args.specs.split(",") if x.strip()]
    if not specs or min(specs) < 2:
        ap.error("--specs must name speculative window sizes greater than 1")
    with tempfile.TemporaryDirectory(prefix="basalt_mistral5_prompt_identity_") as tmp:
        for spec in specs:
            code = check_path_spec(str(Path(args.engine).resolve()), str(Path(args.model).resolve()), spec, extra, Path(tmp))
            if code == 2:
                return 2
            if code:
                return 1
    print("mistral5_prompt_identity_test: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
