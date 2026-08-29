"""vllm-coder.service lifecycle helpers.

The local Qwen3-Coder vLLM unit holds the 4090. Long pipelines stop it to
free GPU for the embedder, then restart it for LLM calls. systemctl
returns the moment systemd dispatches the unit — but vLLM itself needs
~30-60s to load the 30B AWQ weights before it accepts requests. The
previous swe-build-all run hit 854 cascading `Connection error` failures
because concept extraction fired the first OpenAI call seconds after
`systemctl start` returned. `start_and_wait()` polls `/v1/models` until
it's actually serving.
"""

from __future__ import annotations

import subprocess
import time

import httpx

UNIT = "vllm-coder.service"
BASE_URL = "http://localhost:8000"
READY_TIMEOUT_S = 180   # generous: cold cache + 30B weights can be slow
POLL_INTERVAL_S = 2


def stop() -> None:
    """Stop the coder unit. No-op if already stopped (returns success either way)."""
    subprocess.run(
        ["systemctl", "--user", "stop", UNIT],
        check=False,  # stopping an already-stopped unit returns non-zero on some systemd versions
    )


def _is_ready() -> bool:
    try:
        r = httpx.get(f"{BASE_URL}/v1/models", timeout=3.0)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def start_and_wait(timeout_s: int = READY_TIMEOUT_S) -> None:
    """Start the coder unit and BLOCK until it responds healthy on /v1/models.

    Raises RuntimeError on timeout — failing loud is better than letting
    downstream LLM calls die with Connection error one chunk at a time.
    """
    if _is_ready():
        return  # already up; treat start as idempotent
    subprocess.run(
        ["systemctl", "--user", "start", UNIT],
        check=True,
    )
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if _is_ready():
            elapsed = int(timeout_s - (deadline - time.time()))
            print(f"[coder] ready after ~{elapsed}s")
            return
        time.sleep(POLL_INTERVAL_S)
    raise RuntimeError(
        f"vllm-coder.service did not become ready within {timeout_s}s. "
        f"Check `systemctl --user status {UNIT}` and `journalctl --user -u {UNIT} -n 50`."
    )
