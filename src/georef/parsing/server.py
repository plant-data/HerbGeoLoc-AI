"""Ensure local `mlx_lm.server` is running with the required `--prompt-cache-size` flag.

Prevents macOS OOM kills (exit 137) on 24 GB unified memory when Stages 2–4 run long
`judge-locality-v1` / `damaged-v1` / `historical-v1` prompts against an uncapped
(default 10-sequence) `mlx_lm.server`.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from georef.parsing import client

DEFAULT_STAGE2_CACHE_SIZE = 3
DEFAULT_PROMPT_CACHE_BYTES = 2147483648  # 2 GiB cap on cached+active KV (protects system prefix)
DEFAULT_PROMPT_CONCURRENCY = 1
DEFAULT_DECODE_CONCURRENCY = 4
DEFAULT_PREFILL_STEP_SIZE = 512
_CACHE_SIZE_RE = re.compile(r"--prompt-cache-size(?:=|\s+)(\d+)")
_CACHE_BYTES_RE = re.compile(r"--prompt-cache-bytes(?:=|\s+)(\d+)")
_PROMPT_CONC_RE = re.compile(r"--prompt-concurrency(?:=|\s+)(\d+)")
_DECODE_CONC_RE = re.compile(r"--decode-concurrency(?:=|\s+)(\d+)")


def parse_cache_size(cmdline: str) -> int | None:
    """Return the integer `--prompt-cache-size` from a process command line, or None if unset."""
    m = _CACHE_SIZE_RE.search(cmdline or "")
    return int(m.group(1)) if m else None


def parse_cache_bytes(cmdline: str) -> int | None:
    """Return the integer `--prompt-cache-bytes` from a process command line, or None if unset."""
    m = _CACHE_BYTES_RE.search(cmdline or "")
    return int(m.group(1)) if m else None


def parse_prompt_concurrency(cmdline: str) -> int | None:
    """Return the integer `--prompt-concurrency` from a process command line, or None if unset."""
    m = _PROMPT_CONC_RE.search(cmdline or "")
    return int(m.group(1)) if m else None


def parse_decode_concurrency(cmdline: str) -> int | None:
    """Return the integer `--decode-concurrency` from a process command line, or None if unset."""
    m = _DECODE_CONC_RE.search(cmdline or "")
    return int(m.group(1)) if m else None


def is_mlx_server(cmdline: str) -> bool:
    """True when `cmdline` belongs to `mlx_lm.server`."""
    return "mlx_lm.server" in (cmdline or "") or "mlx_lm/server.py" in (cmdline or "")


def _listening_pids(port: int) -> list[int]:
    try:
        out = subprocess.check_output(
            ["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    pids: list[int] = []
    for line in out.splitlines():
        line = line.strip()
        if line.isdigit():
            pids.append(int(line))
    return pids


def _cmdline(pid: int) -> str:
    try:
        return subprocess.check_output(
            ["ps", "-o", "command=", "-p", str(pid)],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _find_mlx_binary() -> str:
    found = shutil.which("mlx_lm.server")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "mlx_lm.server"
    if candidate.exists():
        return str(candidate)
    raise FileNotFoundError(
        "mlx_lm.server binary not found on PATH or in ~/.local/bin/mlx_lm.server"
    )


def _stop_pids(pids: list[int], port: int, timeout: float = 10.0) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _listening_pids(port):
            return
        time.sleep(0.25)
    for pid in _listening_pids(port):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    time.sleep(0.5)


def ensure_mlx_server(
    ep: client.Endpoint | None = None,
    *,
    max_prompt_cache_size: int | None = DEFAULT_STAGE2_CACHE_SIZE,
    prompt_cache_bytes: int = DEFAULT_PROMPT_CACHE_BYTES,
    prompt_concurrency: int = DEFAULT_PROMPT_CONCURRENCY,
    decode_concurrency: int = DEFAULT_DECODE_CONCURRENCY,
    log_path: Path | None = None,
    wait_timeout: float = 90.0,
) -> bool:
    """Ensure a local `mlx_lm.server` on `ep.base_url` is up and respects memory & concurrency caps.

    Unified OOM-safe + high-KV-hit defaults for 24 GB Apple Silicon:
      - `--prompt-cache-size 3`, `--prompt-cache-bytes 2 GiB`: `mlx_lm.server` budgets
        `cached + active` KV bytes together (`trim_to(total - active)`). At 1 GiB, 4 Stage 1
        workers (~1.04 GB active) evicted the shared `system` KV entry on most calls; 2 GiB
        keeps `system` pinned at ~100% hit rate while hard-capping total KV memory at 2 GiB.
      - `--prompt-concurrency 1 --prefill-step-size 512`: never prefills two prompts in
        parallel (eliminates the simultaneous-prefill Metal GPU OOM).
      - `--decode-concurrency 4`: batches token decoding across workers safely.
    - Never kills a non-`mlx_lm.server` process (e.g., LM Studio / vLLM).

    Returns True if the server was started or restarted, False if already compliant.
    """
    ep = ep or client.endpoint()
    parsed = urlparse(ep.base_url)
    host = parsed.hostname or "localhost"
    if host not in ("localhost", "127.0.0.1"):
        return False
    port = parsed.port or 8080

    pids = _listening_pids(port)
    if not pids and client.reachable(ep, timeout=3.0):
        print(
            f"[server] Reachable OpenAI-compatible server at {ep.base_url}; "
            "leaving untouched.",
            flush=True,
        )
        return False
    if pids:
        cmds = {pid: _cmdline(pid) for pid in pids}
        mlx_pids = [pid for pid, cmd in cmds.items() if is_mlx_server(cmd)]
        if not mlx_pids:
            # Another OpenAI-compatible server is running (e.g. LM Studio); do not touch it.
            if max_prompt_cache_size is not None:
                print(
                    f"[server] Non-mlx_lm server on port {port}; leaving untouched.",
                    flush=True,
                )
            return False

        cur_sizes = [parse_cache_size(cmds[pid]) for pid in mlx_pids]
        cur_bytes = [parse_cache_bytes(cmds[pid]) for pid in mlx_pids]
        cur_pconc = [parse_prompt_concurrency(cmds[pid]) for pid in mlx_pids]
        cur_dec = [parse_decode_concurrency(cmds[pid]) for pid in mlx_pids]
        cache_ok = max_prompt_cache_size is None or all(
            s is not None and s <= max_prompt_cache_size for s in cur_sizes
        )
        bytes_ok = all(
            b is not None and b == prompt_cache_bytes for b in cur_bytes
        )
        pconc_ok = all(
            p is not None and p <= prompt_concurrency for p in cur_pconc
        )
        conc_ok = all(
            d is not None and d == decode_concurrency for d in cur_dec
        )
        if cache_ok and bytes_ok and pconc_ok and conc_ok:
            if client.reachable(ep, timeout=5.0):
                return False

        print(
            f"[server] Restarting mlx_lm.server on port {port} with "
            f"--prompt-cache-size {max_prompt_cache_size} "
            f"--prompt-cache-bytes {prompt_cache_bytes} "
            f"--prompt-concurrency {prompt_concurrency} "
            f"--decode-concurrency {decode_concurrency} "
            f"(was cache={cur_sizes[0]}, bytes={cur_bytes[0]}, "
            f"pconc={cur_pconc[0]}, decode={cur_dec[0]})...",
            flush=True,
        )
        _stop_pids(mlx_pids, port)

    binary = _find_mlx_binary()
    cmd = [binary, "--model", ep.model, "--port", str(port)]
    if max_prompt_cache_size is not None:
        cmd.extend([
            "--prompt-cache-size", str(max_prompt_cache_size),
            "--prompt-cache-bytes", str(prompt_cache_bytes),
            "--prompt-concurrency", str(prompt_concurrency),
            "--decode-concurrency", str(decode_concurrency),
            "--prefill-step-size", str(DEFAULT_PREFILL_STEP_SIZE),
        ])

    log_file = log_path or (Path(__file__).resolve().parents[3] / ".cache" / "mlx_server.log")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    print(f"[server] Starting: {' '.join(cmd)} (log: {log_file})", flush=True)
    with log_file.open("a", encoding="utf-8") as lf:
        subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    deadline = time.time() + wait_timeout
    while time.time() < deadline:
        if client.reachable(ep, timeout=3.0):
            print(f"[server] mlx_lm.server ready on port {port}.", flush=True)
            return True
        time.sleep(1.0)
    raise RuntimeError(
        f"mlx_lm.server did not become reachable at {ep.base_url} within {wait_timeout:.0f}s "
        f"(check {log_file})"
    )
