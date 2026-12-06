#!/usr/bin/env python3
"""Hardware check: the packed-S8 GEMV must be bit-exact with the plain one.

S6_K (code 6) decodes as q - 31.5, but the int8 repack can only hold q - 32,
a 0.5/weight bias. Packing S6_K therefore produced wrong logits; the engine
now packs S8_K only. This script proves the property on the rig: the same
prompt must give the same greedy tokens with and without STRATA_Q4_PACK_FORCE=1.

  ./scripts/verify_packed_s8.py                    # TP=2 and layer split
  ./scripts/verify_packed_s8.py --modes tp

Exit 0 = every checked mode agrees (or nothing to check), 1 = a mismatch.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STRATA_SRC = ROOT / "strata-src"
DEFAULT_BINARY = STRATA_SRC / "build-q4lite-sycl-verify" / "strata-q4-lite"
DEFAULT_MODEL_DIR = Path.home() / "data/models/strata/Qwen4-35B-A3B-Strata"
DEFAULT_MODEL = "Qwen4-35B-A3B-Compact.strata"
DEFAULT_PLE = "Qwen4-35B-A3B-PLE-Q4.gguf"
CONTAINER = "fedora-toolbox-45"
ONEAPI_LIBS = "/opt/intel/oneapi/redist/lib:/opt/intel/oneapi/umf/1.2/lib:/opt/intel/oneapi/compiler/2026.2/lib"

MODES = {
    "tp": ["--device", "0", "--tp", "2", "--device2", "1"],
    "split": ["--device", "0", "--split", "20", "--device2", "1"],
}


def build_command(binary: Path, model: Path, ple: Path, mode: str, packed: bool,
                  prompt: str, gen: int, container: str | None) -> list[str]:
    inner = [
        f"source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1;",
        f"export LD_LIBRARY_PATH={ONEAPI_LIBS}:$LD_LIBRARY_PATH;",
        f"cd {model.parent};",
        f"{binary} --model {model.name} --ple-gguf {ple.name}",
        f"--ids {prompt} --gen {gen} --max-tokens {gen} --max-ctx 256",
        *MODES[mode],
    ]
    if packed:
        inner.insert(0, "export STRATA_Q4_PACK_FORCE=1;")
    if container:
        return ["podman", "exec", container, "bash", "-lc", " ".join(inner)]
    return ["bash", "-lc", " ".join(inner)]


def run(cmd: list[str], timeout: int = 900) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def greedy_ids(stdout: str) -> list[int] | None:
    for line in stdout.splitlines():
        if line.startswith("ids:"):
            return [int(t) for t in line.split()[1:]]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=str(DEFAULT_BINARY))
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--ple", default=DEFAULT_PLE)
    ap.add_argument("--modes", default="tp,split")
    ap.add_argument("--prompt", default="1,2,3")
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--container", default=CONTAINER,
                    help="run inside this podman container; empty to run locally")
    args = ap.parse_args()

    binary = Path(args.binary)
    model_dir = Path(args.model_dir)
    model = model_dir / args.model
    ple = model_dir / args.ple
    for path, what in ((binary, "engine binary"), (model, "model"), (ple, "PLE gguf")):
        if not path.exists():
            print(f"SKIP: {what} not found: {path}")
            return 0
    container = args.container or None
    if container and not shutil.which("podman"):
        print("SKIP: podman is not available")
        return 0

    results = []
    failed = False
    for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
        if mode not in MODES:
            print(f"FAIL: unknown mode {mode!r} (known: {', '.join(MODES)})")
            return 2
        tokens = {}
        for packed in (False, True):
            cmd = build_command(binary, model, ple, mode, packed, args.prompt, args.gen, container)
            rc, out, err = run(cmd)
            ids = greedy_ids(out)
            label = "packed" if packed else "plain"
            if rc != 0 or ids is None:
                print(f"FAIL: {mode}/{label} did not produce tokens (rc={rc})")
                print((err or out)[-800:])
                failed = True
                break
            tokens[label] = ids
        if len(tokens) != 2:
            continue
        same = tokens["plain"] == tokens["packed"]
        failed = failed or not same
        results.append({"mode": mode, "plain": tokens["plain"], "packed": tokens["packed"], "match": same})
        print(f"{mode:5s} plain={' '.join(map(str, tokens['plain']))} "
              f"packed={' '.join(map(str, tokens['packed']))} -> {'MATCH' if same else 'MISMATCH'}")

    print(json.dumps({"results": results, "ok": not failed}))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
