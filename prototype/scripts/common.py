"""Shared paths and the configuration naming used by the harness and analysis."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "prototype" / "build-release" / "hybrid_upscale"
RESULTS = ROOT / "results"

BASE = dict(mode="offload", inflight=1, output="2560x1440", scale=1.5, shadow=8,
            transfer="hostptr", upscaler="fsr1", fp16=0)
KEYS = list(BASE)


def args_for(c):
    a = []
    for k in KEYS:
        if k == "fp16":
            a += ["--fp16"] if c[k] else []
        else:
            a += [f"--{k}", str(c[k])]
    return a


def name_for(c):
    return "_".join(f"{c[k]}" for k in KEYS)
