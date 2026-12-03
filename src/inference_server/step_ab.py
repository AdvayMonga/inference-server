"""Step A/B: decode steps alternate between the engine's own decode plan ("a") and the plan with a region file's
overrides ("b"), each captured as its own CUDA graphs, in blocks of BLOCK steps in the order a b b a. Each decode
graph replay's GPU time is written to a JSON-lines log, one line per step: {"step", "v", "bucket", "rows", "ms"}.

On while STEP_AB_OVERRIDE (the region file) and STEP_AB_LOG (the log) are set."""
from __future__ import annotations

import importlib.util
import os
import sys

import torch

BLOCK = 4                 # consecutive decode steps on one plan
ORDER = "abba"


def enabled() -> bool:
    return bool(os.environ.get("STEP_AB_OVERRIDE") and os.environ.get("STEP_AB_LOG"))


def file_overrides(path: str) -> dict:
    """The OVERRIDES of the region file at `path`."""
    name = "inference_server.models.regions._step_ab"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return {tuple(k): fn for k, fn in getattr(mod, "OVERRIDES", {}).items()}


def variant(step: int) -> str:
    """The plan decode step `step` runs."""
    return ORDER[(step // BLOCK) % len(ORDER)]


class Timer:
    """Records CUDA events around each replay and writes the finished ones without waiting on the GPU."""

    def __init__(self, path: str):
        self.step = 0
        self.pending: list = []
        self.out = open(path, "a", buffering=1)

    def next_variant(self) -> str:
        return variant(self.step)

    def timed(self, v: str, bucket: int, rows: int, replay) -> None:
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        replay()
        end.record()
        self.pending.append((self.step, v, bucket, rows, start, end))
        self.step += 1
        self.drain()

    def drain(self) -> None:
        done = 0
        for step, v, bucket, rows, start, end in self.pending:
            if not end.query():
                break
            self.out.write(f'{{"step": {step}, "v": "{v}", "bucket": {bucket}, "rows": {rows}, '
                           f'"ms": {start.elapsed_time(end):.5f}}}\n')
            done += 1
        del self.pending[:done]
