#!/usr/bin/env python3
"""P0 CPU RNG check only; no simulator or CUDA device initialization."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import copy
import hashlib
import json
from pathlib import Path
import random
import sys


def run(output):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA unexpectedly initialized; CPU-only test aborted")

    def seed_all(seed):
        random.seed(seed)
        np.random.seed(seed)
        # Seed the CPU generator directly, without seeding CUDA generators.
        torch.random.default_generator.manual_seed(seed)

    def draw():
        return {
            "Python": np.asarray([random.gauss(0., 1.) for _ in range(96)]),
            "NumPy": np.random.normal(size=(32, 3)),
            "PyTorch_CPU": torch.randn(32, 3, device="cpu").numpy().copy(),
        }

    def compare(a, b):
        return {k: dict(exact_match=bool(np.array_equal(a[k], b[k])),
                        max_abs_difference=float(np.max(np.abs(a[k]-b[k]))),
                        expected_sha256=hashlib.sha256(a[k].tobytes()).hexdigest(),
                        actual_sha256=hashlib.sha256(b[k].tobytes()).hexdigest())
                for k in a}

    records = []
    for seed in (42, 123, 2026):
        seed_all(seed)
        reference = draw()
        seed_comparisons = []
        for _ in range(5):
            seed_all(seed)
            seed_comparisons.append(compare(reference, draw()))

        # Save after some random numbers have already been consumed.
        seed_all(seed)
        for _ in range(3):
            draw()
        snapshot = (copy.deepcopy(random.getstate()),
                    copy.deepcopy(np.random.get_state()), torch.get_rng_state().clone())
        expected = [draw() for _ in range(4)]
        restores = []
        for _ in range(5):
            for _ in range(7):
                draw()  # Ensure current RNG positions differ from the snapshot.
            random.setstate(snapshot[0])
            np.random.set_state(copy.deepcopy(snapshot[1]))
            torch.set_rng_state(snapshot[2].clone())
            restores.append([compare(a, draw()) for a in expected])
        records.append(dict(seed=seed, same_seed=seed_comparisons, restored_rng=restores))

    engines = ("Python", "NumPy", "PyTorch_CPU")
    same = {k: all(c[k]["exact_match"] for r in records for c in r["same_seed"])
            for k in engines}
    restored = {k: all(c[k]["exact_match"] for r in records
                       for sequence in r["restored_rng"] for c in sequence)
                for k in engines}
    passed = all(same.values()) and all(restored.values())
    result = dict(status="cpu_rng_pass" if passed else "cpu_rng_fail",
                  scope="Synthetic Gaussian noise, CPU random generators only",
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, torch=torch.__version__),
                  seeds=[42, 123, 2026], repeats=5,
                  same_seed_exact_match=same, restored_rng_exact_match=restored,
                  cuda_initialized=torch.cuda.is_initialized(), gpu_tested=False,
                  simulator_tested=False,
                  limitations=["No actual robot action or simulator disturbance injected",
                               "CUDA generators and simulator internal randomness untested",
                               "CPU RNG pass does not by itself complete P0 or validate snapshot fidelity"],
                  records=records)
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA unexpectedly initialized")
    output.mkdir(parents=True, exist_ok=False)
    path = output/"rng_cpu_summary.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    for k in engines:
        print(f"{k}: 同种子={'PASS' if same[k] else 'FAIL'}；恢复随机数状态={'PASS' if restored[k] else 'FAIL'}")
    print("CUDA初始化: False；未启动仿真")
    print("CPU_RNG_PASS" if passed else "CPU_RNG_FAIL")
    print(f"Saved: {path}")
    print("此结果仅验证CPU随机数/合成噪声，不代表仿真扰动或整个P0已通过。")
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; use a new --output (previous files are preserved)")
    return run(args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
