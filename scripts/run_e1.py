#!/usr/bin/env python
"""CLI reproduction of the full E1 pipeline.

Example (Colab T4, ~45-60 min per arch):
    python scripts/run_e1.py --arch resnet18 --epochs 20 --qat-epochs 5
    python scripts/run_e1.py --arch mobilenet_v2 --epochs 20 --qat-epochs 5
    python scripts/run_e1.py --plots-only --archs resnet18 mobilenet_v2

Smoke test on CPU (no download, ~2 min):
    python scripts/run_e1.py --fake-data --epochs 1 --qat-epochs 1 --bench-iters 5
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from e1.pipeline import Config, E1Runner  # noqa: E402
from e1.plots import make_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v2"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--qat-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--qat-batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calib-sizes", type=int, nargs="+", default=[64, 256, 1024, 4096])
    ap.add_argument("--bench-iters", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--fake-data", action="store_true")
    ap.add_argument("--results-dir", default="./results")
    ap.add_argument("--plots-only", action="store_true")
    ap.add_argument("--archs", nargs="+", default=None, help="archs to plot")
    a = ap.parse_args()

    if not a.plots_only:
        cfg = Config(arch=a.arch, epochs=a.epochs, qat_epochs=a.qat_epochs, batch_size=a.batch_size,
                     qat_batch_size=a.qat_batch_size,
                     seed=a.seed, calib_sizes=a.calib_sizes,
                     calib_default=min(1024, max(a.calib_sizes)), bench_iters=a.bench_iters,
                     bench_warmup=max(2, a.bench_iters // 5), num_workers=a.num_workers,
                     fake_data=a.fake_data, results_dir=a.results_dir)
        df = E1Runner(cfg).run_all()
        print(df.to_string(index=False))
    for f in make_all(a.results_dir, a.archs or [a.arch]):
        print("figure:", f)


if __name__ == "__main__":
    main()
