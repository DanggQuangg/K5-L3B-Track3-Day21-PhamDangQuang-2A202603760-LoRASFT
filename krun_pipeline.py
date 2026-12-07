#!/usr/bin/env python3
"""Run Lab 21 steps sequentially in a single Kaggle KRun job.

Examples:
    krun run krun_pipeline.py --dry-run
    krun run krun_pipeline.py -- --smoke
    krun run krun_pipeline.py                              # 12 dev tasks per contract and 8 export tasks
    krun run krun_pipeline.py -- --compare-limit 0 --export-limit 30
    krun run krun_pipeline.py -- --steps 2 3 4 --r 16 --lr 2e-4
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent


def run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def print_runtime_info() -> bool:
    has_cuda = False
    print(f"Python: {sys.version.split()[0]}", flush=True)
    print(f"Working dir: {ROOT}", flush=True)
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        print(f"PyTorch: {torch.__version__} | CUDA available: {has_cuda}", flush=True)
        if has_cuda:
            print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    except Exception as exc:
        print(f"PyTorch check failed: {exc}", flush=True)
    return has_cuda


def main() -> None:
    started = perf_counter()
    ap = argparse.ArgumentParser(description="KRun pipeline wrapper for Lab 21")
    ap.add_argument("--steps", nargs="+", default=["1", "2", "3", "4"], choices=["1", "2", "3", "4"])
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="run quick smoke pipeline (32 train rows, limit=5 eval)")
    ap.add_argument("--adapter", default="adapters/n21-lora")
    ap.add_argument("--contracts", nargs="+", default=["tool"], choices=["tool", "sql"])
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--target", default="all-linear")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--compare-limit", type=int, help="12 dev tasks per contract by default; 0 uses all tasks")
    ap.add_argument("--many", action="store_true")
    ap.add_argument("--export-limit", type=int, help="8 round-trip tasks per GGUF by default")
    ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
    ap.add_argument("--no-template-kwargs", action="store_true")
    ap.add_argument("--keep-merged", action="store_true", help="keep out/merged HF weights after GGUF export")
    args = ap.parse_args()
    if args.compare_limit is not None and args.compare_limit < 0:
        ap.error("--compare-limit must be nonnegative")
    if args.export_limit is not None and args.export_limit < 1:
        ap.error("--export-limit must be positive")

    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    # Prevent transformers 5.26+ from downloading/calling unpinned Liger Triton kernels on multi-GPU DataParallel
    env.setdefault("USE_HUB_KERNELS", "NO")

    has_cuda = print_runtime_info()
    if has_cuda:
        # Kaggle T4x2 exposes 2 GPUs; 0.6B fits on 1 T4 and DataParallel breaks PEFT/Triton on replica 1
        env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        env.setdefault("N21_GPU_LAYERS", "99")

    smoke_adapter = args.adapter + "-smoke"
    adapter_path = smoke_adapter if args.smoke else args.adapter
    compare_limit = args.compare_limit if args.compare_limit is not None else (5 if args.smoke else 12)
    export_limit = args.export_limit if args.export_limit is not None else (5 if args.smoke else 8)

    if not args.skip_tests:
        run_cmd([sys.executable, "-m", "pytest", "-q", "tests"], env)

    if "1" in args.steps:
        run_cmd([sys.executable, "steps/1_mask_audit.py"], env)
        run_cmd([sys.executable, "steps/1_mask_audit.py", "--mode", "everything"], env)

    if "2" in args.steps:
        cmd = [
            sys.executable, "steps/2_train.py",
            "--contracts", *args.contracts,
            "--r", str(args.r),
            "--alpha", str(args.alpha),
            "--lr", str(args.lr),
            "--epochs", str(args.epochs),
            "--target", args.target,
            "--out", args.adapter,
        ]
        if args.batch is not None:
            cmd += ["--batch", str(args.batch)]
        results = ROOT / "results"
        results.mkdir(exist_ok=True)
        run_cmd([*cmd, "--smoke"], env)
        shutil.copy2(ROOT / smoke_adapter / "train_meta.json", results / "smoke_meta.json")
        if not args.smoke:
            run_cmd(cmd, env)
            shutil.copy2(ROOT / args.adapter / "train_meta.json", results / "train_meta.json")

    if "3" in args.steps:
        trained_contract = args.contracts[0]
        cmd = [
            sys.executable, "steps/3_compare.py",
            "--adapter", adapter_path,
            "--trained", trained_contract,
            "--k", str(args.k),
        ]
        if compare_limit:
            cmd += ["--limit", str(compare_limit)]
        if args.many:
            cmd.append("--many")
        run_cmd(cmd, env)

    if "4" in args.steps:
        trained_contract = args.contracts[0]
        cmd = [
            sys.executable, "steps/4_export.py",
            "--adapter", adapter_path,
            "--contract", trained_contract,
            "--k", str(args.k),
            "--limit", str(export_limit),
            "--quants", *args.quants,
        ]
        if args.no_template_kwargs:
            cmd.append("--no-template-kwargs")
        run_cmd(cmd, env)
        merged_dir = ROOT / "out" / "merged"
        if not args.keep_merged and merged_dir.exists():
            print(f"\nRemoving intermediate merged directory {merged_dir} to keep output size small...", flush=True)
            shutil.rmtree(merged_dir, ignore_errors=True)

    print(f"\nPipeline completed in {(perf_counter() - started) / 60:.1f} minutes.", flush=True)


if __name__ == "__main__":
    main()
