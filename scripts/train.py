#!/usr/bin/env python3
"""Launcher for the CIFAR-10 trainer (CPU + OpenMP, GPU + OpenCL, GPU + CUDA).

Two modes:
  - CLI:         python3 scripts/train.py --backend gpu --epochs 60 --batch 32 --lr 0.032 --decay cosine
  - Interactive: python3 scripts/train.py   (prompts for each setting, Enter = default)

See also the TUI: python3 scripts/train_tui.py
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARIES = {
    "cpu": os.path.join(ROOT, "build", "train_cifar10"),
    "gpu": os.path.join(ROOT, "build", "train_cifar10_gpu"),
    "cuda": os.path.join(ROOT, "build", "train_cifar10_cuda"),
}
BUILD_HINTS = {
    "cpu": "make build/train_cifar10  (or make train-cifar10)",
    "gpu": "make build/train_cifar10_gpu  (or make train-cifar10-gpu)",
    "cuda": "make build/train_cifar10_cuda  (or make train-cifar10-cuda, requires nvcc)",
}


def build_command(backend, epochs, samples, batch, weights, lr, decay, lr_min, threads):
    """Return (cmd, env, note)."""
    env = dict(os.environ)
    # indicators calls setlocale(LC_ALL, ""), so force "C" numeric formatting;
    # otherwise trainers may print decimal commas ("7,378") that break parsing.
    env["LC_NUMERIC"] = "C"
    if "LC_ALL" in env:
        env["LC_ALL"] = "C"

    if backend == "cpu":
        cmd = [BINARIES["cpu"], str(epochs), str(samples)]
        if weights:
            cmd.append(str(weights))
        env["OMP_NUM_THREADS"] = str(threads)
        note = f"CPU (OpenMP, {threads} threads)"
    else:
        cmd = [BINARIES[backend], str(epochs), str(samples), str(batch)]
        if weights:
            cmd.append(str(weights))

        # CUDA trainer prefers CUDA_LR*; OpenCL trainer reads GPU_LR*.
        prefix = "CUDA" if backend == "cuda" else "GPU"
        other = "GPU" if backend == "cuda" else "CUDA"
        env[f"{prefix}_LR"] = f"{lr:.6f}"
        for name in (f"{prefix}_LR_DECAY", f"{other}_LR_DECAY"):
            env.pop(name, None)
        if decay:
            env[f"{prefix}_LR_DECAY"] = decay
        for name in (f"{prefix}_LR_MIN", f"{other}_LR_MIN"):
            env.pop(name, None)
        if decay or lr_min > 0:
            env[f"{prefix}_LR_MIN"] = f"{lr_min:.6f}"

        backend_name = "CUDA" if backend == "cuda" else "OpenCL"
        note = f"GPU ({backend_name}, batch={batch}, lr={lr})"

    return cmd, env, note


def print_summary(backend, epochs, samples, batch, weights, lr, decay, lr_min,
                  threads, cmd, note):
    print()
    print("=" * 64)
    print(f"Backend : {note}")
    print(f"Epochs  : {epochs}")
    print(f"Samples : {samples if samples > 0 else 'all'}")
    if backend in ("gpu", "cuda"):
        print(f"Batch   : {batch}")
        print(f"LR      : {lr}"
              + (f" -> {lr_min} ({decay})" if decay else " (no decay)"))
    else:
        print(f"Threads : {threads}")
    print(f"Weights : {weights or '(not saved)'}")
    print("=" * 64)
    print("Command:", " ".join(cmd))
    print()


def execute(cmd, env, dry_run=False):
    if dry_run:
        print("(--dry-run) not executed.")
        return 0
    if not os.path.isfile(cmd[0]):
        backend = next((name for name, path in BINARIES.items()
                        if path == cmd[0]), "cpu")
        print(f"Binary not found: {cmd[0]}", file=sys.stderr)
        print(f"Build it first: {BUILD_HINTS[backend]}", file=sys.stderr)
        return 1
    return subprocess.call(cmd, cwd=ROOT, env=env)


def run(backend, epochs, samples, batch, weights, lr, decay, lr_min, threads,
        dry_run=False):
    cmd, env, note = build_command(backend, epochs, samples, batch, weights,
                                   lr, decay, lr_min, threads)
    print_summary(backend, epochs, samples, batch, weights, lr, decay, lr_min,
                  threads, cmd, note)
    return execute(cmd, env, dry_run)


def ask(label, default):
    value = input(f"{label} [{default}]: ").strip()
    return value if value != "" else str(default)


def pick_decay(v):
    v = (v or "").strip().lower()
    return v if v in ("linear", "cosine") else None


def interactive(args):
    print("CIFAR-10 training launcher (Enter = default)\n")

    backend = ask("Backend (cpu/gpu/cuda)", "gpu").lower()
    if backend not in ("cpu", "gpu", "cuda"):
        backend = "gpu"

    epochs = int(ask("Number of epochs", "20"))
    samples = int(ask("Samples (0 = all)", "0"))
    batch = int(ask("Batch size (GPU/CUDA only)", "32"))
    weights = ask("Weights output file (empty = do not save)", "").strip() or None

    lr, decay, lr_min = 0.001, None, 0.0
    if backend in ("gpu", "cuda"):
        lr = float(ask("Learning rate", "0.001"))
        decay = pick_decay(ask("LR decay (none/linear/cosine)", "none"))
        lr_min = float(ask("LR min (final)", "0"))
    threads = int(ask("CPU threads", "8"))

    return run(backend, epochs, samples, batch, weights, lr, decay, lr_min,
               threads, args.dry_run)


def main():
    p = argparse.ArgumentParser(description="CIFAR-10 training launcher (CPU/GPU)")
    p.add_argument("--backend", choices=["cpu", "gpu", "cuda"],
                   help="cpu (OpenMP), gpu (OpenCL) or cuda")
    p.add_argument("--epochs", type=int, help="number of epochs")
    p.add_argument("--samples", type=int, help="number of samples (0 = all)")
    p.add_argument("--batch", type=int, help="batch size (GPU/CUDA)")
    p.add_argument("--weights", help="weights output file")
    p.add_argument("--lr", type=float, help="learning rate (GPU/CUDA)")
    p.add_argument("--decay", choices=["none", "linear", "cosine"],
                   help="lr decay (GPU/CUDA)")
    p.add_argument("--lr-min", type=float, help="lr min at final epoch (GPU/CUDA)")
    p.add_argument("--threads", type=int, help="number of CPU threads")
    p.add_argument("--dry-run", action="store_true",
                   help="only print the command, do not run")
    args = p.parse_args()

    if len(sys.argv) == 1:
        return interactive(args)

    backend = args.backend or "gpu"
    epochs = args.epochs if args.epochs is not None else 20
    samples = args.samples if args.samples is not None else 0
    batch = args.batch if args.batch is not None else 32
    weights = args.weights
    lr = args.lr if args.lr is not None else 0.001
    decay = None if args.decay in (None, "none") else args.decay
    lr_min = args.lr_min if args.lr_min is not None else 0.0
    threads = args.threads if args.threads is not None else 8

    return run(backend, epochs, samples, batch, weights, lr, decay, lr_min,
               threads, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
