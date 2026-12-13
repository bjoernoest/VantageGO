#!/usr/bin/env python
"""Check that the environment really uses the GPU, including the operations the model depends on.

    python scripts/check_gpu.py                 # login-less quick check; exit code 0 = everything passed
    sbatch --gres=gpu:1 scripts/slurm/check_gpu.sh     # same check inside a GPU job
    python scripts/check_gpu.py --allow-cpu     # run the checks on CPU (to test the script without a GPU)
    python scripts/check_gpu.py --quick         # only whether a GPU is visible (the pipeline's guard)

Checks: CUDA build and visibility, device names and memory, Slurm GPU allocation, a dense matmul speed
comparison, a sparse CSR matmul with autograd, index_add / index_reduce, and the project's own SparseRGCN
layer moved to the GPU.
"""

import argparse
import os
import sys
import time
import warnings

import torch

warnings.filterwarnings("ignore", message=".*(beta|Sparse invariant).*")  # PyTorch's sparse-feature notices

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return ok


def timed(fn, device: torch.device, reps: int = 5) -> float:
    fn()  # warm-up (CUDA context, kernels)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def sparse_mm_and_grad(dense: torch.Tensor, h: torch.Tensor, device: torch.device):
    """Forward value and gradient of ``sum((csr @ h)^2)`` w.r.t. ``h`` on ``device``, returned on the CPU.

    ``h`` is detached first: on the CPU ``h.to(device)`` returns ``h`` itself, so ``requires_grad_`` would
    otherwise switch the caller's tensor to requires-grad and the copy made for the GPU would become a
    non-leaf whose ``.grad`` stays ``None``.
    """
    hh = h.detach().to(device).requires_grad_(True)
    out = torch.sparse.mm(dense.to(device).to_sparse_csr(), hh)
    out.square().sum().backward()
    return out.detach().cpu(), hh.grad.cpu()


def enough_memory(total_bytes: int, min_gb: float) -> bool:
    """Labels are decimal GB and cards report slightly differently (24 GB cards: 22.5-25.8 GiB in total)."""
    return total_bytes >= 0.97 * min_gb * 1e9


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-cpu", action="store_true", help="do not fail because no GPU is present")
    ap.add_argument("--size", type=int, default=4096, help="matrix size of the speed test")
    ap.add_argument(
        "--quick", action="store_true", help="only the visibility checks (used as a guard by the stages)"
    )
    ap.add_argument(
        "--min-mem-gb", type=float, default=0, help="fail unless every visible GPU has this much memory (GB)"
    )
    a = ap.parse_args()

    print(
        f"torch {torch.__version__} | built with CUDA: {torch.version.cuda} | python {sys.version.split()[0]}"
    )
    for k in (
        "CUDA_VISIBLE_DEVICES",
        "SLURM_JOB_ID",
        "SLURM_JOB_GPUS",
        "SLURM_GPUS_ON_NODE",
        "SLURM_STEP_GPUS",
    ):
        print(f"  {k}={os.environ.get(k, '')}")
    avail = torch.cuda.is_available()
    detail = (
        "yes"
        if avail
        else ("no GPU, continuing on the CPU (--allow-cpu)" if a.allow_cpu else "NO GPU visible to torch")
    )
    if not check("torch.cuda.is_available()", avail or a.allow_cpu, detail):
        if torch.version.cuda is None:
            print(
                "  -> this torch build is CPU-only: reinstall with the CUDA wheel index "
                "(TORCH_INDEX in site.env)"
            )
        else:
            print(
                "  -> torch has CUDA support but sees no device: run inside a GPU job (--gres=gpu:1), "
                "check modules/driver"
            )
        return 1
    cpu = torch.device("cpu")
    dev = torch.device("cuda" if avail else "cpu")
    if avail:
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            check(
                f"device {i}",
                True,
                f"{p.name}, {total / 2**30:.1f} GB total, {free / 2**30:.1f} GB free, "
                f"capability {p.major}.{p.minor}",
            )
            if a.min_mem_gb > 0:
                check(f"GPU memory >= {a.min_mem_gb:g} GB (device {i})", enough_memory(total, a.min_mem_gb),
                      f"{total / 1e9:.1f} GB")  # fmt: skip
        has_alloc = bool(os.environ.get("SLURM_JOB_ID"))
        if has_alloc:
            slurm_gpu = os.environ.get("SLURM_JOB_GPUS") or os.environ.get("SLURM_GPUS_ON_NODE")
            check(
                "Slurm GPU allocation",
                bool(slurm_gpu or os.environ.get("CUDA_VISIBLE_DEVICES")),
                "job has a GPU allocation" if slurm_gpu else "no GPU variables in this job (missing --gres?)",
            )

    if a.quick:
        return 0 if all(ok for _, ok, _ in RESULTS) else 1

    # 1. data really lives on the device and a dense matmul is faster than on the CPU
    n = a.size
    x = torch.randn(n, n, device=dev)
    check("tensor is on the device", x.device.type == dev.type, str(x.device))
    t_dev = timed(lambda: x @ x, dev)
    xc = x.cpu()
    t_cpu = timed(lambda: xc @ xc, torch.device("cpu"), reps=2)
    speed = t_cpu / t_dev
    check(
        f"dense matmul {n}x{n}",
        speed > 3 or not avail,
        f"{t_dev * 1e3:.1f} ms on {dev.type} vs {t_cpu * 1e3:.1f} ms on CPU (x{speed:.1f})",
    )
    if avail:
        check(
            "memory is allocated on the GPU",
            torch.cuda.memory_allocated() > 0,
            f"{torch.cuda.memory_allocated() / 2**20:.0f} MB",
        )

    # 2. the sparse operations of the model: CSR @ dense with autograd, index_add, index_reduce (MCM)
    g = torch.Generator().manual_seed(0)
    m, d = 2000, 64
    dense = (torch.rand(m, m, generator=g) < 0.01).float() * torch.rand(m, m, generator=g)
    h = torch.randn(m, d, generator=g)
    res = {name: sparse_mm_and_grad(dense, h, device) for name, device in (("cpu", cpu), ("dev", dev))}
    check(
        "sparse CSR @ dense + autograd",
        torch.allclose(res["cpu"][0], res["dev"][0], atol=1e-4)
        and torch.allclose(res["cpu"][1], res["dev"][1], atol=1e-3),
        f"forward and gradient match the CPU on {dev.type}",
    )
    idx = torch.randint(0, 50, (400,), generator=g)
    src = torch.randn(400, 8, generator=g)
    a_ok = torch.allclose(
        torch.zeros(50, 8).index_add(0, idx, src),
        torch.zeros(50, 8, device=dev).index_add(0, idx.to(dev), src.to(dev)).cpu(),
        atol=1e-4,
    )
    b_ok = torch.allclose(
        src.new_zeros(8, 50).index_reduce(1, idx, src.T.contiguous(), "amax", include_self=False),
        src.new_zeros(8, 50, device=dev)
        .index_reduce(1, idx.to(dev), src.T.contiguous().to(dev), "amax", include_self=False)
        .cpu(),
    )
    check("index_add / index_reduce('amax')", a_ok and b_ok, "match the CPU")

    # 3. the project's own sparse R-GCN layer (sparse CSR buffers must move with .to(device))
    try:
        from gobp.models.encoders import SparseRGCN

        n_nodes, rel = 300, 4
        ei = torch.randint(0, n_nodes, (2, 1500), generator=g)
        et = torch.randint(0, rel, (1500,), generator=g)
        layer = SparseRGCN(32, rel, 2, ei, et, n_nodes).to(dev)
        z = torch.randn(n_nodes, 32, device=dev, requires_grad=True)
        out = layer(z)
        out.sum().backward()
        check(
            "project SparseRGCN on the device",
            out.device.type == dev.type and z.grad is not None and torch.isfinite(out).all().item(),
            f"output on {out.device}",
        )
    except ImportError:
        check("project SparseRGCN on the device", True, "skipped (gobp is not installed in this environment)")

    failed = [n for n, ok, _ in RESULTS if not ok]
    print("\nALL CHECKS PASSED" if not failed else f"\nFAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
