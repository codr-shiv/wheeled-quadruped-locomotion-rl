"""Numba version of ``cg_state._self_gaps``: all 70 capsule gaps per env in ONE kernel launch.

Why here: ``_self_gaps`` runs every env step and builds 70 distances from ~10-20 small torch ops
each, i.e. several hundred separate GPU kernel launches per step. Training is launch-bound (one
Python thread issuing tiny kernels), so fusing them into one launch is the one place in the CG
pipeline where Numba (CUDA) replaces real work. Everything else is PyTorch, which Numba cannot
compile.

Same pair order and formulas as ``_self_gaps`` (seg_seg_dist / point_seg_dist / point_box_dist,
same eps clamps). Opt-in: set ``XT_NUMBA=1``. Falls back to the torch code when Numba or its CUDA
target is unavailable, or the kernel fails (printed once).

``self_gaps_cpu`` is the same math compiled with ``numba.njit`` (used by the test on machines
without a GPU).
"""
from __future__ import annotations

import math
import os

import torch

N_GAPS = 6 * 9 + 4 * 4  # 6 leg pairs x 9 terms + 4 legs x (3 calf points + wheel) vs trunk = 70

try:  # optional dependency
    import numba
    _HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    numba = None
    _HAVE_NUMBA = False


def enabled() -> bool:
    return _HAVE_NUMBA and os.environ.get("XT_NUMBA", "0") == "1"



# The gap math as SOURCE, executed once per target in its own namespace. Every name the functions use
# (jit, math, clamp, seg_seg, ..., cuda) is then an ordinary module-level global of that namespace,
# which is what Numba's CUDA compiler (and its simulator) expect; closures over dispatchers or the
# cuda module are not reliably supported there. Every helper has an explicit signature, so it is
# compiled once up front (float64 maths, float32 arrays) instead of being re-typed at each call site.
# No Python builtins (max/abs) inside: on a mixed numba + numba-cuda install the CUDA typing of
# max(a, b) resolved to a one-argument function (HPC job 600703), so fmax/fabs are spelled out.
_SRC = r'''
@jit("float64(float64, float64)")
def fmax(x, y):
    return x if x > y else y

@jit("float64(float64)")
def fabs(x):
    return x if x >= 0.0 else -x
@jit("float64(float64, float64, float64)")
def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)

@jit("float64(" + ", ".join(["float64"] * 13) + ")")
def seg_seg(p1x, p1y, p1z, q1x, q1y, q1z, p2x, p2y, p2z, q2x, q2y, q2z, eps):
    d1x, d1y, d1z = q1x - p1x, q1y - p1y, q1z - p1z
    d2x, d2y, d2z = q2x - p2x, q2y - p2y, q2z - p2z
    rx, ry, rz = p1x - p2x, p1y - p2y, p1z - p2z
    a = fmax(d1x * d1x + d1y * d1y + d1z * d1z, eps)
    e = fmax(d2x * d2x + d2y * d2y + d2z * d2z, eps)
    f = d2x * rx + d2y * ry + d2z * rz
    c = d1x * rx + d1y * ry + d1z * rz
    b = d1x * d2x + d1y * d2y + d1z * d2z
    den = fmax(a * e - b * b, eps)
    s = clamp((b * f - c * e) / den, 0.0, 1.0)
    t = clamp((b * s + f) / e, 0.0, 1.0)
    s = clamp((b * t - c) / a, 0.0, 1.0)
    dx = (p1x + d1x * s) - (p2x + d2x * t)
    dy = (p1y + d1y * s) - (p2y + d2y * t)
    dz = (p1z + d1z * s) - (p2z + d2z * t)
    return math.sqrt(dx * dx + dy * dy + dz * dz)

@jit("float64(" + ", ".join(["float64"] * 10) + ")")
def pt_seg(px, py, pz, ax, ay, az, bx, by, bz, eps):
    abx, aby, abz = bx - ax, by - ay, bz - az
    den = fmax(abx * abx + aby * aby + abz * abz, eps)
    t = clamp(((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / den, 0.0, 1.0)
    dx = px - (ax + abx * t)
    dy = py - (ay + aby * t)
    dz = pz - (az + abz * t)
    return math.sqrt(dx * dx + dy * dy + dz * dz)

@jit("float64(" + ", ".join(["float64"] * 6) + ")")
def pt_box(px, py, pz, hx, hy, hz):
    dx = fmax(fabs(px) - hx, 0.0)
    dy = fmax(fabs(py) - hy, 0.0)
    dz = fmax(fabs(pz) - hz, 0.0)
    return math.sqrt(dx * dx + dy * dy + dz * dz)

@jit("void(float32[:, :, ::1], float32[:, :, ::1], float32[:, :, ::1], float32[:, ::1], int64, " + ", ".join(["float64"] * 7) + ")")
def gaps_one(T, K, W, out, n, thigh_r, calf_r, wheel_r, hx, hy, hz, eps):
    """All 70 gaps of env n. T, K, W: (B, 4, 3) thigh/knee/wheel points (base frame); out: (B, 70).
    Order identical to cg_state._self_gaps."""
    g = 0
    for i in range(4):
        for j in range(4):
            if j <= i:  # pairs i < j, same order as range(i + 1, 4); one-argument range only
                continue
            tix, tiy, tiz = T[n, i, 0], T[n, i, 1], T[n, i, 2]
            kix, kiy, kiz = K[n, i, 0], K[n, i, 1], K[n, i, 2]
            wix, wiy, wiz = W[n, i, 0], W[n, i, 1], W[n, i, 2]
            tjx, tjy, tjz = T[n, j, 0], T[n, j, 1], T[n, j, 2]
            kjx, kjy, kjz = K[n, j, 0], K[n, j, 1], K[n, j, 2]
            wjx, wjy, wjz = W[n, j, 0], W[n, j, 1], W[n, j, 2]
            out[n, g + 0] = seg_seg(tix, tiy, tiz, kix, kiy, kiz, tjx, tjy, tjz, kjx, kjy, kjz, eps) - 2.0 * thigh_r
            out[n, g + 1] = seg_seg(tix, tiy, tiz, kix, kiy, kiz, kjx, kjy, kjz, wjx, wjy, wjz, eps) - thigh_r - calf_r
            out[n, g + 2] = seg_seg(kix, kiy, kiz, wix, wiy, wiz, tjx, tjy, tjz, kjx, kjy, kjz, eps) - calf_r - thigh_r
            out[n, g + 3] = seg_seg(kix, kiy, kiz, wix, wiy, wiz, kjx, kjy, kjz, wjx, wjy, wjz, eps) - 2.0 * calf_r
            out[n, g + 4] = pt_seg(wix, wiy, wiz, tjx, tjy, tjz, kjx, kjy, kjz, eps) - wheel_r - thigh_r
            out[n, g + 5] = pt_seg(wix, wiy, wiz, kjx, kjy, kjz, wjx, wjy, wjz, eps) - wheel_r - calf_r
            out[n, g + 6] = pt_seg(wjx, wjy, wjz, tix, tiy, tiz, kix, kiy, kiz, eps) - wheel_r - thigh_r
            out[n, g + 7] = pt_seg(wjx, wjy, wjz, kix, kiy, kiz, wix, wiy, wiz, eps) - wheel_r - calf_r
            dx, dy, dz = wix - wjx, wiy - wjy, wiz - wjz
            out[n, g + 8] = math.sqrt(dx * dx + dy * dy + dz * dz) - 2.0 * wheel_r
            g += 9
    for i in range(4):
        kx, ky, kz = K[n, i, 0], K[n, i, 1], K[n, i, 2]
        wx, wy, wz = W[n, i, 0], W[n, i, 1], W[n, i, 2]
        for k in range(3):
            s = 0.5 * k
            out[n, g] = pt_box(kx + s * (wx - kx), ky + s * (wy - ky), kz + s * (wz - kz), hx, hy, hz) - calf_r
            g += 1
        out[n, g] = pt_box(wx, wy, wz, hx, hy, hz) - wheel_r
        g += 1
'''

_CPU_RUN_SRC = r'''
@numba.njit(parallel=True)
def run(T, K, W, out, thigh_r, calf_r, wheel_r, hx, hy, hz, eps):
    for n in numba.prange(T.shape[0]):
        gaps_one(T, K, W, out, n, thigh_r, calf_r, wheel_r, hx, hy, hz, eps)
'''

_CUDA_KERNEL_SRC = r'''
@cuda.jit
def kernel(T, K, W, out, thigh_r, calf_r, wheel_r, hx, hy, hz, eps):
    n = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x  # = cuda.grid(1), without the helper
    if n < T.shape[0]:
        gaps_one(T, K, W, out, n, thigh_r, calf_r, wheel_r, hx, hy, hz, eps)
'''

_cpu_all = None
_cuda_kernel = None
_cuda = None


def _get_cpu():
    global _cpu_all
    if _cpu_all is None:
        ns = {"math": math, "numba": numba, "jit": lambda sig: numba.njit(sig)}
        exec(compile(_SRC + _CPU_RUN_SRC, "<numba_gaps_cpu>", "exec"), ns)  # noqa: S102
        _cpu_all = ns["run"]
    return _cpu_all


def _get_cuda():
    global _cuda_kernel, _cuda
    if _cuda_kernel is None:
        from numba import cuda
        _cuda = cuda
        ns = {"math": math, "cuda": cuda, "jit": lambda sig: cuda.jit(sig, device=True)}
        exec(compile(_SRC + _CUDA_KERNEL_SRC, "<numba_gaps_cuda>", "exec"), ns)  # noqa: S102
        _cuda_kernel = ns["kernel"]
    return _cuda_kernel


def _consts():
    from xterra_loco.mjlab.tasks.velocity.mdp import cg_state as cs
    hx, hy, hz = (float(x) for x in cs.TRUNK_HALF)
    return float(cs.THIGH_R), float(cs.CALF_R), float(cs.WHEEL_R), hx, hy, hz


def self_gaps_cpu(t_b: torch.Tensor, k_b: torch.Tensor, w_b: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    import numpy as np
    tr, cr, wr, hx, hy, hz = _consts()
    T, K, W = (x.detach().contiguous().cpu().numpy() for x in (t_b, k_b, w_b))
    out = np.empty((T.shape[0], N_GAPS), dtype=T.dtype)
    _get_cpu()(T, K, W, out, tr, cr, wr, hx, hy, hz, eps)
    return torch.from_numpy(out)


def self_gaps_cuda(t_b: torch.Tensor, k_b: torch.Tensor, w_b: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    kernel = _get_cuda()
    tr, cr, wr, hx, hy, hz = _consts()
    T, K, W = (x.detach().contiguous() for x in (t_b, k_b, w_b))
    out = torch.empty(T.shape[0], N_GAPS, device=T.device, dtype=T.dtype)
    stream = _cuda.external_stream(torch.cuda.current_stream(T.device).cuda_stream)
    threads = 128
    blocks = (T.shape[0] + threads - 1) // threads
    kernel[blocks, threads, stream](_cuda.as_cuda_array(T), _cuda.as_cuda_array(K), _cuda.as_cuda_array(W),
                                    _cuda.as_cuda_array(out), tr, cr, wr, hx, hy, hz, eps)
    return out


def try_self_gaps(t_b: torch.Tensor, k_b: torch.Tensor, w_b: torch.Tensor):
    """Numba result, or None (the caller then runs the original torch code)."""
    if not enabled():
        return None
    try:
        return self_gaps_cuda(t_b, k_b, w_b) if t_b.is_cuda else self_gaps_cpu(t_b, k_b, w_b)
    except Exception as e:  # noqa: BLE001  (never break training: fall back to torch, warn once)
        if not getattr(try_self_gaps, "_warned", False):
            print(f"[numba] self-gap kernel unavailable, using the torch code: {e!r}", flush=True)
            try_self_gaps._warned = True
        return None
