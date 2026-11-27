"""Numba version of ``self_clearance.SelfClearance.gaps_from_frames``: every RR 9.2 pair in ONE kernel launch.

Why here: the self-clearance pairs (174 for DHAV-1W) run every env step. The torch reference groups them
by kind (one batched expression per kind, ~100 small kernels per step); this kernel fuses all of them.
Training is launch-bound (one Python thread issuing tiny kernels), so this is one of the few places in
the reward pipeline where Numba (CUDA) replaces real work.

Same pair table, sampling and formulas as ``self_clearance.py`` (the reference and the fallback):
capsule-capsule segment distance, capsule-box and disk-box signed point-box distance over sampled points
(9 along a capsule axis, 2 x 24 rim points + the centre of a disk), disk-capsule and disk-disk via the
point-disk distance. Inputs are the base-frame centres and unit axes of the capsule / disk rows.

Opt-in: set ``XT_NUMBA=1``. Falls back to the torch code when Numba or its CUDA target is unavailable,
or the kernel fails (printed once). ``self_gaps_cpu`` is the same math compiled with ``numba.njit``
(used by the test on machines without a GPU). Written without Python builtins (max/abs/min/2-argument
range) and with explicit signatures: on a mixed numba + numba-cuda install the CUDA typing of builtins
such as max(a, b) went wrong (HPC job 600703).
"""
from __future__ import annotations

import math
import os

import torch

try:  # optional dependency
    import numba
    _HAVE_NUMBA = True
except Exception:  # noqa: BLE001
    numba = None
    _HAVE_NUMBA = False


def enabled() -> bool:
    return _HAVE_NUMBA and os.environ.get("XT_NUMBA", "0") == "1"


# Every name the functions use (jit, math, ...) is a module-level global of the namespace the source is
# executed in, which is what Numba's CUDA compiler expects (closures over dispatchers are not reliable).
_SRC = r'''
@jit("float64(float64, float64)")
def fmax(x, y):
    return x if x > y else y

@jit("float64(float64, float64)")
def fmin(x, y):
    return x if x < y else y

@jit("float64(float64)")
def fabs(x):
    return x if x >= 0.0 else -x

@jit("float64(float64, float64, float64)")
def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)

@jit("float64(" + ", ".join(["float64"] * 12) + ")")
def seg_seg(p1x, p1y, p1z, d1x, d1y, d1z, p2x, p2y, p2z, d2x, d2y, d2z):
    eps = 1e-12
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

@jit("float64(" + ", ".join(["float64"] * 9) + ")")
def pt_box(px, py, pz, cx, cy, cz, hx, hy, hz):
    dx = fabs(px - cx) - hx
    dy = fabs(py - cy) - hy
    dz = fabs(pz - cz) - hz
    ox = fmax(dx, 0.0)
    oy = fmax(dy, 0.0)
    oz = fmax(dz, 0.0)
    inside = fmin(fmax(fmax(dx, dy), dz), 0.0)
    return math.sqrt(ox * ox + oy * oy + oz * oz) + inside

@jit("float64(" + ", ".join(["float64"] * 11) + ")")
def pt_disk(px, py, pz, cx, cy, cz, nx, ny, nz, R, t):
    vx, vy, vz = px - cx, py - cy, pz - cz
    vn = vx * nx + vy * ny + vz * nz
    wx, wy, wz = vx - vn * nx, vy - vn * ny, vz - vn * nz
    vp = math.sqrt(wx * wx + wy * wy + wz * wz)
    avn = fabs(vn)
    if vp <= R and avn <= t:
        return -fmin(R - vp, t - avn)
    a = fmax(vp - R, 0.0)
    b = fmax(avn - t, 0.0)
    return math.sqrt(a * a + b * b)

@jit("void(float32[:, :, ::1], float32[:, :, ::1], float32[::1], float32[::1], float32[:, ::1], int64[:, ::1], float32[:, ::1], int64)")
def gaps_one(C, A, HALF, RAD, BOX, PAIRS, out, n):
    two_pi = 6.283185307179586
    for k in range(PAIRS.shape[0]):
        kind = PAIRS[k, 0]
        ia = PAIRS[k, 1]
        ib = PAIRS[k, 2]
        g = 0.0
        if kind == 0 or kind == 1:
            # capsule a as a segment
            ha = HALF[ia]
            p1x = C[n, ia, 0] - A[n, ia, 0] * ha
            p1y = C[n, ia, 1] - A[n, ia, 1] * ha
            p1z = C[n, ia, 2] - A[n, ia, 2] * ha
            d1x = 2.0 * A[n, ia, 0] * ha
            d1y = 2.0 * A[n, ia, 1] * ha
            d1z = 2.0 * A[n, ia, 2] * ha
            if kind == 0:
                hb = HALF[ib]
                p2x = C[n, ib, 0] - A[n, ib, 0] * hb
                p2y = C[n, ib, 1] - A[n, ib, 1] * hb
                p2z = C[n, ib, 2] - A[n, ib, 2] * hb
                d2x = 2.0 * A[n, ib, 0] * hb
                d2y = 2.0 * A[n, ib, 1] * hb
                d2z = 2.0 * A[n, ib, 2] * hb
                g = seg_seg(p1x, p1y, p1z, d1x, d1y, d1z, p2x, p2y, p2z, d2x, d2y, d2z) - RAD[ia] - RAD[ib]
            else:
                best = 1e30
                for s in range(NCAP):
                    u = s / (NCAP - 1.0)
                    dd = pt_box(p1x + d1x * u, p1y + d1y * u, p1z + d1z * u,
                                BOX[ib, 0], BOX[ib, 1], BOX[ib, 2], BOX[ib, 3], BOX[ib, 4], BOX[ib, 5])
                    best = fmin(best, dd)
                g = best - RAD[ia]
        elif kind == 3:
            # disk a against capsule b (samples along b)
            hb = HALF[ib]
            p1x = C[n, ib, 0] - A[n, ib, 0] * hb
            p1y = C[n, ib, 1] - A[n, ib, 1] * hb
            p1z = C[n, ib, 2] - A[n, ib, 2] * hb
            d1x = 2.0 * A[n, ib, 0] * hb
            d1y = 2.0 * A[n, ib, 1] * hb
            d1z = 2.0 * A[n, ib, 2] * hb
            best = 1e30
            for s in range(NCAP):
                u = s / (NCAP - 1.0)
                dd = pt_disk(p1x + d1x * u, p1y + d1y * u, p1z + d1z * u,
                             C[n, ia, 0], C[n, ia, 1], C[n, ia, 2], A[n, ia, 0], A[n, ia, 1], A[n, ia, 2],
                             RAD[ia], HALF[ia])
                best = fmin(best, dd)
            g = best - RAD[ib]
        else:
            # disk a sampled (both rims + centre) against box b (kind 2) or disk b (kind 4)
            cx, cy, cz = C[n, ia, 0], C[n, ia, 1], C[n, ia, 2]
            nx, ny, nz = A[n, ia, 0], A[n, ia, 1], A[n, ia, 2]
            R = RAD[ia]
            t = HALF[ia]
            if fabs(nx) < 0.9:
                rx, ry, rz = 1.0, 0.0, 0.0
            else:
                rx, ry, rz = 0.0, 1.0, 0.0
            ux = ny * rz - nz * ry
            uy = nz * rx - nx * rz
            uz = nx * ry - ny * rx
            un = fmax(math.sqrt(ux * ux + uy * uy + uz * uz), 1e-12)
            ux, uy, uz = ux / un, uy / un, uz / un
            vx = ny * uz - nz * uy
            vy = nz * ux - nx * uz
            vz = nx * uy - ny * ux
            best = 1e30
            for j in range(2 * NRIM + 1):
                if j == 2 * NRIM:
                    px, py, pz = cx, cy, cz
                else:
                    th = (j % NRIM) * (two_pi / NRIM)
                    sg = 1.0 if j < NRIM else -1.0
                    ct = math.cos(th)
                    st = math.sin(th)
                    px = cx + R * (ct * ux + st * vx) + sg * t * nx
                    py = cy + R * (ct * uy + st * vy) + sg * t * ny
                    pz = cz + R * (ct * uz + st * vz) + sg * t * nz
                if kind == 2:
                    dd = pt_box(px, py, pz, BOX[ib, 0], BOX[ib, 1], BOX[ib, 2], BOX[ib, 3], BOX[ib, 4], BOX[ib, 5])
                else:
                    dd = pt_disk(px, py, pz, C[n, ib, 0], C[n, ib, 1], C[n, ib, 2],
                                 A[n, ib, 0], A[n, ib, 1], A[n, ib, 2], RAD[ib], HALF[ib])
                best = fmin(best, dd)
            g = best
        out[n, k] = g
'''

_CPU_RUN_SRC = r'''
@numba.njit(parallel=True)
def run(C, A, HALF, RAD, BOX, PAIRS, out):
    for n in numba.prange(C.shape[0]):
        gaps_one(C, A, HALF, RAD, BOX, PAIRS, out, n)
'''

_CUDA_KERNEL_SRC = r'''
@cuda.jit
def kernel(C, A, HALF, RAD, BOX, PAIRS, out):
    n = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    if n < C.shape[0]:
        gaps_one(C, A, HALF, RAD, BOX, PAIRS, out, n)
'''

_cpu_all = None
_cuda_kernel = None
_cuda = None


def _consts() -> dict:
    from xterra_loco.mjlab.tasks.velocity.mdp import self_clearance as sc
    return {"NCAP": int(sc.N_CAP_SAMPLES), "NRIM": int(sc.N_RIM)}


def _get_cpu():
    global _cpu_all
    if _cpu_all is None:
        ns = {"math": math, "numba": numba, "jit": lambda sig: numba.njit(sig), **_consts()}
        exec(compile(_SRC + _CPU_RUN_SRC, "<numba_gaps_cpu>", "exec"), ns)  # noqa: S102
        _cpu_all = ns["run"]
    return _cpu_all


def _get_cuda():
    global _cuda_kernel, _cuda
    if _cuda_kernel is None:
        from numba import cuda
        _cuda = cuda
        ns = {"math": math, "cuda": cuda, "jit": lambda sig: cuda.jit(sig, device=True), **_consts()}
        exec(compile(_SRC + _CUDA_KERNEL_SRC, "<numba_gaps_cuda>", "exec"), ns)  # noqa: S102
        _cuda_kernel = ns["kernel"]
    return _cuda_kernel


def _inputs(sc, c_b: torch.Tensor, a_b: torch.Tensor):
    t = sc.tables(c_b.device, torch.float32)
    C = c_b.detach().float().contiguous()
    A = a_b.detach().float().contiguous()
    return C, A, t["half"].contiguous(), t["rad"].contiguous(), t["boxes"].contiguous(), t["pairs"].contiguous()


def self_gaps_cpu(sc, c_b: torch.Tensor, a_b: torch.Tensor) -> torch.Tensor:
    """(B, P) gaps on the CPU (numba.njit, parallel)."""
    C, A, H, R, BX, PR = (x.cpu() for x in _inputs(sc, c_b, a_b))
    out = torch.empty(C.shape[0], PR.shape[0], dtype=torch.float32)
    _get_cpu()(C.numpy(), A.numpy(), H.numpy(), R.numpy(), BX.numpy(), PR.numpy(), out.numpy())
    return out


def self_gaps_cuda(sc, c_b: torch.Tensor, a_b: torch.Tensor) -> torch.Tensor:
    """(B, P) gaps on the GPU (one CUDA kernel launch on torch's current stream)."""
    kernel = _get_cuda()
    C, A, H, R, BX, PR = _inputs(sc, c_b, a_b)
    out = torch.empty(C.shape[0], PR.shape[0], device=C.device, dtype=torch.float32)
    stream = _cuda.external_stream(torch.cuda.current_stream(C.device).cuda_stream)
    threads = 64
    blocks = (C.shape[0] + threads - 1) // threads
    a = _cuda.as_cuda_array
    kernel[blocks, threads, stream](a(C), a(A), a(H), a(R), a(BX), a(PR), a(out))
    return out


def try_self_gaps(sc, c_b: torch.Tensor, a_b: torch.Tensor):
    """Numba result, or None (the caller then runs the torch reference)."""
    if not enabled():
        return None
    try:
        out = self_gaps_cuda(sc, c_b, a_b) if c_b.is_cuda else self_gaps_cpu(sc, c_b, a_b)
        return out.to(c_b.dtype)
    except Exception as e:  # noqa: BLE001  (never break training: fall back to torch, warn once)
        if not getattr(try_self_gaps, "_warned", False):
            print(f"[numba] self-gap kernel unavailable, using the torch code: {e!r}", flush=True)
            try_self_gaps._warned = True
        return None
