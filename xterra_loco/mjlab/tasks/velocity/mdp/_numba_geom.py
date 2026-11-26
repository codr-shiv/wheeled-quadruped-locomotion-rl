"""Numba version of the per-step geometry in ``cg_state.cg_state``: ONE kernel launch per env step.

Replaces (per env, no gradients involved) what ``cg_state._geom_torch`` computes with roughly
150-250 small torch ops:
  * wheel / knee / thigh / wheel-contact points and the CG into the base frame (quat_apply_inverse);
  * wheel forces split into normal / heading / side components (instantaneous and substep-mean);
  * CG projection perpendicular to gravity; support-quadrilateral margin;
  * knee height above the hip-pitch joint; the six wheel-pair distances.

Same formulas and order as ``_geom_torch`` (the reference and fallback). Opt-in with ``XT_NUMBA=1``
(the same switch as ``_numba_gaps``). Written without Python builtins (max/abs/min/2-argument range)
and with explicit signatures: on a mixed numba + numba-cuda install the CUDA typing of builtins such
as max(a, b) went wrong (HPC job 600703).
"""
from __future__ import annotations

import math

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import _numba_gaps

F8 = "float64"
A3 = "float32[:, :, ::1]"   # (B, K, 3)
A2 = "float32[:, ::1]"      # (B, K)
A1 = "float32[::1]"         # (B,)

_SRC = r'''
@jit("float64(float64, float64)")
def fmax(x, y):
    return x if x > y else y

@jit("void(float64, float64, float64, float64, float64, float64, float64, ''' + A3 + r''', int64, int64)")
def rot_inv_into(qw, qx, qy, qz, vx, vy, vz, O, n, i):
    # mjlab quat_apply_inverse: t = 2 (xyz x v); v - w t + xyz x t
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    O[n, i, 0] = vx - qw * tx + (qy * tz - qz * ty)
    O[n, i, 1] = vy - qw * ty + (qz * tx - qx * tz)
    O[n, i, 2] = vz - qw * tz + (qx * ty - qy * tx)

@jit("float64(float64, float64, float64, float64, float64, float64)")
def edge_d(ax, ay, bx, by, px, py):
    ex = bx - ax
    ey = by - ay
    cross = ex * (py - ay) - ey * (px - ax)
    return -cross / fmax(math.sqrt(ex * ex + ey * ey), 1e-6)

@jit("void(''' + ", ".join([A2, A2, A2, A2, A3, A3, A3, A3, A3, "int64", "float64",
                            A3, A3, A3, A3, A3, A3, A2, A2, A2, A2, A2, A2, A2, A2, A1, "int64"]) + r''')")
def geom_one(Q, P, UP, CG, W, K, T, F, FM, has_fm, wheel_r,
             CGB, CGP, WB, KB, TB, CB, FN, FH, FS, FNL, FHL, FSL, KNEE, PAIR, SUP, n):
    qw, qx, qy, qz = Q[n, 0], Q[n, 1], Q[n, 2], Q[n, 3]
    px, py, pz = P[n, 0], P[n, 1], P[n, 2]
    ux, uy, uz = UP[n, 0], UP[n, 1], UP[n, 2]
    # CG in the base frame, and its projection perpendicular to gravity
    rot_inv_into(qw, qx, qy, qz, CG[n, 0] - px, CG[n, 1] - py, CG[n, 2] - pz, CGB, n, 0)
    cx, cy, cz = CGB[n, 0, 0], CGB[n, 0, 1], CGB[n, 0, 2]
    cu = cx * ux + cy * uy + cz * uz
    CGP[n, 0, 0] = cx - cu * ux
    CGP[n, 0, 1] = cy - cu * uy
    CGP[n, 0, 2] = cz - cu * uz
    # heading / side axes (base frame): hx = x-axis minus its up component, normalised; hy = up x hx
    hx0 = 1.0 - ux * ux
    hx1 = -ux * uy
    hx2 = -ux * uz
    hn = fmax(math.sqrt(hx0 * hx0 + hx1 * hx1 + hx2 * hx2), 1e-6)
    hx0 = hx0 / hn
    hx1 = hx1 / hn
    hx2 = hx2 / hn
    hy0 = uy * hx2 - uz * hx1
    hy1 = uz * hx0 - ux * hx2
    hy2 = ux * hx1 - uy * hx0
    for i in range(4):
        rot_inv_into(qw, qx, qy, qz, W[n, i, 0] - px, W[n, i, 1] - py, W[n, i, 2] - pz, WB, n, i)
        rot_inv_into(qw, qx, qy, qz, K[n, i, 0] - px, K[n, i, 1] - py, K[n, i, 2] - pz, KB, n, i)
        rot_inv_into(qw, qx, qy, qz, T[n, i, 0] - px, T[n, i, 1] - py, T[n, i, 2] - pz, TB, n, i)
        rot_inv_into(qw, qx, qy, qz, W[n, i, 0] - px, W[n, i, 1] - py, (W[n, i, 2] - wheel_r) - pz, CB, n, i)
        KNEE[n, i] = KB[n, i, 2] - TB[n, i, 2]
    for i in range(4):
        # rotate F into the base frame, component by component (written out: no temp array)
        fx, fy, fz = F[n, i, 0], F[n, i, 1], F[n, i, 2]
        tx = 2.0 * (qy * fz - qz * fy)
        ty = 2.0 * (qz * fx - qx * fz)
        tz = 2.0 * (qx * fy - qy * fx)
        bx = fx - qw * tx + (qy * tz - qz * ty)
        by = fy - qw * ty + (qz * tx - qx * tz)
        bz = fz - qw * tz + (qx * ty - qy * tx)
        FN[n, i] = bx * ux + by * uy + bz * uz
        FH[n, i] = bx * hx0 + by * hx1 + bz * hx2
        FS[n, i] = bx * hy0 + by * hy1 + bz * hy2
        if has_fm == 1:
            # substep-mean reaction; the force ON the wheel is its negative
            fx, fy, fz = -FM[n, i, 0], -FM[n, i, 1], -FM[n, i, 2]
            tx = 2.0 * (qy * fz - qz * fy)
            ty = 2.0 * (qz * fx - qx * fz)
            tz = 2.0 * (qx * fy - qy * fx)
            bx = fx - qw * tx + (qy * tz - qz * ty)
            by = fy - qw * ty + (qz * tx - qx * tz)
            bz = fz - qw * tz + (qx * ty - qy * tx)
        FNL[n, i] = bx * ux + by * uy + bz * uz
        FHL[n, i] = bx * hx0 + by * hx1 + bz * hx2
        FSL[n, i] = bx * hy0 + by * hy1 + bz * hy2
    # wheel pairs: SAME_SIDE + CROSS = (0,2) (1,3) (0,1) (2,3) (0,3) (1,2)
    for k in range(6):
        a = 0 if k == 0 else (1 if k == 1 else (0 if k == 2 else (2 if k == 3 else (0 if k == 4 else 1))))
        b = 2 if k == 0 else (3 if k == 1 else (1 if k == 2 else (3 if k == 3 else (3 if k == 4 else 2))))
        dx = WB[n, a, 0] - WB[n, b, 0]
        dy = WB[n, a, 1] - WB[n, b, 1]
        dz = WB[n, a, 2] - WB[n, b, 2]
        PAIR[n, k] = math.sqrt(dx * dx + dy * dy + dz * dz)
    # support margin: clockwise quad FL FR RR RL (QUAD_ORDER 0 1 3 2), min of the 4 edge distances
    gx, gy = CGP[n, 0, 0], CGP[n, 0, 1]
    d0 = edge_d(CB[n, 0, 0], CB[n, 0, 1], CB[n, 1, 0], CB[n, 1, 1], gx, gy)
    d1 = edge_d(CB[n, 1, 0], CB[n, 1, 1], CB[n, 3, 0], CB[n, 3, 1], gx, gy)
    d2 = edge_d(CB[n, 3, 0], CB[n, 3, 1], CB[n, 2, 0], CB[n, 2, 1], gx, gy)
    d3 = edge_d(CB[n, 2, 0], CB[n, 2, 1], CB[n, 0, 0], CB[n, 0, 1], gx, gy)
    m = d0 if d0 < d1 else d1
    m = m if m < d2 else d2
    m = m if m < d3 else d3
    SUP[n] = 0.0 if m != m else m          # nan_to_num(nan=0)
'''
_ARGS = "Q, P, UP, CG, W, K, T, F, FM, has_fm, wheel_r, CGB, CGP, WB, KB, TB, CB, FN, FH, FS, FNL, FHL, FSL, KNEE, PAIR, SUP"

_CPU_RUN_SRC = f'''
@numba.njit(parallel=True)
def run({_ARGS}):
    for n in numba.prange(Q.shape[0]):
        geom_one({_ARGS}, n)
'''

_CUDA_KERNEL_SRC = f'''
@cuda.jit
def kernel({_ARGS}):
    n = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    if n < Q.shape[0]:
        geom_one({_ARGS}, n)
'''

_cpu = None
_gpu = None


def _get(target: str):
    global _cpu, _gpu
    import numba
    if target == "cpu":
        if _cpu is None:
            ns = {"math": math, "numba": numba, "jit": lambda sig: numba.njit(sig)}
            exec(compile(_SRC + _CPU_RUN_SRC, "<numba_geom_cpu>", "exec"), ns)  # noqa: S102
            _cpu = ns["run"]
        return _cpu
    if _gpu is None:
        from numba import cuda
        ns = {"math": math, "cuda": cuda, "jit": lambda sig: cuda.jit(sig, device=True)}
        exec(compile(_SRC + _CUDA_KERNEL_SRC, "<numba_geom_cuda>", "exec"), ns)  # noqa: S102
        _gpu = ns["kernel"]
    return _gpu


KEYS = ("cg_b", "cg_proj", "w_b", "k_b", "t_b", "c_b", "fn", "f_head", "f_side", "fn_l", "fhead_l", "fside_l",
        "knee_dz", "wheel_pair_d", "support")


def geometry(quat, pos, up_b, cg_w, w_w, k_w, t_w, F_w, Fm_w=None, wheel_r: float = 0.086) -> dict:
    """Numba geometry (CPU or CUDA by the tensors' device). F_w = force ON the wheel;
    Fm_w = substep-mean sensor READING (B, 4, 3) or None. Returns the ``KEYS`` tensors."""
    dev, B = quat.device, quat.shape[0]
    f = lambda x: x.detach().float().contiguous()  # noqa: E731
    Q, P, UP, CG = f(quat), f(pos), f(up_b), f(cg_w)
    W, K, T, F = f(w_w), f(k_w), f(t_w), f(F_w)
    has_fm = 0 if Fm_w is None else 1
    FM = F if Fm_w is None else f(Fm_w)
    e3 = lambda k: torch.empty(B, k, 3, device=dev, dtype=torch.float32)  # noqa: E731
    e2 = lambda k: torch.empty(B, k, device=dev, dtype=torch.float32)  # noqa: E731
    out = dict(cg_b=e3(1), cg_proj=e3(1), w_b=e3(4), k_b=e3(4), t_b=e3(4), c_b=e3(4),
               fn=e2(4), f_head=e2(4), f_side=e2(4), fn_l=e2(4), fhead_l=e2(4), fside_l=e2(4),
               knee_dz=e2(4), wheel_pair_d=e2(6), support=torch.empty(B, device=dev, dtype=torch.float32))
    outs = [out[k] for k in KEYS]
    if quat.is_cuda:
        from numba import cuda
        kern = _get("cuda")
        stream = cuda.external_stream(torch.cuda.current_stream(dev).cuda_stream)
        a = lambda x: cuda.as_cuda_array(x)  # noqa: E731
        kern[(B + 127) // 128, 128, stream](a(Q), a(P), a(UP), a(CG), a(W), a(K), a(T), a(F), a(FM), has_fm,
                                            float(wheel_r), *[a(o) for o in outs])
    else:
        run = _get("cpu")
        nps = [x.numpy() for x in (Q, P, UP, CG, W, K, T, F, FM)]
        run(*nps, has_fm, float(wheel_r), *[o.numpy() for o in outs])
    out["cg_b"] = out["cg_b"].view(B, 3)
    out["cg_proj"] = out["cg_proj"].view(B, 3)
    return out


def try_geometry(*args, **kw):
    """Numba result dict, or None (the caller then runs the torch code)."""
    if not _numba_gaps.enabled():
        return None
    try:
        return geometry(*args, **kw)
    except Exception as e:  # noqa: BLE001  (never break training: fall back to torch, warn once)
        if not getattr(try_geometry, "_warned", False):
            print(f"[numba] geometry kernel unavailable, using the torch code: {e!r}", flush=True)
            try_geometry._warned = True
        return None
