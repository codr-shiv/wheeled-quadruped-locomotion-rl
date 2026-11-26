"""Numba version of Layer A's per-frame stage, ``PhysicsWrapper.frame_features``: one kernel launch.

``frame_features`` turns each 60-d frame into 57 physics features with ~200 small torch ops (PD and
torque-speed clips, leg FK, contact point, Jacobian, damped least-squares contact force, force
components, contact flag, leg odometry, CG). Layer A has no learned parameters and, during training,
always runs without gradients (rollouts: ``CgPredictorWindowRNNModel._physics_incremental``; PPO/P2
updates: ``CgPPO._phys_rollout``), so a fused kernel can replace it there.

Same formulas and output order as ``frame_features`` (the reference). Used only when ``XT_NUMBA=1``,
outside TorchScript (``final.pt`` keeps the torch code) and when the input does not require grad.
No Python builtins inside (min/max/abs/atan2 are spelled out) and explicit signatures: on the HPC's
mixed numba + numba-cuda install, CUDA typing of builtins such as max(a, b) failed (job 600703).
Computes in float64, stores float32.
"""
from __future__ import annotations

import math

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import _numba_gaps

F8 = "float64"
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

@jit("float64(float64, float64)")
def atan2_(y, x):
    # math.atan2 written out with one-argument atan (quadrants as in C atan2)
    if x > 0.0:
        return math.atan(y / x)
    if x < 0.0:
        return math.atan(y / x) + (math.pi if y >= 0.0 else -math.pi)
    if y > 0.0:
        return 0.5 * math.pi
    if y < 0.0:
        return -0.5 * math.pi
    return 0.0

@jit("float64(float64, float64, float64, float64, float64)")
def dc_clip(effort, sat, vlim, flim, vel):
    # mjlab dc_motor_clip
    v_at = vlim * (1.0 + flim / sat)
    v = fmax(fmin(vel, v_at), -v_at)
    top = fmin(sat * (1.0 - v / vlim), flim)
    bot = fmax(sat * (-1.0 - v / vlim), -flim)
    return fmin(fmax(effort, bot), top)

@jit("float64(float64, float64, float64, float64, float64)")
def measured_clip(effort, sat, vlim, flim, vel):
    # measured_actuator.measured_motor_clip (plateau 38.71, c0 53.34, c1 0.9759, c2 0.04997, w0 24.3)
    w = fabs(vel) * (24.3 / vlim)
    f = clamp(53.34 - 0.9759 * w - 0.04997 * w * w, -1e30, 38.71)
    f = fmax(f, 0.0)
    if w >= 24.3:
        f = 0.0
    lim = fmin(f * (sat / 38.71), flim)
    return clamp(effort, -lim, lim)

@jit("float64(float32[:, ::1], int64, int64, float32[:, ::1], float64, float64, float64)")
def joint_tau(FR, n, k, C16, q, hip_clip, wheel_tgt_lim):
    # C16 rows: 0 default_q, 1 scale, 2 kp, 3 kd, 4 sat, 5 flim, 6 vlim, 7 damping, 8 frictionloss
    qd = FR[n, 25 + k] / 0.05
    act = FR[n, 41 + k]
    if k % 4 == 3:  # wheel: velocity target, linear DC law
        wtgt = clamp(C16[1, k] * act, -wheel_tgt_lim, wheel_tgt_lim)
        return dc_clip(C16[3, k] * (wtgt - qd), C16[4, k], C16[6, k], C16[5, k], qd)
    tgt = C16[0, k] + C16[1, k] * act
    if k % 4 == 0:
        tgt = clamp(tgt, -hip_clip, hip_clip)
    return measured_clip(C16[2, k] * (tgt - q) - C16[3, k] * qd, C16[4, k], C16[6, k], C16[5, k], qd)

@jit("void(float32[:, ::1], float32[:, ::1], float32[:, :, ::1], float32[:, :, ::1], float32[:, ::1], "
     "float64, float64, float64, float64, float64, float64, float64, float64, "
     "float32[:, ::1], float32[:, :, ::1], float32[:, :, ::1], float32[:, ::1], float32[:, :, ::1], float32[:, ::1], int64)")
def frame_one(FR, C16, POS, IPOS, MASS, hip_clip, wheel_tgt_lim, base_mass, bix, biy, biz, radius, m0,
              FEAT, CP, FHS, UP, VI, WW, n):
    gyx = FR[n, 3] / 0.25
    gyy = FR[n, 4] / 0.25
    gyz = FR[n, 5] / 0.25
    grx, gry, grz = FR[n, 6], FR[n, 7], FR[n, 8]
    gn = fmax(math.sqrt(grx * grx + gry * gry + grz * grz), 1e-6)
    gdx, gdy, gdz = grx / gn, gry / gn, grz / gn
    upx, upy, upz = -gdx, -gdy, -gdz
    UP[n, 0] = upx
    UP[n, 1] = upy
    UP[n, 2] = upz
    # heading / side axes
    h0 = 1.0 - upx * upx
    h1 = -upx * upy
    h2 = -upx * upz
    hn = fmax(math.sqrt(h0 * h0 + h1 * h1 + h2 * h2), 1e-6)
    h0, h1, h2 = h0 / hn, h1 / hn, h2 / hn
    s0 = upy * h2 - upz * h1
    s1 = upz * h0 - upx * h2
    s2 = upx * h1 - upy * h0
    fscale = m0 * 9.81 / 4.0
    gvx, gvy, gvz = 9.81 * gdx, 9.81 * gdy, 9.81 * gdz
    cgx = 0.0
    cgy = 0.0
    cgz = 0.0
    for i in range(4):
        k0 = 4 * i
        # joint angles (wheel angle is not observed: 0)
        qa = C16[0, k0] + FR[n, 9 + k0]
        qb = C16[0, k0 + 1] + FR[n, 9 + k0 + 1]
        qc = C16[0, k0 + 2] + FR[n, 9 + k0 + 2]
        qd0 = FR[n, 25 + k0] / 0.05
        qd1 = FR[n, 25 + k0 + 1] / 0.05
        qd2 = FR[n, 25 + k0 + 2] / 0.05
        qd3 = FR[n, 25 + k0 + 3] / 0.05
        # A1 torques
        t0 = joint_tau(FR, n, k0, C16, qa, hip_clip, wheel_tgt_lim)
        t1 = joint_tau(FR, n, k0 + 1, C16, qb, hip_clip, wheel_tgt_lim)
        t2 = joint_tau(FR, n, k0 + 2, C16, qc, hip_clip, wheel_tgt_lim)
        t3 = joint_tau(FR, n, k0 + 3, C16, 0.0, hip_clip, wheel_tgt_lim)
        FEAT[n, k0] = t0 / C16[5, k0]
        FEAT[n, k0 + 1] = t1 / C16[5, k0 + 1]
        FEAT[n, k0 + 2] = t2 / C16[5, k0 + 2]
        FEAT[n, k0 + 3] = t3 / C16[5, k0 + 3]
        # A2 FK: R1 = Rx(qa), R2 = R1 Ry(qb), R3 = R2 Ry(qc); stored by columns
        ca, sa = math.cos(qa), math.sin(qa)
        cb, sb = math.cos(qb), math.sin(qb)
        cc, sc = math.cos(qc), math.sin(qc)
        r1c1x, r1c1y, r1c1z = 0.0, ca, sa            # R1 column 1 (column 0 = ex, column 2 below)
        r1c2x, r1c2y, r1c2z = 0.0, -sa, ca
        r2c0x, r2c0y, r2c0z = cb, sa * sb, -ca * sb
        r2c1x, r2c1y, r2c1z = 0.0, ca, sa
        r2c2x, r2c2y, r2c2z = sb, -sa * cb, ca * cb
        r3c0x = r2c0x * cc - r2c2x * sc
        r3c0y = r2c0y * cc - r2c2y * sc
        r3c0z = r2c0z * cc - r2c2z * sc
        r3c1x, r3c1y, r3c1z = r2c1x, r2c1y, r2c1z
        r3c2x = r2c0x * sc + r2c2x * cc
        r3c2y = r2c0y * sc + r2c2y * cc
        r3c2z = r2c0z * sc + r2c2z * cc
        # origins
        ohx, ohy, ohz = POS[i, 0, 0], POS[i, 0, 1], POS[i, 0, 2]
        px, py, pz = POS[i, 1, 0], POS[i, 1, 1], POS[i, 1, 2]
        otx = ohx + px * 1.0 + py * 0.0 + pz * 0.0
        oty = ohy + px * 0.0 + py * r1c1y + pz * r1c2y
        otz = ohz + px * 0.0 + py * r1c1z + pz * r1c2z
        px, py, pz = POS[i, 2, 0], POS[i, 2, 1], POS[i, 2, 2]
        ocx = otx + r2c0x * px + r2c1x * py + r2c2x * pz
        ocy = oty + r2c0y * px + r2c1y * py + r2c2y * pz
        ocz = otz + r2c0z * px + r2c1z * py + r2c2z * pz
        px, py, pz = POS[i, 3, 0], POS[i, 3, 1], POS[i, 3, 2]
        owx = ocx + r3c0x * px + r3c1x * py + r3c2x * pz
        owy = ocy + r3c0y * px + r3c1y * py + r3c2y * pz
        owz = ocz + r3c0z * px + r3c1z * py + r3c2z * pz
        # axes: hip ex, thigh R1 ey, calf R2 ey, wheel n = R3 ey
        etx, ety, etz = r1c1x, r1c1y, r1c1z
        ecx, ecy, ecz = r2c1x, r2c1y, r2c1z
        nx, ny, nz = r3c1x, r3c1y, r3c1z
        # A3 contact point
        gnn = gdx * nx + gdy * ny + gdz * nz
        dx, dy, dz = gdx - gnn * nx, gdy - gnn * ny, gdz - gnn * nz
        dn = fmax(math.sqrt(dx * dx + dy * dy + dz * dz), 1e-6)
        cx = owx + radius * dx / dn
        cy = owy + radius * dy / dn
        cz = owz + radius * dz / dn
        CP[n, i, 0] = cx
        CP[n, i, 1] = cy
        CP[n, i, 2] = cz
        # A4 Jacobian rows J_j = axis_j x (c - o_j)
        ux, uy, uz = cx - ohx, cy - ohy, cz - ohz            # hip axis (1, 0, 0)
        j0x, j0y, j0z = 0.0, -uz, uy
        ux, uy, uz = cx - otx, cy - oty, cz - otz
        j1x, j1y, j1z = ety * uz - etz * uy, etz * ux - etx * uz, etx * uy - ety * ux
        ux, uy, uz = cx - ocx, cy - ocy, cz - ocz
        j2x, j2y, j2z = ecy * uz - ecz * uy, ecz * ux - ecx * uz, ecx * uy - ecy * ux
        ux, uy, uz = cx - owx, cy - owy, cz - owz
        j3x, j3y, j3z = ny * uz - nz * uy, nz * ux - nx * uz, nx * uy - ny * ux
        # link COMs
        px, py, pz = IPOS[i, 0, 0], IPOS[i, 0, 1], IPOS[i, 0, 2]
        m0x = ohx + px
        m0y = ohy + r1c1y * py + r1c2y * pz
        m0z = ohz + r1c1z * py + r1c2z * pz
        px, py, pz = IPOS[i, 1, 0], IPOS[i, 1, 1], IPOS[i, 1, 2]
        m1x = otx + r2c0x * px + r2c1x * py + r2c2x * pz
        m1y = oty + r2c0y * px + r2c1y * py + r2c2y * pz
        m1z = otz + r2c0z * px + r2c1z * py + r2c2z * pz
        px, py, pz = IPOS[i, 2, 0], IPOS[i, 2, 1], IPOS[i, 2, 2]
        m2x = ocx + r3c0x * px + r3c1x * py + r3c2x * pz
        m2y = ocy + r3c0y * px + r3c1y * py + r3c2y * pz
        m2z = ocz + r3c0z * px + r3c1z * py + r3c2z * pz
        px, py, pz = IPOS[i, 3, 0], IPOS[i, 3, 1], IPOS[i, 3, 2]
        m3x = owx + r3c0x * px + r3c1x * py + r3c2x * pz
        m3y = owy + r3c0y * px + r3c1y * py + r3c2y * pz
        m3z = owz + r3c0z * px + r3c1z * py + r3c2z * pz
        ma, mb, mc, md = MASS[i, 0], MASS[i, 1], MASS[i, 2], MASS[i, 3]
        cgx += ma * m0x + mb * m1x + mc * m2x + md * m3x
        cgy += ma * m0y + mb * m1y + mc * m2y + md * m3y
        cgz += ma * m0z + mb * m1z + mc * m2z + md * m3z
        # A5 gravity torques from suffix sums: tau_g[j] = e_j . ((sum_{k>=j} m_k com_k - (sum m_k) o_j) x m g)
        s3x, s3y, s3z, w3 = md * m3x, md * m3y, md * m3z, md
        s2x, s2y, s2z, w2 = s3x + mc * m2x, s3y + mc * m2y, s3z + mc * m2z, w3 + mc
        s1x, s1y, s1z, w1 = s2x + mb * m1x, s2y + mb * m1y, s2z + mb * m1z, w2 + mb
        s0x, s0y, s0z, w0 = s1x + ma * m0x, s1y + ma * m0y, s1z + ma * m0z, w1 + ma
        lx, ly, lz = s0x - w0 * ohx, s0y - w0 * ohy, s0z - w0 * ohz
        g0 = (ly * gvz - lz * gvy) * 1.0
        lx, ly, lz = s1x - w1 * otx, s1y - w1 * oty, s1z - w1 * otz
        g1 = (ly * gvz - lz * gvy) * etx + (lz * gvx - lx * gvz) * ety + (lx * gvy - ly * gvx) * etz
        lx, ly, lz = s2x - w2 * ocx, s2y - w2 * ocy, s2z - w2 * ocz
        g2 = (ly * gvz - lz * gvy) * ecx + (lz * gvx - lx * gvz) * ecy + (lx * gvy - ly * gvx) * ecz
        lx, ly, lz = s3x - w3 * owx, s3y - w3 * owy, s3z - w3 * owz
        g3 = (ly * gvz - lz * gvy) * nx + (lz * gvx - lx * gvz) * ny + (lx * gvy - ly * gvx) * nz
        b0 = t0 - (C16[7, k0] * qd0 + C16[8, k0] * math.tanh(qd0 / 0.05)) + g0
        b1 = t1 - (C16[7, k0 + 1] * qd1 + C16[8, k0 + 1] * math.tanh(qd1 / 0.05)) + g1
        b2 = t2 - (C16[7, k0 + 2] * qd2 + C16[8, k0 + 2] * math.tanh(qd2 / 0.05)) + g2
        b3 = t3 - (C16[7, k0 + 3] * qd3 + C16[8, k0 + 3] * math.tanh(qd3 / 0.05)) + g3
        # damped least squares: (J^T J + 1e-3 I) F = -J^T b
        a00 = j0x * j0x + j1x * j1x + j2x * j2x + j3x * j3x + 1e-3
        a01 = j0x * j0y + j1x * j1y + j2x * j2y + j3x * j3y
        a02 = j0x * j0z + j1x * j1z + j2x * j2z + j3x * j3z
        a11 = j0y * j0y + j1y * j1y + j2y * j2y + j3y * j3y + 1e-3
        a12 = j0y * j0z + j1y * j1z + j2y * j2z + j3y * j3z
        a22 = j0z * j0z + j1z * j1z + j2z * j2z + j3z * j3z + 1e-3
        r0 = j0x * b0 + j1x * b1 + j2x * b2 + j3x * b3
        r1 = j0y * b0 + j1y * b1 + j2y * b2 + j3y * b3
        r2 = j0z * b0 + j1z * b1 + j2z * b2 + j3z * b3
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        det = a00 * c00 + a01 * c01 + a02 * c02
        fx = -(c00 * r0 + c01 * r1 + c02 * r2) / det
        fy = -(c01 * r0 + c11 * r1 + c12 * r2) / det
        fz = -(c02 * r0 + c12 * r1 + c22 * r2) / det
        fn = fx * upx + fy * upy + fz * upz
        fh = fx * h0 + fy * h1 + fz * h2
        fs = fx * s0 + fy * s1 + fz * s2
        FHS[n, i, 0] = fn
        FHS[n, i, 1] = fh
        FHS[n, i, 2] = fs
        FEAT[n, 37 + 3 * i] = fn / fscale
        FEAT[n, 38 + 3 * i] = fh / fscale
        FEAT[n, 39 + 3 * i] = fs / fscale
        FEAT[n, 49 + i] = 1.0 / (1.0 + math.exp(-(fn - 15.0) / 5.0))   # A6
        # A9 leg odometry
        vcx = j0x * qd0 + j1x * qd1 + j2x * qd2 + j3x * qd3
        vcy = j0y * qd0 + j1y * qd1 + j2y * qd2 + j3y * qd3
        vcz = j0z * qd0 + j1z * qd1 + j2z * qd2 + j3z * qd3
        VI[n, i, 0] = -(gyy * cz - gyz * cy) - vcx
        VI[n, i, 1] = -(gyz * cx - gyx * cz) - vcy
        VI[n, i, 2] = -(gyx * cy - gyy * cx) - vcz
        WW[n, i] = clamp((fn - 15.0) / 20.0, 0.0, 1.0)
        FEAT[n, 16 + i] = qd3 * radius / 10.0
        FEAT[n, 20 + 3 * i] = owx / 0.5
        FEAT[n, 21 + 3 * i] = owy / 0.5
        FEAT[n, 22 + 3 * i] = owz / 0.5
    sw = WW[n, 0] + WW[n, 1] + WW[n, 2] + WW[n, 3]
    den = fmax(sw, 1e-3)
    vx = (VI[n, 0, 0] * WW[n, 0] + VI[n, 1, 0] * WW[n, 1] + VI[n, 2, 0] * WW[n, 2] + VI[n, 3, 0] * WW[n, 3]) / den
    vy = (VI[n, 0, 1] * WW[n, 0] + VI[n, 1, 1] * WW[n, 1] + VI[n, 2, 1] * WW[n, 2] + VI[n, 3, 1] * WW[n, 3]) / den
    vz = (VI[n, 0, 2] * WW[n, 0] + VI[n, 1, 2] * WW[n, 1] + VI[n, 2, 2] * WW[n, 2] + VI[n, 3, 2] * WW[n, 3]) / den
    sp = 0.0
    for i in range(4):
        ex_, ey_, ez_ = VI[n, i, 0] - vx, VI[n, i, 1] - vy, VI[n, i, 2] - vz
        sp += math.sqrt(ex_ * ex_ + ey_ * ey_ + ez_ * ez_) * WW[n, i]
    FEAT[n, 53] = vx / 10.0
    FEAT[n, 54] = vy / 10.0
    FEAT[n, 55] = vz / 10.0
    FEAT[n, 56] = sp / den
    FEAT[n, 32] = (cgx + base_mass * bix) / m0 / 0.3
    FEAT[n, 33] = (cgy + base_mass * biy) / m0 / 0.3
    FEAT[n, 34] = (cgz + base_mass * biz) / m0 / 0.3
    FEAT[n, 35] = atan2_(-gry, -grz)
    FEAT[n, 36] = atan2_(grx, -grz)
'''

_ARGS = "FR, C16, POS, IPOS, MASS, hip_clip, wheel_tgt_lim, base_mass, bix, biy, biz, radius, m0, FEAT, CP, FHS, UP, VI, WW"

_CPU_RUN_SRC = f'''
@numba.njit(parallel=True)
def run({_ARGS}):
    for n in numba.prange(FR.shape[0]):
        frame_one({_ARGS}, n)
'''

_CUDA_KERNEL_SRC = f'''
@cuda.jit
def kernel({_ARGS}):
    n = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    if n < FR.shape[0]:
        frame_one({_ARGS}, n)
'''

_cpu = None
_gpu = None


def _get(target: str):
    global _cpu, _gpu
    import numba
    if target == "cpu":
        if _cpu is None:
            ns = {"math": math, "numba": numba, "jit": lambda sig: numba.njit(sig)}
            exec(compile(_SRC + _CPU_RUN_SRC, "<numba_layer_a_cpu>", "exec"), ns)  # noqa: S102
            _cpu = ns["run"]
        return _cpu
    if _gpu is None:
        from numba import cuda
        ns = {"math": math, "cuda": cuda, "jit": lambda sig: cuda.jit(sig, device=True)}
        exec(compile(_SRC + _CUDA_KERNEL_SRC, "<numba_layer_a_cuda>", "exec"), ns)  # noqa: S102
        _gpu = ns["kernel"]
    return _gpu


def _consts(ph, device):
    """Layer A constants as contiguous float32 tensors on ``device`` (cached on the module)."""
    cache = getattr(ph, "_nb_consts", None)
    if cache is not None and cache[0] == device:
        return cache[1]
    f = lambda x: x.detach().to(device=device, dtype=torch.float32).contiguous()  # noqa: E731
    C16 = f(torch.stack([ph.default_q, ph.scale, ph.kp, ph.kd, ph.sat, ph.flim, ph.vlim, ph.damping,
                         ph.frictionloss]))
    bi = ph.base_ipos.detach().double().cpu()
    vals = (C16, f(ph.pos), f(ph.ipos), f(ph.mass), float(ph.hip_clip), float(ph.wheel_tgt_lim),
            float(ph.base_mass), float(bi[0]), float(bi[1]), float(bi[2]), float(ph.radius), float(ph.m0))
    ph._nb_consts = (device, vals)
    return vals


def frame_features(ph, fr: torch.Tensor):
    """Numba ``PhysicsWrapper.frame_features``: fr (N, 60) -> (feats (N,57), c (N,4,3), F (N,4,3), up (N,3))."""
    dev, N = fr.device, fr.shape[0]
    FR = fr.detach().float().contiguous()
    C16, POS, IPOS, MASS, *scal = _consts(ph, dev)
    e = lambda *s: torch.empty(*s, device=dev, dtype=torch.float32)  # noqa: E731
    FEAT, CP, FHS, UP, VI, WW = e(N, 57), e(N, 4, 3), e(N, 4, 3), e(N, 3), e(N, 4, 3), e(N, 4)
    if fr.is_cuda:
        from numba import cuda
        kern = _get("cuda")
        stream = cuda.external_stream(torch.cuda.current_stream(dev).cuda_stream)
        a = cuda.as_cuda_array
        kern[(N + 127) // 128, 128, stream](a(FR), a(C16), a(POS), a(IPOS), a(MASS), *scal,
                                            a(FEAT), a(CP), a(FHS), a(UP), a(VI), a(WW))
    else:
        _get("cpu")(FR.numpy(), C16.numpy(), POS.numpy(), IPOS.numpy(), MASS.numpy(), *scal,
                    FEAT.numpy(), CP.numpy(), FHS.numpy(), UP.numpy(), VI.numpy(), WW.numpy())
    dt = fr.dtype
    return FEAT.to(dt), CP.to(dt), FHS.to(dt), UP.to(dt)


def try_frame_features(ph, fr: torch.Tensor):
    """Numba result, or None (the caller then runs the torch code): only with XT_NUMBA=1 and no grad."""
    if not _numba_gaps.enabled() or fr.requires_grad or fr.shape[0] == 0:
        return None
    try:
        return frame_features(ph, fr)
    except Exception as e:  # noqa: BLE001  (never break training: fall back to torch, warn once)
        if not getattr(try_frame_features, "_warned", False):
            print(f"[numba] Layer A kernel unavailable, using the torch code: {e!r}", flush=True)
            try_frame_features._warned = True
        return None
