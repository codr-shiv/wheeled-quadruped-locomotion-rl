"""Base-pose (height / pitch / roll) command generator.

Extends the task command interface from the 3-D velocity command to a 6-D
``[v_x, v_y, ω_z, h, pitch, roll]`` command WITHOUT widening the velocity
command tensor: the pose triplet is a separate command term (``base_pose``)
with its own observation term, so the HIM obs contract (``command`` first,
3-dim) and the estimator's command-drop slice stay untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)

if TYPE_CHECKING:
    from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv


class UniformBasePoseCommand(CommandTerm):
    """Uniform base-pose command ``(height, pitch, roll)``.

    * ``height`` is TERRAIN-RELATIVE (metres above the local ground) — the
      tracking reward measures it against a terrain-clearance sensor, so the
      same command semantics carry from flat to uneven terrain.
    * ``pitch``/``roll`` are gravity-referenced (rad): the commanded trunk
      attitude relative to the world horizontal. Sign convention: positive
      ``pitch`` tips the base ``+x`` axis DOWNWARD (projected-gravity x goes
      positive); positive ``roll`` tips ``+y`` downward.

    Sampling lanes per resample (in precedence order):

    1. ``rel_default_envs`` pinned to the nominal pose ``(default_height, 0, 0)``.
    2. Of the rest, ``rel_level_envs`` get zero pitch/roll (pure height cmd).
    3. The remainder sample all three uniformly from ``ranges``.
    """

    cfg: UniformBasePoseCommandCfg

    def __init__(self, cfg: UniformBasePoseCommandCfg, env: ManagerBasedRlEnv) -> None:
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        # command[:, 0] is a DEVIATION from cfg.default_height (nominal); 0 = nominal.
        self.pose_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.metrics["error_height"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_orientation"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return (
            f"UniformBasePoseCommand:\n"
            f"\theight range: {self.cfg.ranges.height} (default {self.cfg.default_height})\n"
            f"\tpitch range: {self.cfg.ranges.pitch}\n"
            f"\troll range: {self.cfg.ranges.roll}"
        )

    @property
    def command(self) -> torch.Tensor:
        """The commanded base pose ``[N, 3] = (height, pitch, roll)``."""
        return self.pose_command_b

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        r = torch.empty(len(env_ids), device=self.device)
        self.pose_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.height)
        self.pose_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.pitch)
        self.pose_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.roll)
        # Lane 2: zero pitch/roll (pure height commands).
        level = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_level_envs
        self.pose_command_b[env_ids[level], 1:] = 0.0
        # Lane 1: pinned nominal pose.
        nominal = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0) <= self.cfg.rel_default_envs
        nominal_ids = env_ids[nominal]
        self.pose_command_b[nominal_ids, 0] = 0.0  # 0 deviation = nominal height
        self.pose_command_b[nominal_ids, 1:] = 0.0

    def _update_command(self) -> None:
        pass

    def _update_metrics(self) -> None:
        # Terrain-relative height from the base clearance sensor; world z is
        # the flat-ground-exact fallback.
        base_z = self.robot.data.root_link_pos_w[:, 2]
        if self.cfg.height_sensor_name is not None:
            sensor = self._env.scene[self.cfg.height_sensor_name]
            height = sensor.data.heights.mean(dim=1)
        else:
            height = base_z
        # command[:, 0] is a deviation; target height = nominal + deviation.
        target_h = self.cfg.default_height + self.pose_command_b[:, 0]
        self.metrics["error_height"] = torch.abs(height - target_h)
        # Projected gravity vs the commanded-attitude gravity target
        # (derivation in mdp.rewards.orientation_command).
        pitch_cmd, roll_cmd = self.pose_command_b[:, 1], self.pose_command_b[:, 2]
        g_target_x = torch.sin(pitch_cmd)
        g_target_y = -torch.sin(roll_cmd) * torch.cos(pitch_cmd)
        g = self.robot.data.projected_gravity_b
        self.metrics["error_orientation"] = torch.sqrt(
            torch.square(g[:, 0] - g_target_x) + torch.square(g[:, 1] - g_target_y)
        )


@dataclass(kw_only=True)
class UniformBasePoseCommandCfg(CommandTermCfg):
    """Config for :class:`UniformBasePoseCommand`."""

    entity_name: str = "robot"

    @dataclass
    class Ranges:
        height: tuple[float, float] = (0.20, 0.45)
        """Height command bounds [m] — a DEVIATION from ``default_height``
        (see :attr:`height_is_deviation`); 0 = the nominal stance height."""
        pitch: tuple[float, float] = (-0.3, 0.3)
        """Pitch command bounds [rad]; positive tips +x downward."""
        roll: tuple[float, float] = (-0.2, 0.2)
        """Roll command bounds [rad]; positive tips +y downward."""

    ranges: Ranges = field(default_factory=Ranges)

    default_height: float = 0.38
    """Nominal terrain-relative stance height [m] the height command deviates
    from. NOT itself a command value — the nominal command is 0."""

    rel_default_envs: float = 0.3
    """Fraction of envs pinned to the nominal pose each resample."""

    rel_level_envs: float = 0.5
    """Fraction of non-pinned envs with zero pitch/roll (pure height cmd)."""

    height_sensor_name: str | None = None
    """``TerrainHeightSensor`` used for the measured-height metric (terrain-
    relative). None falls back to world z — exact on flat ground."""

    def build(self, env: ManagerBasedRlEnv) -> UniformBasePoseCommand:
        return UniformBasePoseCommand(self, env)


class XTerraVelocityCommand(UniformVelocityCommand):
    """mjlab's velocity command + commanded-net-displacement metrics.

    Accumulates the WORLD-frame displacement the command stream asked for:
    ``expected_net_{dx,dy} += R(yaw_t) @ cmd_xy * dt`` each step (raw metres,
    unlike the normalized ``error_vel_*`` metrics); the tracking curriculum's
    traversal exam compares actual net displacement against it. Uses the
    ACTUAL yaw, so circling or spinning collapses the expected net toward
    zero. Zeroed per episode by the standard metric reset; the curriculum
    reads pre-zero values.
    """

    def __init__(self, cfg: "XTerraVelocityCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        z = lambda: torch.zeros(self.num_envs, device=self.device)  # noqa: E731
        self.metrics["expected_net_dx"] = z()
        self.metrics["expected_net_dy"] = z()
        # Per-step tracking-error accumulators for the speed curriculum's gate.
        # MOVING excludes standing/low-command steps so a standing leg cannot
        # deflate the promotion signal. BAND accumulators are PER AXIS: a step
        # enters axis a's band when |cmd_a| is near THAT axis's own cap, and only
        # the axis-a error component is scored. Both an error sum and a
        # COMMAND-MAGNITUDE sum are kept so the curriculum forms a pooled
        # RELATIVE error (sum|err| / sum|cmd|); an absolute threshold silently
        # tightens as the cap grows (0.35 m/s is 36% at cap 1.0, 22% at cap 1.7).
        # Divided in mdp.curriculums.speed_levels; zeroed per episode by the
        # standard metric reset (the curriculum reads pre-zero values).
        self.metrics["moving_err_sum"] = z()
        self.metrics["moving_cnt"] = z()
        # TWO bands per axis. The HIGH band feeds the promotion gate. Each band
        # carries its own error statistic and its own std coefficient (see
        # mdp.curriculums), so slow-speed tracking sets the std used for slow
        # commands instead of inheriting one fitted on 3-4 m/s behaviour.
        for _a in ("x", "y", "yaw"):
            for _b in ("band", "lo"):
                self.metrics[f"{_b}_{_a}_err"] = z()
                self.metrics[f"{_b}_{_a}_mag"] = z()
                self.metrics[f"{_b}_{_a}_cnt"] = z()
        # PROBE lane (E2): a small fraction of envs get a command ABOVE their own
        # cap on ONE axis. They train normally but never certify (excluded from
        # every band accumulator below), so the cap is not a hard ceiling on
        # experience. Bounded by ``probe_gain``/``probe_abs``; one axis per env,
        # so probing cannot walk the box to a 3-axis corner.
        self.is_probe_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_lowspeed_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.is_atcap_env = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self.probe_axis = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        if float(getattr(cfg, "rel_probe_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Desync: the probe (and the per-env rescale) rewrite vel_command_b
            # after super()._resample_command seeded the root velocity in sim.
            raise ValueError(
                "XTerraVelocityCommand: rel_probe_envs and init_velocity_prob "
                "cannot both be enabled."
            )
        if float(getattr(cfg, "rel_atcap_envs", 0.0)) > 0.0 and cfg.init_velocity_prob:
            # Same desync: the at-cap lane rewrites vel_command_b after super()
            # seeded the root velocity from the pre-pin command.
            raise ValueError(
                "XTerraVelocityCommand: rel_atcap_envs and init_velocity_prob "
                "cannot both be enabled."
            )

    def _axis_caps(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The current per-axis command ceiling, broadcast to ``[num_envs]``.

        One ceiling for the whole fleet: the curriculum (``commands_vel``)
        widens ``cfg.ranges`` on a step schedule.
        """
        rng = self.cfg.ranges
        one = torch.ones(self.num_envs, device=self.device)
        return (
            one * float(rng.lin_vel_x[1]),
            one * float(rng.lin_vel_y[1]),
            one * float(rng.ang_vel_z[1]),
        )

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        if env_ids.numel() == 0:
            return
        caps = self._axis_caps()
        n = env_ids.numel()

        # ---- at-cap lane ----
        # Uniform sampling on (-x_reverse_abs, +cap_x) barely reaches the forward
        # edge the promotion gate certifies: at cap 5 with reverse 2 only ~7% of
        # samples land above 0.9*cap. This lane pins a fixed share of
        # non-standing envs to +cap_x each resample. Forward x only (the reverse
        # edge is fixed at -x_reverse_abs and does not ramp); y and yaw keep
        # their sampled values. These envs DO certify (unlike probe envs): they
        # sit inside the high band. ``atcap_band_frac`` widens the lane from the
        # cap point to uniform on [(1-f)*cap_x, cap_x] so the policy cannot learn
        # a point solution with a hole just beneath it; f=0 pins the cap exactly.
        self.is_atcap_env[env_ids] = False
        cap_frac = float(getattr(self.cfg, "rel_atcap_envs", 0.0))
        if cap_frac > 0.0:
            sel = (
                torch.rand(n, device=self.device) <= cap_frac
            ) & ~self.is_standing_env[env_ids]
            ids = env_ids[sel]
            if ids.numel() > 0:
                cap_ids = caps[0][ids]
                band = float(getattr(self.cfg, "atcap_band_frac", 0.0))
                if band > 0.0:
                    u = torch.rand_like(cap_ids)
                    self.vel_command_b[ids, 0] = cap_ids * (1.0 - band * u)
                else:
                    self.vel_command_b[ids, 0] = cap_ids
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_atcap_env[ids] = True

        # ---- low-speed lane ----
        # Commands are uniform on [-cap, cap], so the slow band THINS OUT as the
        # curriculum widens: |cmd_x| < 0.5 is 50% of samples at cap 1.0, 12% at
        # cap 4.1, 5.7% at cap 7. This lane holds a fixed share of envs in the
        # slow band regardless of cap, rescaling the xy MAGNITUDE only (direction
        # preserved), so the forward-only and heading lanes keep their contracts.
        self.is_lowspeed_env[env_ids] = False
        lo_frac = float(getattr(self.cfg, "rel_lowspeed_envs", 0.0))
        if lo_frac > 0.0:
            sel = (torch.rand(n, device=self.device) <= lo_frac) & ~self.is_standing_env[
                env_ids
            ]
            sel &= ~self.is_atcap_env[env_ids]  # lanes are disjoint
            ids = env_ids[sel]
            if ids.numel() > 0:
                xy = self.vel_command_b[ids, :2]
                cur = torch.norm(xy, dim=1, keepdim=True).clamp(min=1e-3)
                lo, hi = self.cfg.lowspeed_range
                tgt = lo + torch.rand_like(cur) * (hi - lo)
                self.vel_command_b[ids, :2] = xy / cur * tgt
                self.vel_command_w[ids] = self.vel_command_b[ids]
                self.is_lowspeed_env[ids] = True

        # ---- probe lane ----
        self.is_probe_env[env_ids] = False
        frac = float(getattr(self.cfg, "rel_probe_envs", 0.0))
        if frac <= 0.0:
            return
        sel = torch.rand(n, device=self.device) <= frac
        sel &= ~self.is_standing_env[env_ids]
        sel &= ~self.is_lowspeed_env[env_ids]   # every lane is disjoint
        sel &= ~self.is_atcap_env[env_ids]
        axis = torch.randint(0, 3, (n,), device=self.device)
        # Forward-only envs zero y and yaw, so only an x probe survives them.
        sel &= ~(self.is_forward_env[env_ids] & (axis != 0))
        # Heading envs' yaw command is overwritten every step by the heading
        # controller, so a yaw probe there is discarded.
        sel &= ~(self.is_heading_env[env_ids] & (axis == 2))
        ids, ax = env_ids[sel], axis[sel]
        if ids.numel() == 0:
            return
        cap_sel = torch.stack([c[ids] for c in caps], dim=1).gather(
            1, ax.unsqueeze(1)
        ).squeeze(1)
        hi = torch.minimum(
            float(self.cfg.probe_gain) * cap_sel, cap_sel + float(self.cfg.probe_abs)
        )
        lo = torch.minimum(cap_sel, hi)
        mag = lo + torch.rand_like(lo) * (hi - lo)
        # keep the forward lane's positive-x contract
        neg = (torch.rand_like(mag) < 0.5) & ~(self.is_forward_env[ids] & (ax == 0))
        mag = torch.where(neg, -mag, mag)
        self.vel_command_b[ids] = self.vel_command_b[ids].scatter(
            1, ax.unsqueeze(1), mag.unsqueeze(1)
        )
        self.vel_command_w[ids] = self.vel_command_b[ids]
        self.is_probe_env[ids] = True
        self.probe_axis[ids] = ax

    def _update_metrics(self) -> None:
        super()._update_metrics()
        yaw = self.robot.data.heading_w
        c, s = torch.cos(yaw), torch.sin(yaw)
        vx, vy = self.vel_command_b[:, 0], self.vel_command_b[:, 1]
        dt = self._env.step_dt
        self.metrics["expected_net_dx"] += (c * vx - s * vy) * dt
        self.metrics["expected_net_dy"] += (s * vx + c * vy) * dt
        # moving-only 2-D error (fleet health signal, not a gate)
        v_xy = self.robot.data.root_link_lin_vel_b[:, :2]
        cmd_xy = self.vel_command_b[:, :2]
        err = torch.norm(cmd_xy - v_xy, dim=1)
        moving = torch.norm(cmd_xy, dim=1) > 0.1
        zero = torch.zeros_like(err)
        self.metrics["moving_err_sum"] += torch.where(moving, err, zero)
        self.metrics["moving_cnt"] += moving.float()
        # Per-axis band accumulation. The 0.5 floor keeps the band away from
        # near-zero commands, where a relative error is meaningless. Probe envs
        # are excluded everywhere: they are commanded beyond their cap, so
        # scoring them would keep the gate shut.
        cap_x, cap_y, cap_yaw = self._axis_caps()
        certifies = ~self.is_probe_env
        for name, cmd_a, v_a, cap_a, ok in (
            ("x", self.vel_command_b[:, 0], v_xy[:, 0], cap_x, certifies),
            ("y", self.vel_command_b[:, 1], v_xy[:, 1], cap_y, certifies),
            (
                "yaw",
                self.vel_command_b[:, 2],
                self.robot.data.root_link_ang_vel_b[:, 2],
                cap_yaw,
                # DIRECT-yaw envs only: a heading-controlled env's yaw command is
                # a closed-loop chase of a decaying heading error and enters the
                # yaw band only during the swing transient. Mixing it in pinned
                # rel_err_ema_yaw at 0.365, never near the 0.25 bar, freezing
                # cap_yaw at its floor.
                certifies & ~self.is_heading_env,
            ),
        ):
            err_a = (cmd_a - v_a).abs()
            mag_a = cmd_a.abs()
            # High-band threshold: 0.75*cap, floored at 0.5 so relative error
            # stays meaningful, CAPPED at 0.9*cap so the band stays reachable.
            # Without the ceiling an axis with cap <= 0.5 (e.g. cap_y at its 0.5
            # floor) has a threshold at or above its own cap: the band is never
            # entered, band_exposure pins at 0, and the cap never takes its exam.
            thr_a = torch.minimum(
                torch.clamp(0.75 * cap_a, min=0.5), 0.9 * cap_a
            )
            hi = (mag_a > thr_a) & ok
            # LOW band: slow but genuinely moving. The floor keeps out near-zero
            # commands; the ceiling keeps it disjoint from the high band at any cap.
            lo = (
                (mag_a > self.cfg.low_band_floor)
                & (mag_a < self.cfg.low_band_ceil)
                & ok
            )
            for tag, sel in (("band", hi), ("lo", lo)):
                self.metrics[f"{tag}_{name}_err"] += torch.where(sel, err_a, zero)
                self.metrics[f"{tag}_{name}_mag"] += torch.where(sel, mag_a, zero)
                self.metrics[f"{tag}_{name}_cnt"] += sel.float()


@dataclass(kw_only=True)
class XTerraVelocityCommandCfg(UniformVelocityCommandCfg):
    """``UniformVelocityCommandCfg`` bound to :class:`XTerraVelocityCommand`."""

    rel_probe_envs: float = 0.0
    """Fraction of non-standing envs commanded ABOVE their cap on one axis.

    Probe envs train but never certify (excluded from every band accumulator).
    0.0 disables the lane.
    """
    probe_gain: float = 1.2
    """Multiplicative reach of a probe command over the env's own cap."""
    probe_abs: float = 0.5
    """Absolute reach (m/s or rad/s) of a probe over the cap. The tighter of
    ``probe_gain*cap`` and ``cap+probe_abs`` wins, and the axis max clips both."""

    rel_atcap_envs: float = 0.0
    """Fraction of non-standing envs pinned to the TOP of the forward envelope
    each resample — ``+cap_x``, or the top ``atcap_band_frac`` slice of it.

    x only (the reverse edge does not ramp); y and yaw keep their sampled
    values. Unlike the probe lane these envs DO certify. 0.0 disables the lane."""
    atcap_band_frac: float = 0.0
    """Width of the at-cap lane as a FRACTION of ``cap_x``, sampled uniformly on
    ``[(1 - f) * cap_x, cap_x]``. 0.0 pins every lane env to the cap exactly.

    Every lane env still certifies at every ``f``: the band floor
    ``(1-f)*cap_x`` stays inside the high band ``|cmd_x| > max(0.75*cap_x, 0.5)``
    for any ``f <= 0.25``."""

    rel_lowspeed_envs: float = 0.0
    """Fraction of non-standing envs held in the SLOW band regardless of cap
    (the band thins out as the envelope widens). 0.0 disables the lane."""
    lowspeed_range: tuple[float, float] = (0.15, 0.5)
    """Commanded ``||cmd_xy||`` range for the low-speed lane (m/s)."""
    low_band_floor: float = 0.15
    """Lower edge of the LOW measurement band (below this a relative error is
    meaningless)."""
    low_band_ceil: float = 0.5
    """Upper edge of the LOW band [m/s] -- ABSOLUTE, not a fraction of the cap.
    Disjoint from the high band at every cap because that band carries its own
    0.5 absolute floor (``max(0.75*cap, 0.5)``)."""

    def build(self, env: ManagerBasedRlEnv) -> XTerraVelocityCommand:
        return XTerraVelocityCommand(self, env)


def upgrade_twist_command_cfg(env_cfg) -> None:
    """Swap an inherited ``UniformVelocityCommandCfg`` twist term for the XTerra
    subclass IN PLACE, preserving every configured field. The subclass's own
    fields (the probe lane) keep their defaults. Idempotent."""
    import dataclasses as _dc

    old = env_cfg.commands["twist"]
    if isinstance(old, XTerraVelocityCommandCfg):
        return
    env_cfg.commands["twist"] = XTerraVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in _dc.fields(old)}
    )


# --------------------------------------------------------------------------- #
# DHAV-Hy final design: lane draws, shaping and jitter primitives (CP 6.1, 7.1, #
# 7.2; RR 0.2, 2.5). Pure tensor functions, used by ``twofold_commands.py`` and #
# by the tests. Every number comes from ``curriculum_cfg.py``; the few the     #
# design leaves open are the module constants below, each citing its section.  #
# --------------------------------------------------------------------------- #

GRAVITY = 9.81                 # RR 0.2 notation
LANE_STANDING = -1             # xt_state ``lane`` value of a standing robot
STICKY_LANES = ("stop", "obstacle")
"""Lanes that span the whole episode (CP 7.1): the stop lane's first segment is fast and the stick snaps to zero
at the next target; obstacle robots were placed on an obstacle tile at reset and keep practising there. A robot
that drew one of them at its episode's first target continues it at the next target; the other robots draw from
the table without these lanes, renormalised, so the measured share of every lane per new target is the table's."""
CMD_JITTER_SMOOTH = 0.5
"""CP 6.1 "lightly smoothed": each step the jitter offset moves this fraction of the way to a fresh uniform draw
(EMA, alpha = 0.5). The offset stays inside the +-0.05 / +-2 % bounds. Not a CP number: listed in the WP4
report as an open value."""
STOP_CMD_EPS = 0.1             # RR 0.2 (D16): a stop starts when the planar command drops below 0.1 m/s
TURN_CMD_EPS = 0.1             # RR 2.5: "no turn command" = |w_c| < 0.1
LATCH_YAW_RATE = 0.1           # RR 2.5 (D14): psi_ref latches once also |w_z| < 0.1
W_STAR_GAIN = 0.5              # RR 2.5: w* = clamp(-0.5 wrap(psi - psi_ref), -0.15, 0.15)
W_STAR_MAX = 0.15


def _C():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import curriculum_cfg as C

    return C


def lane_names() -> tuple[str, ...]:
    """``LANES`` + the two episode-start lanes: ids ``len(LANES)`` (dash) and ``len(LANES) + 1`` (full-stick)."""
    return tuple(_C().LANES) + ("dash", "full_stick")


def lane_dash_id() -> int:
    return len(_C().LANES)


def lane_full_stick_id() -> int:
    return len(_C().LANES) + 1


def lane_table(stage: str, exclude: tuple[str, ...] = ()) -> torch.Tensor:
    """[len(LANES)] probabilities of the moving lanes in ``stage`` (CP 7.1), ``exclude``d lanes renormalised away."""
    C = _C()
    p = torch.tensor([float(C.LANE_SHARES[stage].get(n, 0.0)) if n not in exclude else 0.0 for n in C.LANES])
    s = float(p.sum())
    return p / s if s > 0 else p


def sticky_share(stage: str) -> float:
    C = _C()
    return sum(float(C.LANE_SHARES[stage].get(n, 0.0)) for n in STICKY_LANES) / 100.0


def draw_lanes(stage: str, prev_lane: torch.Tensor | None, device, generator: torch.Generator | None = None,
               n: int | None = None) -> torch.Tensor:
    """One lane per robot for its new target (CP 7.1): ``-1`` standing, else an index into ``LANES``.

    ``prev_lane is None``: an episode's first target -- standing with ``STANDING_SHARE[stage]``, else one draw
    from the stage table. Otherwise (``prev_lane`` = the lane each robot drew for its previous target): robots
    whose previous lane is sticky continue it; the others stand with ``p / (1 - q)`` (``q`` = expected sticky
    fraction of all robots) and otherwise draw from the table without the sticky lanes, renormalised."""
    C = _C()
    p_st = float(C.STANDING_SHARE[stage])
    if prev_lane is None:
        assert n is not None
        stand = torch.rand(n, device=device, generator=generator) < p_st
        probs = lane_table(stage).to(device)
        lane = torch.multinomial(probs, n, replacement=True, generator=generator)
        return torch.where(stand, torch.full_like(lane, LANE_STANDING), lane)
    n = prev_lane.numel()
    sticky_ids = torch.tensor([C.LANES.index(s) for s in STICKY_LANES], device=device)
    keep = (prev_lane.unsqueeze(1) == sticky_ids.unsqueeze(0)).any(dim=1)
    q = (1.0 - p_st) * sticky_share(stage)
    stand = torch.rand(n, device=device, generator=generator) < p_st / max(1.0 - q, 1e-6)
    probs = lane_table(stage, exclude=STICKY_LANES).to(device)
    if float(probs.sum()) > 0:
        lane = torch.multinomial(probs, n, replacement=True, generator=generator)
    else:
        lane = torch.full((n,), C.LANES.index("uniform"), device=device, dtype=torch.long)
    lane = torch.where(stand, torch.full_like(lane, LANE_STANDING), lane)
    return torch.where(keep, prev_lane, lane)


def episode_start_kind(stage: str, n: int, device, generator: torch.Generator | None = None
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """(dash, full_stick) bool[n] for episode starts (CP 7.1: % of episode starts; they replace the first
    target, whatever lane the robot drew)."""
    C = _C()
    u = torch.rand(n, device=device, generator=generator)
    fs = float(C.FULL_STICK_SHARE.get(stage, C.FULL_STICK_SHARE_DEFAULT))
    dash = u < C.DASH_SHARE
    full = ~dash & (u < C.DASH_SHARE + fs)
    return dash, full


def lat_acc_budget(mu_min: torch.Tensor) -> torch.Tensor:
    """CP 7.2 / rule 7: a_lat = min(3.0, 0.9 mu_min g) per robot."""
    C = _C()
    return torch.clamp(C.TURN_MU_FRAC * mu_min * GRAVITY, max=C.TURN_LAT_ACC)


def turn_rate_limit(vx: torch.Tensor, mu_min: torch.Tensor) -> torch.Tensor:
    """|w_z| limit: clip(a_lat / |vx|, 0.3, 2.0) (CP 7.2), the deploy wrapper's formula with this robot's a_lat."""
    from xterra_loco.deploy.wrapper import turn_limit

    C = _C()
    lo, hi = C.TURN_LIMIT_CLIP
    return turn_limit(vx, lat_acc_budget(mu_min), float(lo), float(hi))


def sideways_fade(vx: torch.Tensor) -> torch.Tensor:
    """CP 7.2: clip(1 - (|vx| - 1.5) / 2.0, 0.2, 1)."""
    C = _C()
    full_below, width, floor = C.SIDEWAYS_FADE
    return torch.clamp(1.0 - (vx.abs() - full_below) / width, min=floor, max=1.0)


def jitter_step(j_abs: torch.Tensor, j_rel: torch.Tensor, generator: torch.Generator | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance the smoothed jitter offsets one step (CP 6.1: +-0.05 plus +-2 %, lightly smoothed)."""
    C = _C()
    a = CMD_JITTER_SMOOTH
    u1 = (torch.rand(j_abs.shape, device=j_abs.device, generator=generator) * 2.0 - 1.0) * C.CMD_JITTER_ABS
    u2 = (torch.rand(j_rel.shape, device=j_rel.device, generator=generator) * 2.0 - 1.0) * C.CMD_JITTER_REL
    return (1.0 - a) * j_abs + a * u1, (1.0 - a) * j_rel + a * u2


def apply_jitter(cmd: torch.Tensor, j_abs: torch.Tensor, j_rel: torch.Tensor) -> torch.Tensor:
    """The command the actor observes: ``cmd + j_abs + j_rel cmd``, then the dead band: any axis inside +-0.05
    reads exactly 0 (CP 6.1)."""
    C = _C()
    out = cmd + j_abs + j_rel * cmd
    return torch.where(out.abs() <= C.CMD_DEAD_BAND, torch.zeros_like(out), out)


def stop_profile_step(cmd_xy: torch.Tensor, v_xy: torch.Tensor, below_prev: torch.Tensor, v0: torch.Tensor,
                      elapsed: torch.Tensor, u_hat: torch.Tensor, dt: float
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                                 torch.Tensor]:
    """RR 0.2 (D16) stop profile, one step. From the step the planar command drops below 0.1 m/s from a speed
    ``v0`` (the robot's planar speed then) the tracking target is ``max(0, v0 - 3 (t - t0)) u_hat`` along the
    direction of travel at ``t0``, until it reaches zero or the command rises again.

    Returns ``(v_ref_xy, stopping, below, v0, elapsed, u_hat, profile)``; ``profile`` [B] is the profile speed
    (0 when no stop is running), which ``stopping_speed`` (RR 3.1) compares ``|v_xy|`` with."""
    C = _C()
    below = cmd_xy.norm(dim=1) < STOP_CMD_EPS
    start = below & ~below_prev
    speed = v_xy.norm(dim=1)
    v0 = torch.where(start, speed, torch.where(below, v0, torch.zeros_like(v0)))
    u_new = v_xy / speed.clamp(min=1e-6).unsqueeze(1)
    u_hat = torch.where(start.unsqueeze(1), u_new, u_hat)
    elapsed = torch.where(start, torch.zeros_like(elapsed), torch.where(below, elapsed + dt, torch.zeros_like(elapsed)))
    profile = torch.where(below, torch.clamp(v0 - C.DEPLOY_BRAKE * elapsed, min=0.0), torch.zeros_like(v0))
    stopping = below & (profile > 0.0)
    v_ref = torch.where(stopping.unsqueeze(1), profile.unsqueeze(1) * u_hat, cmd_xy)
    return v_ref, stopping, below, v0, elapsed, u_hat, profile


def corrective_yaw_target(psi: torch.Tensor, psi_ref: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """RR 2.5 (D14): w* = clamp(-0.5 wrap(psi - psi_ref), -0.15, 0.15); 0 until psi_ref has latched."""
    from xterra_loco.deploy.wrapper import wrap_to_pi

    w = torch.clamp(-W_STAR_GAIN * wrap_to_pi(psi - psi_ref), min=-W_STAR_MAX, max=W_STAR_MAX)
    return torch.where(valid, w, torch.zeros_like(w))


def build_pose_command_cfg(default_height: float | None = None) -> UniformBasePoseCommandCfg:
    """The ``base_pose`` command held at exactly zero (CP 7.2, v2.3): its three observation slots stay in the
    60-d frame as zeros. ``default_height`` is informational (deploy.yaml ``pose_command.nominal_height``)."""
    C = _C()
    cfg = UniformBasePoseCommandCfg(
        resampling_time_range=(C.EPISODE_S, C.EPISODE_S), debug_vis=False, height_sensor_name=None,
        default_height=float(C.STANCE_BASE_HEIGHT if default_height is None else default_height),
        rel_default_envs=1.0, rel_level_envs=1.0,
    )
    cfg.ranges.height = (0.0, 0.0)
    cfg.ranges.pitch = (0.0, 0.0)
    cfg.ranges.roll = (0.0, 0.0)
    return cfg
