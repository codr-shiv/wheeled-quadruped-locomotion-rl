"""Multi-signal physical fall detector with persistence and recovery hysteresis.

Classifications emitted in event logs and final rollout summaries:
  - TRANSIENT_INSTABILITY : brief tilt/rate excursion that settles back
  - NEAR_FALL             : severe tilt/height/support-loss excursion without confirmed fall
  - RECOVERED             : returned to stable stance band and held >= recover_hold_s
  - FALL_CONFIRMED        : irreversible confirmed fall (never reclassified as RECOVERED)
  - UNRECOVERABLE         : ended episode unstable without meeting recovery hysteresis
  - NOMINAL               : no instability or fall events occurred
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from .thresholds import ThresholdConfig

FALL_CONFIRMED = "FALL_CONFIRMED"
UNRECOVERABLE = "UNRECOVERABLE"
NEAR_FALL = "NEAR_FALL"
TRANSIENT_INSTABILITY = "TRANSIENT_INSTABILITY"
RECOVERED = "RECOVERED"
NOMINAL = "NOMINAL"


@dataclass
class FallEvent:
    scenario_id: str
    seed: int
    classification: str
    t_onset: float
    t_end: float
    peak_tilt_deg: float
    min_height_m: float
    peak_ang_rate_rad_s: float
    trigger_signals: list[str]
    robot_state: dict[str, Any]
    recovered: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class FallDetector:
    """Stateful multi-signal fall and recovery detector."""

    def __init__(self, scenario_id: str, seed: int, cfg: ThresholdConfig) -> None:
        self.scenario_id = scenario_id
        self.seed = seed
        self.cfg = cfg

        self._hard_tilt_deg = float(cfg.val("fall_hard_tilt_deg"))
        self._hard_tilt_persist = float(cfg.val("fall_hard_tilt_persist_s"))
        self._sev_tilt_deg = float(cfg.val("fall_severe_tilt_deg"))
        self._sev_tilt_persist = float(cfg.val("fall_severe_tilt_persist_s"))
        self._low_z = float(cfg.val("fall_low_height_m"))
        self._low_z_persist = float(cfg.val("fall_low_height_persist_s"))
        self._grace_s = float(cfg.val("fall_settle_grace_s"))

        self._near_tilt = float(cfg.val("near_fall_tilt_deg"))
        self._near_z = float(cfg.val("near_fall_height_m"))
        self._inst_tilt = float(cfg.val("instability_tilt_deg"))
        self._inst_rate = float(cfg.val("instability_ang_rate_rad_s"))

        self._rec_tilt = float(cfg.val("recover_tilt_deg"))
        self._rec_z = float(cfg.val("recover_height_min_m"))
        self._rec_rate = float(cfg.val("recover_ang_rate_rad_s"))
        self._rec_hold = float(cfg.val("recover_hold_s"))
        self._slope_margin_deg = float(cfg.val("slope_terrain_align_margin_deg"))

        # Timers
        self._t_hard = 0.0
        self._t_sev = 0.0
        self._t_low_z = 0.0
        self._t_support_loss = 0.0
        self._t_recover = 0.0

        # Latched state
        self.fall_confirmed = False
        self.t_fall: float | None = None
        self.fall_reason = ""
        self.fall_signals: list[str] = []

        self.ever_near_fall = False
        self.ever_unstable = False
        self._in_episode = False
        self._ep_kind = TRANSIENT_INSTABILITY
        self._ep_t0 = 0.0
        self._ep_peak_tilt = 0.0
        self._ep_min_z = float("inf")
        self._ep_peak_rate = 0.0
        self._ep_signals: set[str] = set()
        self._ep_state: dict[str, Any] = {}
        self.events: list[FallEvent] = []

        # Track lifetime extrema
        self.peak_tilt_deg = 0.0
        self.peak_terrain_tilt_deg = 0.0
        self.peak_gravity_tilt_deg = 0.0
        self.support_slope_deg = 0.0
        self.min_height_m = float("inf")

    def update(
        self,
        sim_t: float,
        dt: float,
        roll_deg: float,
        pitch_deg: float,
        tilt_grav_deg: float,
        base_z_m: float,
        ang_rate_xy_rad_s: float,
        n_wheels_grounded: int,
        cg_margin_m: float,
        trunk_critical_contact: bool,
        robot_state: dict[str, Any],
        terrain_tilt_deg: float | None = None,
        support_slope_deg: float = 0.0,
    ) -> bool:
        """Advance detector by dt seconds. Returns True if FALL_CONFIRMED is latched."""
        eff_terrain_tilt = float(terrain_tilt_deg) if terrain_tilt_deg is not None else max(abs(roll_deg), abs(pitch_deg))
        eff_grav_tilt = float(tilt_grav_deg)
        tilt_deg = max(eff_terrain_tilt, eff_grav_tilt)
        on_inclined_support = float(support_slope_deg) > 1.0
        self.support_slope_deg = max(self.support_slope_deg, float(support_slope_deg))
        self.peak_terrain_tilt_deg = max(self.peak_terrain_tilt_deg, eff_terrain_tilt)
        self.peak_gravity_tilt_deg = max(self.peak_gravity_tilt_deg, eff_grav_tilt)
        self.peak_tilt_deg = max(self.peak_tilt_deg, tilt_deg)
        self.min_height_m = min(self.min_height_m, base_z_m)

        # Once a fall is confirmed, NEVER clear or downgrade it to RECOVERED.
        if self.fall_confirmed:
            return True

        if sim_t < self._grace_s:
            return False

        # 1. Confirmation timers
        self._t_hard = self._t_hard + dt if tilt_deg >= self._hard_tilt_deg else 0.0
        self._t_sev = self._t_sev + dt if tilt_deg >= self._sev_tilt_deg else 0.0
        self._t_low_z = self._t_low_z + dt if base_z_m < self._low_z else 0.0
        support_lost = n_wheels_grounded == 0 and cg_margin_m < -0.05 and tilt_deg >= 40.0
        self._t_support_loss = self._t_support_loss + dt if support_lost else 0.0

        confirm_signals: list[str] = []
        if self._t_hard >= self._hard_tilt_persist:
            confirm_signals.append(f"hard_tilt>={self._hard_tilt_deg:.0f}deg({tilt_deg:.1f}deg)")
        if self._t_sev >= self._sev_tilt_persist:
            confirm_signals.append(f"severe_tilt>={self._sev_tilt_deg:.0f}deg_for_{self._t_sev:.2f}s")
        if self._t_low_z >= self._low_z_persist or (base_z_m < self._low_z and tilt_deg >= 35.0):
            confirm_signals.append(f"low_height<{self._low_z:.2f}m({base_z_m:.2f}m)")
        if trunk_critical_contact:
            confirm_signals.append("trunk_critical_impact")
        if self._t_support_loss >= 0.30:
            confirm_signals.append("unrecoverable_support_loss")

        if confirm_signals:
            self.fall_confirmed = True
            self.t_fall = sim_t
            self.fall_signals = confirm_signals
            self.fall_reason = confirm_signals[0]
            self.ever_near_fall = True
            self.ever_unstable = True
            self.events.append(
                FallEvent(
                    scenario_id=self.scenario_id,
                    seed=self.seed,
                    classification=FALL_CONFIRMED,
                    t_onset=round(self._ep_t0 if self._in_episode else sim_t, 4),
                    t_end=round(sim_t, 4),
                    peak_tilt_deg=round(max(self._ep_peak_tilt, tilt_deg), 2),
                    min_height_m=round(min(self._ep_min_z, base_z_m), 4),
                    peak_ang_rate_rad_s=round(max(self._ep_peak_rate, ang_rate_xy_rad_s), 3),
                    trigger_signals=confirm_signals,
                    robot_state=dict(robot_state),
                    recovered=False,
                )
            )
            self._in_episode = False
            return True

        # 2. Near-fall & transient instability tracking
        # On an inclined support surface (e.g. 25 deg ramp), the stable equilibrium envelope
        # spans the cone between the terrain surface normal (standing perpendicular to ramp ->
        # terrain_tilt ~ 0, gravity_tilt ~ slope) and vertical gravity (leaning into the slope ->
        # gravity_tilt ~ 0, terrain_tilt ~ slope). Evaluate deviation from that cone via
        # min(terrain_tilt, gravity_tilt) + COM support margin, while keeping strict near-fall
        # (35 deg) & hard/severe fall confirmation (50/70 deg) completely intact.
        grav_near_thresh = (
            max(self._near_tilt, float(support_slope_deg) + self._slope_margin_deg)
            if on_inclined_support
            else self._near_tilt
        )
        stab_tilt_deg = min(eff_terrain_tilt, eff_grav_tilt) if on_inclined_support else tilt_deg
        is_near_fall = (
            eff_terrain_tilt >= self._near_tilt
            or eff_grav_tilt >= grav_near_thresh
            or base_z_m < self._near_z
            or (n_wheels_grounded == 0 and cg_margin_m < -0.04)
        )
        support_compromised = on_inclined_support and cg_margin_m < 0.0 and (
            stab_tilt_deg >= 15.0 or base_z_m < self._rec_z
        )
        is_unstable = (
            is_near_fall
            or stab_tilt_deg >= self._inst_tilt
            or ang_rate_xy_rad_s >= self._inst_rate
            or support_compromised
        )

        if is_unstable:
            self._t_recover = 0.0
            self.ever_unstable = True
            if is_near_fall:
                self.ever_near_fall = True
            if not self._in_episode:
                self._in_episode = True
                self._ep_kind = NEAR_FALL if is_near_fall else TRANSIENT_INSTABILITY
                self._ep_t0 = sim_t
                self._ep_peak_tilt = stab_tilt_deg
                self._ep_min_z = base_z_m
                self._ep_peak_rate = ang_rate_xy_rad_s
                self._ep_signals = set()
                self._ep_state = dict(robot_state)
            else:
                if is_near_fall:
                    self._ep_kind = NEAR_FALL
                self._ep_peak_tilt = max(self._ep_peak_tilt, stab_tilt_deg)
                self._ep_min_z = min(self._ep_min_z, base_z_m)
                self._ep_peak_rate = max(self._ep_peak_rate, ang_rate_xy_rad_s)

            if is_near_fall and (eff_terrain_tilt >= self._near_tilt or eff_grav_tilt >= grav_near_thresh):
                self._ep_signals.add(f"tilt>={self._near_tilt:.0f}deg")
            elif stab_tilt_deg >= self._inst_tilt:
                self._ep_signals.add(f"slope_cone_tilt>={self._inst_tilt:.0f}deg" if on_inclined_support else f"tilt>={self._inst_tilt:.0f}deg")
            if support_compromised:
                self._ep_signals.add("slope_support_cg_negative")
            if base_z_m < self._near_z:
                self._ep_signals.add(f"height<{self._near_z:.2f}m")
            if ang_rate_xy_rad_s >= self._inst_rate:
                self._ep_signals.add(f"ang_rate>={self._inst_rate:.1f}")
            if n_wheels_grounded == 0 and cg_margin_m < -0.04:
                self._ep_signals.add("airborne_cg_out")
        elif self._in_episode:
            # Check hysteresis recovery band
            in_calm = (
                stab_tilt_deg <= self._rec_tilt
                and eff_terrain_tilt < self._near_tilt
                and eff_grav_tilt < grav_near_thresh
                and base_z_m >= self._rec_z
                and ang_rate_xy_rad_s <= self._rec_rate
                and n_wheels_grounded >= 2
                and (not on_inclined_support or cg_margin_m >= 0.0)
            )
            self._t_recover = self._t_recover + dt if in_calm else 0.0
            if self._t_recover >= self._rec_hold:
                # Emit the instability/near-fall episode and RECOVERED record
                self.events.append(
                    FallEvent(
                        scenario_id=self.scenario_id,
                        seed=self.seed,
                        classification=self._ep_kind,
                        t_onset=round(self._ep_t0, 4),
                        t_end=round(sim_t - self._rec_hold, 4),
                        peak_tilt_deg=round(self._ep_peak_tilt, 2),
                        min_height_m=round(self._ep_min_z, 4),
                        peak_ang_rate_rad_s=round(self._ep_peak_rate, 3),
                        trigger_signals=sorted(self._ep_signals),
                        robot_state=self._ep_state,
                        recovered=True,
                    )
                )
                self.events.append(
                    FallEvent(
                        scenario_id=self.scenario_id,
                        seed=self.seed,
                        classification=RECOVERED,
                        t_onset=round(self._ep_t0, 4),
                        t_end=round(sim_t, 4),
                        peak_tilt_deg=round(self._ep_peak_tilt, 2),
                        min_height_m=round(self._ep_min_z, 4),
                        peak_ang_rate_rad_s=round(self._ep_peak_rate, 3),
                        trigger_signals=sorted(self._ep_signals),
                        robot_state=dict(robot_state),
                        recovered=True,
                    )
                )
                self._in_episode = False
                self._t_recover = 0.0

        return False

    def finalize(self, sim_t: float, robot_state: dict[str, Any]) -> dict[str, Any]:
        """Resolve end-of-episode classification (handles open instability as UNRECOVERABLE)."""
        if self.fall_confirmed:
            final_cls = FALL_CONFIRMED
        elif self._in_episode:
            # Ended while still unstable or without holding recovery hysteresis
            final_cls = UNRECOVERABLE
            self.events.append(
                FallEvent(
                    scenario_id=self.scenario_id,
                    seed=self.seed,
                    classification=UNRECOVERABLE,
                    t_onset=round(self._ep_t0, 4),
                    t_end=round(sim_t, 4),
                    peak_tilt_deg=round(self._ep_peak_tilt, 2),
                    min_height_m=round(self._ep_min_z, 4),
                    peak_ang_rate_rad_s=round(self._ep_peak_rate, 3),
                    trigger_signals=sorted(self._ep_signals),
                    robot_state=dict(robot_state),
                    recovered=False,
                )
            )
        elif self.ever_near_fall or self.ever_unstable:
            final_cls = RECOVERED
        else:
            final_cls = NOMINAL

        return {
            "final_classification": final_cls,
            "fall_confirmed": self.fall_confirmed,
            "unrecoverable": final_cls == UNRECOVERABLE,
            "had_near_fall": self.ever_near_fall,
            "had_transient_instability": self.ever_unstable,
            "recovered": final_cls == RECOVERED,
            "t_fall": round(self.t_fall, 3) if self.t_fall is not None else None,
            "fall_reason": self.fall_reason,
            "fall_signals": self.fall_signals,
            "peak_tilt_deg": round(self.peak_tilt_deg, 2),
            "peak_terrain_tilt_deg": round(self.peak_terrain_tilt_deg, 2),
            "peak_gravity_tilt_deg": round(self.peak_gravity_tilt_deg, 2),
            "support_slope_deg": round(self.support_slope_deg, 2),
            "min_height_m": round(self.min_height_m, 4) if math.isfinite(self.min_height_m) else None,
            "events": [e.to_dict() for e in self.events],
        }

