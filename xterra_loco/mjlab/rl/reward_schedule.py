"""Critic warm-up and reward-weight ramp whenever a reward term is added or re-weighted (plan section 4.9).

A new term changes the return. A warm-started critic still predicts the old return, so the first advantages are
biased and the actor is pushed by critic error (the ~50-iteration transient at run-1 stage starts). Every *event*
(a stage start that adds / re-weights terms, or an unlock such as the heading-drift terms) therefore runs:

1. **critic-only phase**: the actor is frozen and only the value function is updated, for at least ``iters`` (50)
   iterations and until the value loss is back within ``value_loss_ratio`` (1.5) x its level before the change, at
   most ``max_iters`` (150; then it goes on and says so). The event's terms stay at their OLD weight (0 for a new term)
   during this phase, so the critic absorbs the rest of the change (new terrain, payload, DR) first;
2. **weight ramp**: the event's terms then ramp linearly from the old to the new weight over ``ramp_iters`` (200)
   iterations while the actor trains normally.

*Gated* terms (``heading_drift``, ``lateral_drift``) carry weight 0 until the env's unlock flag
(``_xt_speed_drift_unlock`` >= 0, set by the ``drift_unlock`` curriculum term) appears; the unlock is an event.

The schedule is plain data stored on the env as ``_xt_speed_reward_sched`` (the ``_xt_speed`` prefix makes the runner
save it in every checkpoint and restore it on resume and on a carried warm start). This module has no torch / env
dependency so it is unit-tested directly (tests/test_reward_schedule.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

STATE_ATTR = "_xt_speed_reward_sched"
UNLOCK_ATTR = "_xt_speed_drift_unlock"


@dataclass
class WarmupCfg:
    iters: int = 50
    max_iters: int = 150
    value_loss_ratio: float = 1.5
    ramp_iters: int = 200
    history: int = 50          # iterations of value loss averaged for the pre-change level

    @classmethod
    def from_dict(cls, d: dict | None) -> "WarmupCfg":
        d = dict(d or {})
        return cls(**{k: type(getattr(cls, k))(v) for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Event:
    terms: dict[str, list[float]]        # name -> [w_from, w_to]
    start: int                           # iteration the critic-only phase starts
    reason: str = ""
    ref_vl: float | None = None          # value loss before the change (None: unknown -> minimum length only)
    warm_end: int | None = None          # first iteration after the critic-only phase
    capped: bool = False                 # the critic-only phase hit max_iters

    def to_dict(self) -> dict:
        return {"terms": {k: list(v) for k, v in self.terms.items()}, "start": self.start, "reason": self.reason,
                "ref_vl": self.ref_vl, "warm_end": self.warm_end, "capped": self.capped}

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        return cls(terms={k: [float(v[0]), float(v[1])] for k, v in d["terms"].items()}, start=int(d["start"]),
                   reason=d.get("reason", ""), ref_vl=d.get("ref_vl"), warm_end=d.get("warm_end"),
                   capped=bool(d.get("capped", False)))


@dataclass
class RewardSchedule:
    cfg: WarmupCfg
    full: dict[str, float]                       # each term's configured (target) weight
    gated: tuple[str, ...] = ()
    it: int = 0
    events: list[Event] = field(default_factory=list)
    released: list[str] = field(default_factory=list)   # gated terms already handed to an event
    vl_hist: list[float] = field(default_factory=list)
    log: list[str] = field(default_factory=list)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"it": self.it, "events": [e.to_dict() for e in self.events], "released": list(self.released),
                "vl_hist": list(self.vl_hist[-self.cfg.history:])}

    def load_dict(self, d: dict | None) -> None:
        if not d:
            return
        self.it = int(d.get("it", 0))
        self.events = [Event.from_dict(e) for e in d.get("events", [])]
        self.released = list(d.get("released", []))
        self.vl_hist = [float(x) for x in d.get("vl_hist", [])]

    # ------------------------------------------------------------------ events
    def ref_value_loss(self) -> float | None:
        h = [x for x in self.vl_hist[-self.cfg.history:] if math.isfinite(x)]
        return sum(h) / len(h) if h else None

    def add_event(self, terms: dict[str, list[float]], reason: str, ref_vl: float | None = None) -> Event | None:
        terms = {k: [float(a), float(b)] for k, (a, b) in terms.items() if abs(float(a) - float(b)) > 1e-12}
        if not terms:
            return None
        ev = Event(terms=terms, start=self.it, reason=reason,
                   ref_vl=ref_vl if ref_vl is not None else self.ref_value_loss())
        self.events.append(ev)
        self.log.append(f"[reward-schedule] it {self.it}: {reason}: critic warm-up, then ramp "
                        + ", ".join(f"{k} {a:g}->{b:g}" for k, (a, b) in terms.items()))
        return ev

    def stage_start(self, donor: dict[str, float] | None) -> Event | None:
        """Warm start: every term that is new or re-weighted vs the donor checkpoint's weights (gated terms excluded:
        they enter through their unlock). ``donor`` None = fresh start (nothing to warm)."""
        if donor is None:
            return None
        terms = {k: [float(donor.get(k, 0.0)), w] for k, w in self.full.items()
                 if k not in self.gated and abs(float(donor.get(k, 0.0)) - w) > 1e-12}
        return self.add_event(terms, "stage start (new / re-weighted terms vs the donor)")

    def check_unlock(self, unlocked: bool) -> Event | None:
        if not unlocked:
            return None
        todo = [k for k in self.gated if k in self.full and k not in self.released]
        if not todo:
            return None
        self.released.extend(todo)
        return self.add_event({k: [0.0, self.full[k]] for k in todo}, "drift terms unlocked")

    # ------------------------------------------------------------------ per iteration
    def in_warmup(self) -> bool:
        return any(e.warm_end is None for e in self.events)

    def weights(self) -> dict[str, float]:
        """Weight of every scheduled term at the current iteration (terms not listed keep their configured weight)."""
        out: dict[str, float] = {}
        for k in self.gated:
            if k in self.full and k not in self.released:
                out[k] = 0.0
        for e in self.events:
            for k, (a, b) in e.terms.items():
                if e.warm_end is None:
                    out[k] = a
                else:
                    f = min(1.0, max(0.0, (self.it - e.warm_end) / max(1, self.cfg.ramp_iters)))
                    out[k] = a + (b - a) * f
        return out

    def scales(self) -> dict[str, float]:
        w = self.weights()
        return {k: (w[k] / self.full[k] if self.full.get(k) else 0.0) for k in w}

    def after_update(self, value_loss: float) -> None:
        """Record this iteration's value loss, close finished critic-only phases, advance the iteration."""
        c = self.cfg
        if math.isfinite(value_loss):
            if not self.in_warmup():
                self.vl_hist.append(float(value_loss))
                self.vl_hist = self.vl_hist[-c.history:]
        nxt = self.it + 1
        for e in self.events:
            if e.warm_end is not None:
                continue
            n = nxt - e.start
            ok = e.ref_vl is None or (math.isfinite(value_loss) and value_loss <= c.value_loss_ratio * e.ref_vl)
            if n >= c.iters and ok:
                e.warm_end = nxt
                self.log.append(f"[reward-schedule] it {nxt}: critic warm-up done ({n} it, value loss "
                                f"{value_loss:.4g} vs ref {e.ref_vl}); ramp {c.ramp_iters} it")
            elif n >= c.max_iters:
                e.warm_end, e.capped = nxt, True
                self.log.append(f"[reward-schedule] it {nxt}: critic warm-up CAPPED at {n} it (value loss "
                                f"{value_loss:.4g} vs {c.value_loss_ratio} x ref {e.ref_vl}); going on")
        self.it = nxt
        # forget events whose ramp finished long ago (their terms are at the target weight)
        self.events = [e for e in self.events
                       if e.warm_end is None or self.it - e.warm_end <= c.ramp_iters + 1]


__all__ = ["RewardSchedule", "WarmupCfg", "Event", "STATE_ATTR", "UNLOCK_ATTR"]
