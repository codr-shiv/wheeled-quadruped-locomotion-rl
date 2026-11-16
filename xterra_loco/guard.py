"""SPEED_PLAN R0.5 — refuse to run if xTerra's official robot description changed.

Every training, evaluation and export entry point calls :func:`assert_official_assets`
before doing anything else. The check is pure file hashing against
``official_assets_manifest.json`` (generated once from xTerra commit b206469,
tree 0856d00). It never calls git (decision D14).

It also provides :func:`assert_deploy_matches_constants`, which checks that a
``deploy.yaml`` describes exactly the official actuator envelope (stiffness,
damping, effort, saturation and velocity limits from ``dhav1w_constants.py``).

Rules enforced here are the plan's non-negotiables R0.1/R0.5: the robot's
physical parameters are never changed — not in training, not in evaluation.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from pathlib import Path

_PKG = Path(__file__).resolve().parent
ASSET_DIR = _PKG / "mjlab" / "assets" / "dhav1w"
MANIFEST = _PKG / "official_assets_manifest.json"

# Files the official evaluator itself generates into the asset folder (gitignored
# scene variants written by scripts/_scene_builder.py). They are not part of the
# robot description and are allowed to exist.
_GENERATED_OK = ("xmls/scene_*.xml",)
_IGNORED_DIRS = ("__pycache__",)


class OfficialAssetsModified(RuntimeError):
    """Raised when the official robot description does not match the manifest."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_official_assets(asset_dir: Path | str = ASSET_DIR) -> list[str]:
    """Return a list of problems (empty when the assets are exactly official)."""
    asset_dir = Path(asset_dir)
    manifest = json.loads(MANIFEST.read_text())
    expected: dict[str, str] = manifest["files"]
    problems: list[str] = []
    for rel, digest in expected.items():
        p = asset_dir / rel
        if not p.is_file():
            problems.append(f"missing official file: {rel}")
            continue
        got = _sha256(p)
        if got != digest:
            problems.append(f"modified official file: {rel} (sha256 {got[:12]} != {digest[:12]})")
    for p in asset_dir.rglob("*"):
        if not p.is_file() or any(d in p.parts for d in _IGNORED_DIRS):
            continue
        rel = str(p.relative_to(asset_dir))
        if rel in expected:
            continue
        if any(fnmatch.fnmatch(rel, pat) for pat in _GENERATED_OK):
            continue
        problems.append(f"unexpected file in the official asset folder: {rel}")
    return problems


def assert_official_assets(asset_dir: Path | str = ASSET_DIR, *, quiet: bool = False) -> None:
    """Raise :class:`OfficialAssetsModified` unless the assets are exactly official.

    ``XT_SKIP_ASSET_GUARD=1`` is deliberately NOT supported: the rule has no
    exception (SPEED_PLAN §0.1).
    """
    problems = check_official_assets(asset_dir)
    if problems:
        raise OfficialAssetsModified(
            "Official robot description does not match xTerra commit b206469 "
            "(SPEED_PLAN R0.5). Refusing to run.\n  " + "\n  ".join(problems)
        )
    if not quiet and not os.environ.get("XT_GUARD_QUIET"):
        print(f"[guard] official robot assets verified ({MANIFEST.name}, "
              f"{len(json.loads(MANIFEST.read_text())['files'])} files)")


def official_actuator_envelope() -> dict[str, dict[str, float]]:
    """The official per-joint-group actuator values, read from the constants."""
    from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as c

    return {
        "hip": dict(stiffness=c.STIFFNESS_HIP, damping=c.DAMPING_HIP, effort=c.EFFORT_HIP,
                    saturation=c.EFFORT_HIP, velocity_limit=c.HIP_NO_LOAD_SPEED),
        "thigh": dict(stiffness=c.STIFFNESS_HIP, damping=c.DAMPING_HIP, effort=c.EFFORT_HIP,
                      saturation=c.EFFORT_HIP, velocity_limit=c.HIP_NO_LOAD_SPEED),
        "calf": dict(stiffness=c.STIFFNESS_KNEE, damping=c.DAMPING_KNEE, effort=c.EFFORT_KNEE,
                     saturation=c.EFFORT_KNEE, velocity_limit=c.KNEE_NO_LOAD_SPEED),
        "wheel": dict(stiffness=0.0, damping=c.WHEEL_DAMPING, effort=c.EFFORT_WHEEL,
                      saturation=c.WHEEL_SATURATION_EFFORT, velocity_limit=c.WHEEL_NO_LOAD_SPEED),
    }


def deploy_actuator_mismatches(data: dict, *, rtol: float = 1e-5) -> list[str]:
    """Compare a parsed deploy.yaml (schema v2) with the official constants.

    deploy.yaml carries per-joint lists aligned with ``joint_names``:
    ``stiffness``, ``damping``, ``effort_limit`` and ``actuator.saturation_effort``
    / ``actuator.velocity_limit``.
    """
    env = official_actuator_envelope()
    names = data.get("joint_names") or []
    fields = {
        "stiffness": data.get("stiffness"),
        "damping": data.get("damping"),
        "effort": data.get("effort_limit"),
        "saturation": (data.get("actuator") or {}).get("saturation_effort"),
        "velocity_limit": (data.get("actuator") or {}).get("velocity_limit"),
    }
    bad: list[str] = []
    if len(names) != 16:
        bad.append(f"joint_names has {len(names)} entries, expected 16")
    for field, values in fields.items():
        if values is None:
            bad.append(f"missing field {field}")
            continue
        if len(values) != len(names):
            bad.append(f"{field} has {len(values)} entries for {len(names)} joints")
            continue
        for joint, val in zip(names, values):
            group = next((g for g in ("hip", "thigh", "calf", "wheel") if f"_{g}_joint" in joint), None)
            if group is None:
                bad.append(f"unknown joint {joint}")
                continue
            want = float(env[group][field])
            if abs(float(val) - want) > rtol * max(1.0, abs(want)):
                bad.append(f"{field}[{joint}] = {val} (official {want})")
    return bad


def assert_deploy_matches_constants(deploy_yaml: Path | str) -> None:
    """Raise unless every per-joint actuator value in ``deploy_yaml`` is official."""
    import yaml

    data = yaml.safe_load(Path(deploy_yaml).read_text())
    bad = deploy_actuator_mismatches(data)
    if bad:
        raise OfficialAssetsModified(
            f"{deploy_yaml}: actuator values differ from dhav1w_constants.py "
            "(SPEED_PLAN R0.5):\n  " + "\n  ".join(bad))


if __name__ == "__main__":  # pragma: no cover
    assert_official_assets()
