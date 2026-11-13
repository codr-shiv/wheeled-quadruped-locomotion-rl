"""Lengthen the actor's history in a checkpoint without changing what it does.

    python scripts/expand_history.py <model_N.pt> <out.pt> <new_frames>

The actor input is term-major (README section 8): each term holds its frames contiguously,
oldest first. Going from H to N frames inserts N - H older frames at the START of every
term's block. Their columns in the actor's first layer start at zero weight, so the actor's
output is exactly the old one at the first step and training learns to use the older frames
from there. Adam's first moment for the new columns starts at zero and its second moment at
the mean of the old columns of the same term, so the new weights take normal-sized steps. Train the result with ``XT_ACTOR_HISTORY_LEN=<new_frames>``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def expand_columns(w: torch.Tensor, old: int, new: int, widths: tuple[int, ...], fill: str = "zero") -> torch.Tensor:
    """Pad a (rows, sum(widths) * old) matrix to (rows, sum(widths) * new), term by term.

    ``fill="zero"``: the new columns are zero (weights, Adam's first moment). ``fill="mean"``:
    each new column gets its row's mean over the old columns of the same term (Adam's second
    moment). A zero second moment makes Adam's first step on those weights about 3 x lr each,
    hundreds of times a normal step; with 540 new inputs per neuron that wrecked the policy in
    one update (gait_v2e, 13 Nov).
    """
    if w.shape[1] != sum(widths) * old:
        raise ValueError(f"width {w.shape[1]} is not {sum(widths)} x {old} frames")
    parts, off = [], 0
    for width in widths:
        blk = w[:, off:off + old * width]
        if fill == "mean":
            parts.append(blk.mean(dim=1, keepdim=True).expand(-1, (new - old) * width).clone())
        else:
            parts.append(torch.zeros(w.shape[0], (new - old) * width, dtype=w.dtype))
        parts.append(blk)
        off += old * width
    return torch.cat(parts, dim=1)


def main() -> int:
    from xterra_loco.mjlab.tasks.velocity.mdp.symmetry import TERM_WIDTHS

    src, dst, new = sys.argv[1], sys.argv[2], int(sys.argv[3])
    ck = torch.load(src, map_location="cpu", weights_only=False)
    w = ck["actor_state_dict"]["mlp.0.weight"]
    frame = sum(TERM_WIDTHS)
    old = w.shape[1] // frame
    if new <= old:
        raise SystemExit(f"actor already has {old} frames")
    ck["actor_state_dict"]["mlp.0.weight"] = expand_columns(w, old, new, TERM_WIDTHS)
    hit = 0
    for st in ck["optimizer_state_dict"]["state"].values():
        for k, v in st.items():
            if torch.is_tensor(v) and tuple(v.shape) == tuple(w.shape):
                st[k] = expand_columns(v, old, new, TERM_WIDTHS, fill="mean" if k == "exp_avg_sq" else "zero")
                hit += 1
    if hit != 2:
        raise SystemExit(f"expected 2 optimizer buffers for the actor's first layer, found {hit}")
    torch.save(ck, dst)
    # The evaluator reads the input width from deploy.yaml: fix the pinned copies next to dst.
    import re
    params = Path(dst).parent / "params"
    for y in (params / f"deploy_{Path(dst).stem}.yaml", params / "deploy.yaml"):
        if y.exists():
            t = y.read_text()
            t = re.sub(r"(?m)^history_size: \d+", f"history_size: {new}", t)
            t = re.sub(r"(?m)^history_length: \d+", f"history_length: {new - 1}", t)
            y.write_text(t)
            print(f"[OK] {y}: history_size {new}")
    print(f"[OK] actor history {old} -> {new} frames (input {old * frame} -> {new * frame}); iteration {ck.get('iter')}; wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
