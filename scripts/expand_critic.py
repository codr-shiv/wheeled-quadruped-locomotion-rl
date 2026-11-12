"""Widen a checkpoint's critic input by N zero-weight columns, so a run can resume after a
critic-only observation term was appended (the actor is not touched).

    python scripts/expand_critic.py <model_N.pt> <out.pt> <new_critic_width>

The new columns of the critic's first layer start at zero weight, so the value function is
exactly the old one at the first step; the optimizer's moment buffers for that layer are
padded with zeros the same way. New terms must be appended LAST in the critic group.
"""

import sys

import torch

src, dst, width = sys.argv[1], sys.argv[2], int(sys.argv[3])
ck = torch.load(src, map_location="cpu", weights_only=False)
w = ck["critic_state_dict"]["mlp.0.weight"]
old = w.shape[1]
if width < old:
    raise SystemExit(f"critic is already {old} wide")
pad = width - old
if pad:
    ck["critic_state_dict"]["mlp.0.weight"] = torch.cat((w, torch.zeros(w.shape[0], pad)), dim=1)
    hit = 0
    for st in ck["optimizer_state_dict"]["state"].values():
        for k, v in st.items():
            if torch.is_tensor(v) and tuple(v.shape) == tuple(w.shape):
                st[k] = torch.cat((v, torch.zeros(v.shape[0], pad)), dim=1)
                hit += 1
    if hit == 0:
        raise SystemExit("no optimizer buffer matched the critic's first layer")
torch.save(ck, dst)
print(f"[OK] critic input {old} -> {width} ({pad} zero columns); iteration {ck.get('iter')}; wrote {dst}")
