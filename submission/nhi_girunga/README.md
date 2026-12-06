# GPU3 round 1 member m4, model 500

This bundle contains the Stage-B-selected checkpoint for GPU3 `robustmaxnew7`,
round 1, member m4. Stage A selected `last` (`model_500.pt`) over `model_300.pt`.

- `final.pt`: deterministic TorchScript actor with the tested 7.0 m/s forward clamp; 360 observations -> 16 actions.
- `final_weights.pt`: raw checkpoint, byte-identical to `model_500.pt`.
- `deploy.yaml` and `agent.yaml`: matching deployment and actor metadata.
- `logs/gpu3_r01_m4/`: training, selection, audit, terrain, fresh-screen, speed, torque, and contact records.

Checkpoint SHA-256: `a42da0ab6afb2e19bdd7b7c745fa60ea4cc98a946498d748b60bbb10a264225d`

TorchScript SHA-256: `81b5ed8e1ab1b4a7a70520bb97c3c4f59dd9ce17aada3e7d30500fd6d3aadbca`

## Evaluation summary

| Measure | Result |
|---|---:|
| Main terrain screen | 1 fall / 288 |
| Fresh terrain screen | 1 fall / 288 |
| Audit falls / self-contact | 0 / 0 |
| Slope falls / self-contact | 0 / 0 |
| Self-contact probe events | 69 |
| Wheel-wheel events | 3 |
| Peak 5 s motor RMS | 26.01 N·m |
| Mean speed W34, 0 / 10 kg | 6.06 / 4.69 m/s |
| Mean speed W33, 0 / 10 kg | 6.00 / 4.44 m/s |

This model has low observed falls but its loaded mean speed is about 1.06 m/s below REF at W34 and 0.99 m/s below
REF at W33. It therefore does not meet the later 0.25 m/s speed-floor criterion.

From the repository root, verify/load the policy with:

```bash
python scripts/export_final.py --check submission/nhi_girunga/final.pt
python runners/policy.py submission/nhi_girunga/final.pt
```

The repository root's `final.pt` is unchanged. Use this bundle's `final.pt` together with its `deploy.yaml`.
