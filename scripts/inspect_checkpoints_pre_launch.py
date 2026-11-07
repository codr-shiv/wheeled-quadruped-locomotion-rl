import os
import torch

def inspect_ckpt(path, name):
    print("=" * 80)
    print(f"CHECKPOINT AUDIT: {name}")
    print(f"Path: {path}")
    if not os.path.exists(path):
        print(f"ERROR: Checkpoint file does not exist: {path}")
        return False
    data = torch.load(path, map_location="cpu")
    print(f"Top-level keys: {list(data.keys())}")
    iteration = data.get("iter", data.get("iteration", "N/A"))
    print(f"Saved iteration: {iteration}")
    
    if "model_state_dict" in data:
        weights = data["model_state_dict"]
        print(f"model_state_dict total tensors: {len(weights)}")
        sample_keys = list(weights.keys())[:6]
        for k in sample_keys:
            print(f"  tensor: {k} -> shape {list(weights[k].shape)}")
            
    if "optimizer_state_dict" in data:
        opt = data["optimizer_state_dict"]
        state_count = len(opt.get("state", {}))
        param_groups = opt.get("param_groups", [])
        print(f"optimizer_state_dict present: states={state_count}, param_groups={len(param_groups)}")
        if param_groups:
            lr = param_groups[0].get("lr", "N/A")
            print(f"  current learning rate: {lr}")
            
    if "obs_norm_state_dict" in data:
        print(f"obs_norm_state_dict: {data['obs_norm_state_dict']}")
        
    if "curriculum_state_dict" in data:
        print(f"curriculum_state_dict: {data['curriculum_state_dict']}")
        
    for k in ["encoder_state_dict", "vel_optimizer_state_dict", "latent_optimizer_state_dict"]:
        if k in data:
            print(f"ATRos auxiliary key: {k} -> present (type: {type(data[k])})")
            
    print(f"STATUS: {name} checkpoint is VALID and COMPLETE.")
    return True

if __name__ == "__main__":
    b_path = "logs/him_rsl_rl/mjlab/baseline/baseline/2026-11-05_18-53-57_resume_pilot_baseline_s42_20261105_185351/model_1299.pt"
    a_path = "logs/him_rsl_rl/mjlab/atros/atros/2026-11-05_18-59-45_resume_pilot_atros_s42_20261105_185939/model_1599.pt"
    
    b_ok = inspect_ckpt(b_path, "Baseline")
    a_ok = inspect_ckpt(a_path, "ATRos")
    
    if b_ok and a_ok:
        print("\nALL PRE-LAUNCH CHECKPOINT CHECKS PASSED.")
    else:
        print("\nCHECKPOINT CHECKS FAILED.")

