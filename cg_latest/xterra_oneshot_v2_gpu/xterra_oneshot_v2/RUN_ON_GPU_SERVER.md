# One-shot v2: continue training on a GPU server

Contents: the full code, the latest checkpoint of the run (`model_2500.pt`, iteration 2,500, stage S3), its
curriculum state (stored inside the checkpoint: stage, speed / sideways / turn caps, robustness), and the
in-training CG limit curves (`cg_band/current.json`).

## 1. Environment (Python 3.12, CUDA GPU with >= 16 GB)

```bash
conda create -n dhav python=3.12 -y && conda activate dhav
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu128   # match the server's CUDA
pip install -r requirements_exact.txt
pip install -e .
```

## 2. Run

```bash
bash run_gpu.sh
```

It resumes from iteration 2,500 to 20,000 on `cuda:0` with 4,096 robots, using about 15.5 GB of GPU memory.
The CPU only drives the loop (1 core is enough; ask for 2 on a SLURM cluster). Options:
`DEVICE=cuda:1`, `NUM_ENVS=8192`, `TARGET=30000`.

Logs: `logs/him_rsl_rl/mjlab/oneshot/highspeed/train_*.log`; checkpoints every 100 iterations in the new
run folder there. TensorBoard (optional, anywhere): `tensorboard --logdir logs/him_rsl_rl/mjlab/oneshot/highspeed`.

## 3. Differences from the run on the workstation

* No MuJoCo goal checks (they are CPU-heavy): no automatic best model, and no MuJoCo speed ceiling, so the
  forward speed target grows from training performance alone. Copy checkpoints back to run the checks
  (`python scripts/cg_goal_probe.py check <run>/model_N.pt`).
* The workstation keeps training its own copy too: the two runs will diverge from iteration 2,500.
