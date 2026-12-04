#!/usr/bin/env bash
# The second-GPU search (fine_tune/robustmaxnew_gpu2.yaml); also what fine_tune/pbt/resume.py calls to restart it.
# On the same machine as the main search: CUDA_VISIBLE_DEVICES=1 TB_PORT=6012 bash fine_tune/launch_robustmaxnew_gpu2.sh
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/launch_robustmaxnew.sh" fine_tune/robustmaxnew_gpu2.yaml
