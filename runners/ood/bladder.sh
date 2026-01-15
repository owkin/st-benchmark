
#!/bin/bash

# Source shared tmux utilities
source "$(dirname "$0")/../tmux_utils.sh"


# Run experiments sequentially by experiment type and batch type
echo "Starting sweep experiments..."

echo "Running patient-level ood experiments..."
COMMAND1="CUDA_VISIBLE_DEVICES=0 uv run python run.py --multirun \
 experiment=st/integration_sedr \
 batch_type=patient cohort=Bladder data=mosaic_window_full experiment_type=ood"

ensure_tmux_session "sweep_patient_ood_bladder" "$COMMAND1"