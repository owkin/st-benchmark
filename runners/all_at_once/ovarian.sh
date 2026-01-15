
#!/bin/bash

# Source shared tmux utilities
source "$(dirname "$0")/../tmux_utils.sh"

# Run experiments sequentially by experiment type and batch type

echo "Starting sweep experiments..."

echo "Running patient-level no_val_ood experiments..."
COMMAND1="uv run python run.py --multirun \
experiment=st/integration_pca,st/integration_combat,st/integration_fastmnn,st/integration_scvi,st/integration_sysvi,st/integration_scviva,st/integration_sedr,st/integration_harmony,st/integration_stagate,st/integration_spiral,st/integration_spatialpca_r,st/integration_precast \
batch_type=patient cohort=Ovarian data=mosaic_window_full experiment_type=all_at_once"
ensure_tmux_session "sweep_patient_all_at_once_ovarian" "$COMMAND1"

 