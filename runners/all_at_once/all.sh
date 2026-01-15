
#!/bin/bash

# Source shared tmux utilities for sequential execution
source "$(dirname "$0")/../tmux_utils_sequential.sh"

# Run experiments sequentially for all cohorts
echo "Starting all no_val_ood experiments sequentially..."

# Define experiments: (session_name, command) pairs
experiments=(
    "sweep_patient_no_val_ood_gbm"
    "uv run python run.py --multirun experiment=st/integration_pca,st/integration_combat,st/integration_fastmnn,st/integration_scvi,st/integration_sysvi,st/integration_scviva,st/integration_sedr,st/integration_harmony,st/integration_stagate,st/integration_spiral,st/integration_spatialpca_r,st/integration_precast batch_type=patient cohort=Glioblastoma data=mosaic_window_full experiment_type=no_val_ood"
    
    "sweep_patient_no_val_ood_bladder"
    "uv run python run.py --multirun experiment=st/integration_pca,st/integration_combat,st/integration_fastmnn,st/integration_scvi,st/integration_sysvi,st/integration_scviva,st/integration_sedr,st/integration_harmony,st/integration_stagate,st/integration_spiral,st/integration_spatialpca_r,st/integration_precast batch_type=patient cohort=Bladder data=mosaic_window_full experiment_type=no_val_ood"
    
    "sweep_patient_no_val_ood_meso"
    "uv run python run.py --multirun experiment=st/integration_pca,st/integration_combat,st/integration_fastmnn,st/integration_scvi,st/integration_sysvi,st/integration_scviva,st/integration_sedr,st/integration_harmony,st/integration_stagate,st/integration_spiral,st/integration_spatialpca_r,st/integration_precast batch_type=patient cohort=Mesothelioma data=mosaic_window_full experiment_type=no_val_ood"
    
    "sweep_patient_no_val_ood_ovarian"
    "uv run python run.py --multirun experiment=st/integration_pca,st/integration_combat,st/integration_fastmnn,st/integration_scvi,st/integration_sysvi,st/integration_scviva,st/integration_sedr,st/integration_harmony,st/integration_stagate,st/integration_spiral,st/integration_spatialpca_r,st/integration_precast batch_type=patient cohort=Ovarian data=mosaic_window_full experiment_type=no_val_ood"
)

# Run all experiments sequentially in detached sessions
run_sequential_experiments "${experiments[@]}"
