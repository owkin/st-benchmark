#!/bin/bash
# Script to generate all figures for the benchmark
# Run from the st-benchmark directory

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
RESULTS_DIR="${RESULTS_DIR:-$PROJECT_ROOT/results}"

# Supplementary Tables LateX tables
uv run python "$SCRIPT_DIR/generate_supplementary_tables.py" \
  --results_dir "$RESULTS_DIR/all_at_once" \
  --output_dir "$RESULTS_DIR/figures/latex_tables" \
  --cohorts bladder gbm ovarian meso

# Combined radar chart
uv run python "$SCRIPT_DIR/run_combined_radar.py" \
  --cohort_dirs \
      "$RESULTS_DIR/all_at_once/bladder" \
      "$RESULTS_DIR/all_at_once/meso" \
      "$RESULTS_DIR/all_at_once/ovarian" \
      "$RESULTS_DIR/all_at_once/gbm" \
  --output_dir "$RESULTS_DIR/figures"

# Cross-cohort ranking summary
uv run python "$SCRIPT_DIR/run_cross_cohort_ranking.py" \
  --cohort_dirs \
    "$RESULTS_DIR/all_at_once/bladder" \
    "$RESULTS_DIR/all_at_once/gbm" \
    "$RESULTS_DIR/all_at_once/ovarian" \
    "$RESULTS_DIR/all_at_once/meso" \
  --output_dir "$RESULTS_DIR/figures"

# Metrics comparison (for a single cohort)
uv run python "$SCRIPT_DIR/run_comparison.py" \
  --metrics_dir "$RESULTS_DIR/all_at_once/bladder" \
  --output_dir "$RESULTS_DIR/figures/bladder"

# Combined embedding plots (for each cohort)
uv run python "$SCRIPT_DIR/generate_combined_embeddings.py" \
  --cohort_dir "$RESULTS_DIR/all_at_once/meso" \
  --output_dir "$RESULTS_DIR/figures/embeddings/meso"

# OOD gap analysis
# Note: --ood_folder should be IID (baseline, better performance)
#       --no_val_folder should be OOD (comparison, potentially worse performance)
#       This will show negative gaps when performance drops from IID to OOD
uv run python "$SCRIPT_DIR/ood_gap.py" \
  --ood_folder "$RESULTS_DIR/iid/" \
  --no_val_folder "$RESULTS_DIR/ood/" \
  --output_dir "$RESULTS_DIR/figures/ood_gap"