#!/bin/bash
# Convenience wrapper for checking experiment results

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Default to checking results_noval_ood
RESULTS_DIR="${1:-outputs/all_at_once}"

uv run python figures/check_results_completion.py --results-dir "$RESULTS_DIR" "${@:2}"

