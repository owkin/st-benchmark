# Benchmark Runners

This directory contains scripts for running benchmarks in tmux sessions, organized by experiment type and validation strategy.

## Prerequisites

**Important**: Before running any benchmark scripts, activate your conda environment:

```bash
conda activate st_benchmark
# or
mamba activate st_benchmark
```

## Directory Structure

The runners are organized into four main categories:

- **`ood/`** - Out-of-distribution experiments (patient-level validation)
- **`iid/`** - In-distribution experiments (patient-level validation)  
- **`no-val-ood/`** - Out-of-distribution experiments (no validation)
- **`no-val-iid/`** - In-distribution experiments (no validation)

Each category contains scripts for different cancer cohorts:
- `all.sh` - Runs experiments for all cohorts
- `bladder.sh` - Bladder cancer experiments
- `gbm.sh` - Glioblastoma experiments
- `meso.sh` - Mesothelioma experiments
- `ovarian.sh` - Ovarian cancer experiments

## Shared Utilities

The `tmux_utils.sh` script contains shared functions for tmux session management that are used by all benchmark runners.

### `ensure_tmux_session(session_name, command)`

This function handles tmux session creation and command execution:
- Checks if already in a tmux session
- Creates new session if it doesn't exist
- Attaches to existing session if it exists
- Executes the provided command in the session
- Ensures commands continue running even if you disconnect

## Running Benchmarks

### Single Cohort Experiments

Run experiments for a specific cancer cohort:

```bash
# OOD experiments
./ood/ovarian.sh
./ood/meso.sh
./ood/gbm.sh
./ood/bladder.sh
./ood/dlbcl.sh

# IID experiments  
./iid/ovarian.sh
./iid/meso.sh
./iid/gbm.sh
./iid/bladder.sh
./iid/dlbcl.sh

# No-validation experiments
./no-val-ood/ovarian.sh
./no-val-iid/ovarian.sh
```

### All Cohorts Experiments

Run experiments for all cancer cohorts:

```bash
# All OOD experiments
./ood/all.sh

# All IID experiments
./iid/all.sh

# All no-validation experiments
./no-val-ood/all.sh
./no-val-iid/all.sh
```

## How to Create New Runners

To create a new benchmark runner:

1. Create a new script file in the appropriate directory
2. Source the shared utilities: `source "$(dirname "$0")/../tmux_utils.sh"`
3. Call `ensure_tmux_session "your_session_name" "your_command"`
4. Add your command

Example:
```bash
#!/bin/bash

# Source shared tmux utilities
source "$(dirname "$0")/../tmux_utils.sh"

# Run your benchmark in tmux session
COMMAND="python run.py --multirun experiment=st/my_experiment cohort=MyCohort"
ensure_tmux_session "my_benchmark" "$COMMAND"
```

## Features

- **Organized by experiment type**: Clear separation between OOD, IID, and no-validation experiments
- **Cohort-specific scripts**: Individual scripts for each cancer type
- **Shared tmux logic**: No code duplication across runners
- **Session persistence**: Commands continue running even if you disconnect
- **Automatic session management**: Creates or attaches to sessions as needed
- **Easy to extend**: Simple pattern for creating new runners 