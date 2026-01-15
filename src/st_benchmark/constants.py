"""Global constants for the project."""

import os

# The name of the Batch key. This is purely esthetic for plots etc, the actual
# batch that should be used from the data is defined in the data configs.
DATA_BATCH_KEY = "sample_id"  # "Patient" (spt), "origin" (ccle/tcga)
# The name of the Label key
DATA_LABEL_KEY = (
    "dominantcelltype"  # "DominantCellType" (spt), "primary_site" (ccle/tcga)
)

# Ray results directory - can be overridden with RESULT_RAY_DIR environment variable
RESULT_RAY_DIR = os.getenv("RESULT_RAY_DIR", "outputs/RAY")
