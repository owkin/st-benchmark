# Dataset Loading and Path Configuration

This document explains how to configure data paths for the MOSAIC Window dataset and other data sources used in the benchmark.

## Data Path Configuration

The benchmark uses configurable paths for data and outputs. By default, paths are relative to the repository root, but you can override them using environment variables.

## Default Path Structure

If using default paths, organize your data as follows:

```
st-benchmark/
├── data/
│   ├── ega_data/                                       # EGA-downloaded Space Ranger outputs
│   │   ├── Bladder/Visium/results/spaceranger_count/
│   │   ├── Ovarian/Visium/results/spaceranger_count/
│   │   ├── GBM/Visium/results/spaceranger_count/
│   │   └── Meso/Visium/results/spaceranger_count/
│   ├── deconvolution_outputs/                         # Pre-computed deconvolution outputs
│   └── gene_ontology_C5_msigdb.gmt                    # Gene ontology file (optional)
└── outputs/                                            # Experiment outputs
```

## Environment Variables

You can override default paths using the following environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `EGA_DATA_BASE_PATH` | `data/ega_data` | Base path for EGA-downloaded Space Ranger data |
| `DECONVOLUTION_OUTPUTS_PATH` | `data/deconvolution_outputs` | Path to deconvolution outputs directory |
| `GENE_ONTOLOGY_PATH` | `data/gene_ontology_C5_msigdb.gmt` | Path to gene ontology GMT file (used for biologically-informed gene selection) |
| `RESULT_RAY_DIR` | `outputs/RAY` | Directory for Ray distributed computing results |
| `RESULTS_DIR` | `results/` | Results directory for figure generation scripts |

## Setting Environment Variables

### Option 1: Export in your shell session

```bash
export EGA_DATA_BASE_PATH="/path/to/your/ega/data"
export DECONVOLUTION_OUTPUTS_PATH="/path/to/deconvolution/outputs"
export GENE_ONTOLOGY_PATH="/path/to/gene_ontology_C5_msigdb.gmt"
```

### Option 2: Add to your `~/.zshrc` (persistent)

```bash
echo 'export EGA_DATA_BASE_PATH="/path/to/your/ega/data"' >> ~/.zshrc
echo 'export DECONVOLUTION_OUTPUTS_PATH="/path/to/deconvolution/outputs"' >> ~/.zshrc
echo 'export GENE_ONTOLOGY_PATH="/path/to/gene_ontology_C5_msigdb.gmt"' >> ~/.zshrc
source ~/.zshrc
```

### Option 3: Set per-command (temporary)

```bash
EGA_DATA_BASE_PATH="/custom/path" uv run python run.py experiment=st/integration_pca
```

## Data Organization

### EGA Space Ranger Data

After downloading data from EGA, organize the Space Ranger outputs as follows:

```
{EGA_DATA_BASE_PATH}/
├── Bladder/Visium/results/spaceranger_count/
│   ├── MW_B_001a_vis/
│   ├── MW_B_002a_vis/
│   └── ...
├── Ovarian/Visium/results/spaceranger_count/
│   ├── MW_O_001a_vis/
│   └── ...
├── GBM/Visium/results/spaceranger_count/
│   ├── MW_G_001a_vis/
│   └── ...
└── Meso/Visium/results/spaceranger_count/
    ├── MW_M_001a_vis/
    └── ...
```

Each sample directory should contain the standard Space Ranger output structure:
- `filtered_feature_bc_matrix/` - Filtered count matrix
- `spatial/` - Spatial coordinates and images
- `metrics_summary.csv` - Quality metrics

### Deconvolution Outputs

The deconvolution outputs (cell type proportions for each spot) are required and are provided in the repository under `data/deconvolution_outputs/`. These files are necessary for running experiments.

If you move these files, update the `DECONVOLUTION_OUTPUTS_PATH` environment variable accordingly.

### Gene Ontology File

The gene ontology file (`gene_ontology_C5_msigdb.gmt`) is only needed if using biologically-informed gene selection methods. If not provided, the code will fall back to standard variance-based selection.

## Notes

- **Relative vs Absolute Paths**: Defaults use relative paths from the repository root. Environment variables can use either relative or absolute paths.
- **Deconvolution Outputs**: The deconvolution outputs are required and are provided in the repository under `data/deconvolution_outputs/`. If you move them, update `DECONVOLUTION_OUTPUTS_PATH`.
- **Gene Ontology File**: Only needed if using biologically-informed gene selection methods. If not provided, the code will fall back to standard variance-based selection.
- **Output Directory**: Experiment outputs are saved to `outputs/` by default (configurable via `base_output_dir` in experiment configs).

## Code Reference

The path configuration is implemented in:
- `load_visium_window.py` - Main data loading functions and path definitions
- `visium_dataset.py` - Dataset class that uses the configured paths

For more details, see the source code comments in these files.

