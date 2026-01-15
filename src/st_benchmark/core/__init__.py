"""Core infrastructure modules for ST-Benchmark.

This package contains the core functionality extracted from the st_benchmark framework,
adapted for spatial transcriptomics benchmarking.
"""

# Re-export for backward compatibility
from st_benchmark.core.base.base_trainer import BaseTrainer
from st_benchmark.core.base.base_transform import BaseTransform
from st_benchmark.core.data.dataset import Dataset
from st_benchmark.core.data.multidataset import MultiDataset, MultiDatasetSplit
from st_benchmark.core.data.types import Array, Batch, Predictions, Targets
from st_benchmark.core.preprocessing.rnaseq_preprocessing import RnaSeqPreprocessing
from st_benchmark.core.preprocessing.protein_coding_genes import select_protein_coding_genes
# Import types module for backward compatibility
from st_benchmark.core.data import types

__all__ = [
    "BaseTrainer",
    "BaseTransform",
    "Dataset",
    "MultiDataset",
    "MultiDatasetSplit",
    "Array",
    "Batch",
    "Predictions",
    "Targets",
    "RnaSeqPreprocessing",
    "select_protein_coding_genes",
    "types",
]

