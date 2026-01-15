"""Preprocessing transform that combines RNA-seq preprocessing with Harmony batch alignment."""

from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd
from loguru import logger
from st_benchmark.core import MultiDatasetSplit

from st_benchmark.transforms.preprocessing_transforms.rnaseqpreprocessing_transform import (
    RnaSeqPreproTransform,
)


class RnaSeqHarmonyPreproTransform(RnaSeqPreproTransform):
    """Preprocessing transform that combines RNA-seq preprocessing with Harmony batch alignment.

    This transform first applies RNA-seq preprocessing (gene selection, scaling) and then
    uses Harmony to align batches in the preprocessed data.

    Parameters
    ----------
    max_genes : int, optional
        Number of genes to keep, by default 5000
    scaling_method : str, optional
        Scaling method to use, by default "log-mean"
    filtering_method : str | list[str], optional
        Filtering method, by default "variance"
    protein_coding_only : bool, optional
        Whether to only use protein coding genes, by default False
    dataset_origin : tuple[str, str], optional
        Dataset origin specification, by default None
    gene_list : str | Sequence[str], optional
        Predefined gene list, by default ""
    get_healthy_rnaseq : Callable[[], pd.DataFrame], optional
        Function to get healthy RNA-seq data, by default None
    ranking_method : Literal["normal", "ontology"], optional
        Gene ranking method, by default "normal"
    path_ontology_information : str | None, optional
        Path to ontology information file, by default None
    preprocessing_kwargs : dict | None, optional
        Additional preprocessing arguments, by default None
    harmony_kwargs : dict | None, optional
        Additional Harmony arguments, by default None
    batch_key : str, optional
        Key for batch information in metadata, by default "batch"
    """

    def __init__(
        self,
        max_genes: int = 5000,
        scaling_method: str = "log-mean",
        filtering_method: str | list[str] = "variance",
        protein_coding_only: bool = False,
        dataset_origin: tuple[str, str] | None = None,
        gene_list: str | Sequence[str] = "",
        get_healthy_rnaseq: Callable[[], pd.DataFrame] | None = None,
        ranking_method: Literal["normal", "ontology"] = "normal",
        path_ontology_information: str | None = None,
        preprocessing_kwargs: dict | None = None,
        harmony_kwargs: dict | None = None,
        batch_key: str = "batch",
    ) -> None:
        super().__init__(
            max_genes,
            scaling_method,
            filtering_method,
            protein_coding_only,
            dataset_origin,
            gene_list,
            get_healthy_rnaseq,
            ranking_method,
            path_ontology_information,
            preprocessing_kwargs,
        )

        self.harmony_kwargs = harmony_kwargs or {}
        self.batch_key = batch_key
        self.harmony_model = None

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the RNA-seq preprocessing and Harmony model.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            Dataset with untransformed RNA-seq data

        Returns
        -------
        self
        """
        logger.info("Fitting RNA-seq preprocessing...")

        # First fit the RNA-seq preprocessing
        super().fit(train_dataset)

        logger.info("RNA-seq preprocessing fitted successfully")

        # Note: Harmony will be fitted during transform since it needs the preprocessed data
        return self

    def transform(self, batch):
        """Transform data with RNA-seq preprocessing and Harmony batch alignment.
        
        Parameters
        ----------
        batch : dict
            Batch data containing features and metadata
            
        Returns
        -------
        dict
            Transformed batch with aligned features
        """
        # First apply RNA-seq preprocessing
        logger.info("Applying RNA-seq preprocessing...")
        batch = super().transform(batch)

        # Get the preprocessed data
        modality = None
        for m in ["rnaseq", "visium"]:
            if m in batch["features"]:
                modality = m
                break

        if modality is None:
            logger.warning("No RNA-seq or Visium modality found, skipping Harmony alignment")
            return batch

        x = batch["features"][modality].toarray()

        # Get batch information
        if "metadata" in batch["features"]:
            batch_info = batch["features"]["metadata"]
            # Create metadata DataFrame with batch information
            meta_data = pd.DataFrame({self.batch_key: batch_info[:, 0]})

            # Apply Harmony alignment
            logger.info("Applying Harmony batch alignment...")
            aligned_x = self._apply_harmony(x, meta_data)

            # Update the batch features
            batch["features"][f"{modality}_aligned"] = aligned_x
            logger.info(f"Harmony alignment completed. Output shape: {aligned_x.shape}")
        else:
            logger.warning("No metadata found, skipping Harmony alignment")
            # Still add the preprocessed data as aligned for consistency
            batch["features"][f"{modality}_aligned"] = x

        del x
        return batch

    def _apply_harmony(self, x: np.ndarray, meta_data: pd.DataFrame) -> np.ndarray:
        """Apply Harmony batch alignment.
        
        Parameters
        ----------
        x : np.ndarray
            Preprocessed data (samples x features)
        meta_data : pd.DataFrame
            Metadata DataFrame with batch information
            
        Returns
        -------
        np.ndarray
            Harmony-aligned data
        """
        try:
            import harmonypy as harmony
        except ImportError:
            logger.error("harmonypy not installed. Please install with: pip install harmonypy")
            raise ImportError("harmonypy is required for Harmony alignment")

        # Use only the user-provided parameters from config
        harmony_params = self.harmony_kwargs

        logger.info(f"Running harmonypy with parameters: {harmony_params}")

        # Run harmonypy using run_harmony() function
        # vars_use specifies which column to use for batch correction
        ho = harmony.run_harmony(
            x,
            meta_data,
            vars_use=[self.batch_key],
            **harmony_params
        )

        # Get the aligned data from the harmonypy result object
        aligned_data = ho.Z_corr.T  # Transpose to get samples x features

        logger.info(f"Harmony alignment completed. Original shape: {x.shape}, Aligned shape: {aligned_data.shape}")

        return aligned_data
