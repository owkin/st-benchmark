"""Visium Cohort for Space Ranger data.

This module provides the VisiumCohort class for loading and processing
cohorts of Visium spatial transcriptomics samples from Space Ranger outputs.
"""

from __future__ import annotations

from typing import Any, Dict, List

import anndata as ad
import numpy as np
import pandas as pd
from loguru import logger

from st_benchmark.datasets.data_utils.visium_sample import VisiumSample


class VisiumCohort:
    """Wrapper for Space Ranger-loaded cohorts to provide unified interface.
    
    This class provides compatibility with existing VisiumDataset workflows
    while loading data from Space Ranger outputs instead of zarr stores.
    """

    def __init__(
        self,
        adata_list: List[ad.AnnData],
        sample_ids: List[str],
        normalization: str = "raw_count",
    ):
        """Initialize the cohort wrapper.
        
        Parameters
        ----------
        adata_list : List[ad.AnnData]
            List of AnnData objects, one per sample
        sample_ids : List[str]
            List of sample IDs corresponding to adata_list
        normalization : str
            Normalization method used
        """
        self._normalization = normalization
        self._list_sample_ids = sample_ids
        
        # Create wrapper samples
        self._dict_visium_samples = {
            sample_id: VisiumSample(
                adata=adata,
                sample_id=sample_id,
                normalization=normalization,
            )
            for sample_id, adata in zip(sample_ids, adata_list)
        }
        
        # Extract common genes across all samples
        gene_sets = [set(adata.var_names) for adata in adata_list]
        self._common_genes = sorted(list(set.intersection(*gene_sets)))
        
        # Extract common cell types
        if adata_list and "deconvolution_frac" in adata_list[0].obsm:
            celltype_sets = [
                set(adata.obsm["deconvolution_frac"].columns)
                for adata in adata_list
                if "deconvolution_frac" in adata.obsm
            ]
            if celltype_sets:
                self._common_celltypes = sorted(list(set.intersection(*celltype_sets)))
            else:
                self._common_celltypes = []
        else:
            self._common_celltypes = []

        # Store original adata list for concatenation
        self._adata_list = adata_list
        
        # Track deconvolution loading status
        self.loaded_deconvolution = any(
            "deconvolution_frac" in adata.obsm for adata in adata_list
        )
        
        # Track counts loading status (counts are always loaded for Space Ranger)
        self._loaded_counts = True
        
        # Radius is not used in Space Ranger workflow
        self._radius = None
        
        # Concatenate coordinates from all samples
        coords_list = []
        for sample_id, adata in zip(sample_ids, adata_list):
            coords_df = adata.obs.copy()
            coords_df["sample_id"] = sample_id
            coords_list.append(coords_df)
        self._coords = pd.concat(coords_list, ignore_index=True)
    
    @property
    def list_sample_ids(self) -> List[str]:
        """Get list of sample IDs."""
        return self._list_sample_ids

    @property
    def common_genes(self) -> List[str]:
        """Get list of common genes."""
        return self._common_genes

    @property
    def common_celltypes(self) -> List[str]:
        """Get list of common cell types."""
        return self._common_celltypes

    @property
    def loaded_counts(self) -> bool:
        """Return True if the counts are loaded."""
        return self._loaded_counts

    @property
    def radius(self) -> int | None:
        """Return the radius chosen for the cohort."""
        return self._radius

    @property
    def coords(self) -> pd.DataFrame:
        """Return the coordinates of the spots."""
        return self._coords

    def get_adata_concat(
        self, load_images: bool = False, load_obs: bool = False
    ) -> ad.AnnData:
        """Return the concatenated AnnData object for all samples.
        
        Parameters
        ----------
        load_images : bool
            Whether to load images (not supported for Space Ranger wrapper)
        load_obs : bool
            Whether to load observation metadata
        
        Returns
        -------
        ad.AnnData
            Concatenated AnnData object
        """
        adata_list_for_concat = []
        
        for sample_id, adata in zip(self._list_sample_ids, self._adata_list):
            adata_copy = adata.copy()
            
            # Ensure sample_id is in obs
            adata_copy.obs["sample_id"] = sample_id
            
            # Prefix obs_names with sample_id for uniqueness
            adata_copy.obs_names = adata_copy.obs["sample_id"].str.cat(
                adata_copy.obs_names, sep="."
            )
            
            adata_list_for_concat.append(adata_copy)
        
        # Concatenate
        adata_concat = ad.concat(
            adata_list_for_concat,
            join="outer",  # Keep all genes
            merge="unique",
        )
        adata_concat.obs.index.name = None
        
        return adata_concat

    def load_deconvolution_cohort(
        self,
        celltype_mapping_dict=None,
        frac: bool = False,
        keep_original_celltypes: bool = False,
        reload: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Load deconvolution data for all samples.
        
        Parameters
        ----------
        celltype_mapping_dict : dict, optional
            Mapping of cell types (not implemented for Space Ranger wrapper)
        frac : bool
            Whether to return fractions (True) or weights (False)
        keep_original_celltypes : bool
            Whether to keep original cell types
        reload : bool
            Whether to reload data
        
        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary mapping sample IDs to deconvolution arrays
        """
        deconvolution_dict = {}
        
        for sample_id in self._list_sample_ids:
            sample = self._dict_visium_samples[sample_id]
            
            if frac and sample._deconvolution_frac is not None:
                # Return fractions
                if isinstance(sample._deconvolution_frac, pd.DataFrame):
                    deconv_data = sample._deconvolution_frac.loc[:, self._common_celltypes].values
                else:
                    deconv_data = sample._deconvolution_frac
            elif sample._deconvolution is not None:
                # Return weights
                if isinstance(sample._deconvolution, pd.DataFrame):
                    deconv_data = sample._deconvolution.loc[:, self._common_celltypes].values
                else:
                    deconv_data = sample._deconvolution
            else:
                # No deconvolution data available
                logger.warning(f"No deconvolution data for sample {sample_id}")
                deconv_data = np.zeros((len(sample._coords), len(self._common_celltypes)))

            deconvolution_dict[sample_id] = deconv_data

        return deconvolution_dict

    def load_counts_cohort(self, reload: bool = False) -> Dict[str, np.ndarray]:
        """Load count matrices for all samples.

        Parameters
        ----------
        reload : bool
            Whether to reload data (ignored for Space Ranger wrapper)
        
        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary mapping sample IDs to count matrices
        """
        counts_dict = {}
        for sample_id in self._list_sample_ids:
            sample = self._dict_visium_samples[sample_id]
            counts_dict[sample_id] = sample.load_counts()
        return counts_dict

    def get_adata(
        self, sample_id: str, load_images: bool = False, load_obs: bool = False
    ) -> ad.AnnData:
        """Return the AnnData object for a given sample.
        
        Parameters
        ----------
        sample_id : str
            Sample identifier
        load_images : bool
            Whether to load images
        load_obs : bool
            Whether to load observation metadata
        
        Returns
        -------
        ad.AnnData
            AnnData object for the specified sample
        """
        return self._dict_visium_samples[sample_id].get_adata(
            load_images=load_images, load_obs=load_obs
        )

    def getitem_sample(self, sample_id: str) -> Dict[str, Any]:
        """Return the sample object data.
        
        Parameters
        ----------
        sample_id : str
            Sample identifier

        Returns
        -------
        Dict[str, Any]
            Dictionary containing sample data
        """
        sample = self._dict_visium_samples[sample_id]
        return {
            "sample_id": sample.sample_id,
            "adata": sample.get_adata(),
            "coords": sample.coords,
            "counts": sample.counts,
        }
    
    def filter_umi(
        self,
        umi_threshold: int | None = 500,
        warn_threshold: float = 0.5,
        remove_threshold: float = 0.25,
        all_genes: bool = True,
        reload: bool = False,
    ):
        """Filter spots based on UMI counts.
        
        Mimics the zarr-based VisiumCohort.filter_umi() interface but adapted for
        Space Ranger data (which doesn't have pre-stored UMI thresholds).

        Parameters
        ----------
        umi_threshold : int | None
            Minimum total UMI counts per spot (default: 500)
        warn_threshold : float
            Warn if fewer than this fraction of spots pass filtering (default: 0.5)
        remove_threshold : float
            Remove sample if fewer than this fraction of spots pass filtering (default: 0.25)
        all_genes : bool
            If True, count UMIs across all genes. If False, only count selected genes.
            For Space Ranger data, this is always True.
        reload : bool
            Reload data before filtering (not used for Space Ranger data)
        """
        if umi_threshold is None:
            umi_threshold = 500  # Default threshold for Space Ranger data
            logger.info(f"No UMI threshold specified, using default: {umi_threshold}")
        
        logger.info(
            f"Filtering spots with umi_threshold={umi_threshold}, "
            f"warn_threshold={warn_threshold}, remove_threshold={remove_threshold}"
        )
        
        samples_to_remove = []
        total_spots_before = 0
        total_spots_after = 0
        
        for sample_id in self._list_sample_ids:
            try:
                sample = self._dict_visium_samples[sample_id]
                adata = sample._adata
                
                n_spots_before = adata.n_obs
                total_spots_before += n_spots_before
                
                # Calculate total UMI counts per spot
                if hasattr(adata.X, "toarray"):
                    total_counts = np.array(adata.X.sum(axis=1)).flatten()
                else:
                    total_counts = adata.X.sum(axis=1)
                
                # Filter spots below threshold
                spots_to_keep = total_counts >= umi_threshold
                n_spots_after = spots_to_keep.sum()
                fraction_kept = n_spots_after / n_spots_before if n_spots_before > 0 else 0
                
                # Warn if too many spots filtered
                if fraction_kept < warn_threshold:
                    logger.warning(
                        f"  {sample_id}: Only {fraction_kept:.1%} of spots pass UMI threshold "
                        f"({n_spots_after}/{n_spots_before} spots)"
                    )
                
                # Remove sample if too few spots remain
                if fraction_kept < remove_threshold:
                    logger.error(
                        f"  {sample_id}: Too few spots pass filtering ({fraction_kept:.1%}). "
                        f"Removing sample from cohort."
        )
                    samples_to_remove.append(sample_id)
                    continue
                
                # Apply filtering
                adata = adata[spots_to_keep].copy()
                total_spots_after += n_spots_after
                
                logger.info(
                    f"  {sample_id}: {n_spots_before} → {n_spots_after} spots "
                    f"({fraction_kept:.1%} retained)"
                )
                
                # Update sample's internal data
                sample._adata = adata
                sample._coords = adata.obs.copy()
                sample._list_barcodes = list(adata.obs_names)
                sample._counts = adata.X
                
                # Update deconvolution if present
                if sample._loaded_deconvolution:
                    # Filter deconvolution data to match filtered spots
                    if isinstance(sample._deconvolution_frac, pd.DataFrame):
                        sample._deconvolution_frac = sample._deconvolution_frac.loc[
                            adata.obs_names
                        ]
                        if isinstance(sample._deconvolution, pd.DataFrame):
                            sample._deconvolution = sample._deconvolution.loc[adata.obs_names]
                    
            except Exception as e:
                logger.error(f"  Error filtering {sample_id}: {e}. Removing from cohort.")
                samples_to_remove.append(sample_id)

        # Remove samples that failed filtering
        for sample_id in samples_to_remove:
            if sample_id in self._list_sample_ids:
                self._list_sample_ids.remove(sample_id)
            if sample_id in self._dict_visium_samples:
                self._dict_visium_samples.pop(sample_id)
        
        # Update adata_list to match remaining samples
        self._adata_list = [
            self._dict_visium_samples[sid]._adata
            for sid in self._list_sample_ids
        ]

        # Update cohort-level coordinates
        coords_list = []
        for sample_id in self._list_sample_ids:
            sample = self._dict_visium_samples[sample_id]
            coords_df = sample._coords.copy()
            coords_df["sample_id"] = sample_id
            coords_list.append(coords_df)
        if coords_list:
            self._coords = pd.concat(coords_list, ignore_index=True)
        else:
            self._coords = pd.DataFrame()
        
        if total_spots_before > 0:
            fraction_kept_total = total_spots_after / total_spots_before
            logger.info(
                f"Cohort filtering complete: {total_spots_before} → {total_spots_after} spots "
                f"({fraction_kept_total:.1%} retained), "
                f"{len(self._list_sample_ids)} samples remaining"
            )
        else:
            logger.warning("No spots to filter")

