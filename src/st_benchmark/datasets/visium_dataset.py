from typing import Dict, List, Optional

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from loguru import logger
from scipy import sparse

from st_benchmark.datasets.load_visium_window import load_cohort_from_dict
from st_benchmark.datasets.constants.mosaic_window import (
    MOSAIC_WINDOW_SAMPLES,
    MOSAIC_WINDOW_SPACERANGER_SAMPLES,
)


# Module-level cache for datasets
_dataset_cache = {}


def get_sample_dict_by_type(sample_type: str) -> Dict[str, List[str]]:
    """
    Get a sample dictionary by type.
    
    Parameters
    ----------
    sample_type : str
        Type of sample dictionary to retrieve:
        - "patient": Original zarr-based sample IDs
        - "patient_spaceranger": Space Ranger-based sample IDs (for EGA data)
        - "center": Center-based batch effect samples
        - "indication": Indication-based batch effect samples
        
    Returns
    -------
    Dict[str, List[str]]
        Sample dictionary mapping indications to sample IDs
        
    Raises
    ------
    ValueError
        If the sample type is not recognized
    """
    sample_dicts = {
        "patient": MOSAIC_WINDOW_SAMPLES,
        "patient_spaceranger": MOSAIC_WINDOW_SPACERANGER_SAMPLES,
    }

    if sample_type not in sample_dicts:
        raise ValueError(f"Sample type '{sample_type}' not found. Available options: {list(sample_dicts.keys())}")

    return sample_dicts[sample_type]


def get_dataset_from_cache(cls, *args, **kwargs):
    """Return a cached dataset instance for the given class and arguments, or create one if not cached."""
    key = (cls, args, tuple(sorted(kwargs.items())))
    if key not in _dataset_cache:
        _dataset_cache[key] = cls(*args, **kwargs)
    return _dataset_cache[key]

class VisiumDataset:
    """Dataset loader for Visium window cohorts with optional dev mode for spot selection."""

    def __init__(
        self,
        cohort: str,
        normalization: str = "raw_count",
        filter_umi: bool = True,
        use_mosaic_window: bool = True,
        base_data_path: str | None = None,
        dev: bool = False,
        n_spots: int = 50,
        random_seed: int = 42,
        disambiguate_cancer_types: bool = False,
        sample_type: str = "patient",
        version: int = 5,
    ):
        """
        Dataset loader for a single Visium window cohort.
        
        Parameters
        ----------
        cohort : str
            The cohort to load (full name or code name, e.g., "Mesothelioma" or "meso")
        normalization : str
            Normalization method to use
        filter_umi : bool
            Whether to filter UMIs
        use_mosaic_window : bool
            Whether to use mosaic window restriction
        base_data_path : str | None
            Base path for data. If None, uses EGA_DATA_BASE_PATH environment variable
            or default relative paths from load_visium_window.py
        dev : bool
            If True, randomly select n_spots from each sample
        n_spots : int
            Number of spots to select per sample when dev=True
        random_seed : int
            Random seed for spot selection when dev=True
        disambiguate_cancer_types : bool
            If True, add sample_id to malignant cell types and deconvolution fractions
            to distinguish between different cancer samples (default: True)
        sample_type : str
            Type of sample dictionary to use (e.g., "patient"). Defaults to "patient"
        version : int
            Version of the dataset to use (e.g., 5 for v5). Defaults to 5
        """
        self.cohort = cohort
        self.normalization = normalization
        self.filter_umi = filter_umi
        self.use_mosaic_window = use_mosaic_window
        self.base_data_path = base_data_path
        self.dev = dev
        self.n_spots = n_spots
        self.random_seed = random_seed
        self.disambiguate_cancer_types = disambiguate_cancer_types
        self.version = version

        # Get the appropriate sample dictionary based on sample_type
        self.sample_dict = get_sample_dict_by_type(sample_type)

        # Load cohort using the new cohort-based approach
        self.cohort_data = load_cohort_from_dict(
            cohort_dict=self.sample_dict,
            cohort_name=cohort,
            normalization=normalization,
            filter_umi=filter_umi,
            base_data_path=base_data_path,
            version=version,
        )
        self.adata: Optional[ad.AnnData] = self.cohort_data.get_adata_concat(load_obs=True)

        # Apply dev mode spot selection if requested
        if dev:
            self._apply_dev_mode_spot_selection()

        # Disambiguate cancer cell types
        if disambiguate_cancer_types:
            self._disambiguate_cancer_cell_types()

        # Cache
        self._cache_all()
        
        # import ipdb; ipdb.set_trace()
        
        self.clean_up()

    def _disambiguate_cancer_cell_types(self):
        """Rename deconvolution fractions and dominant cell type by adding the sample_id if malignant."""
        # Disambiguate dominant cell types in the AnnData object
        dominant_cell_types = self.adata.obs["DominantCellType"].copy()
        sample_ids = self.adata.obs["sample_id"]

        # Add sample_id to malignant cell types
        for idx in self.adata.obs.index:
            cell_type = dominant_cell_types[idx]
            if "Malignant" in cell_type:
                dominant_cell_types[idx] = f"{cell_type}_{sample_ids[idx]}"

        self.adata.obs["DominantCellType"] = dominant_cell_types

        # Disambiguate deconvolution fractions
        if "deconvolution_frac" in self.adata.obsm:
            frac = self.adata.obsm["deconvolution_frac"]
            if isinstance(frac, pd.DataFrame):
                # Create a new DataFrame with disambiguated column names
                new_frac = frac.copy()

                # Get unique sample IDs
                sample_ids = self.adata.obs["sample_id"].unique()

                # For each malignant column, create sample-specific versions
                malignant_cols = [col for col in frac.columns if "Malignant" in col]

                for col in malignant_cols:
                    # Remove the original malignant column
                    new_frac = new_frac.drop(columns=[col])

                    # Create sample-specific versions
                    for sample_id in sample_ids:
                        sample_mask = self.adata.obs["sample_id"] == sample_id
                        new_col_name = f"{col}_{sample_id}"
                        new_frac[new_col_name] = 0.0  # Initialize with zeros
                        new_frac.loc[sample_mask, new_col_name] = frac.loc[sample_mask, col]

                self.adata.obsm["deconvolution_frac"] = new_frac

    def _ensure_spatial_coordinates(self):
        """Ensure spatial coordinates are present in adata.obsm."""
        if "spatial" not in self.adata.obsm:
            if (
                "imagerow" in self.adata.obs.columns
                and "imagecol" in self.adata.obs.columns
            ):
                self.adata.obsm["spatial"] = self.adata.obs[
                    ["imagerow", "imagecol"]
                ].values
            else:
                raise ValueError("Spatial coordinates not found in adata.obs")

    def _apply_dev_mode_spot_selection(self):
        """Apply dev mode spot selection by randomly selecting n_spots from each sample."""
        logger.info(f"Applying dev mode: selecting {self.n_spots} spots per sample for {self.cohort}...")

        np.random.seed(self.random_seed)
        # Select n_spots from each sample
        sample_ids = self.adata.obs["sample_id"].unique()
        idx = []
        for sample_id in sample_ids:
            sample_idx = np.where(self.adata.obs["sample_id"] == sample_id)[0]
            if len(sample_idx) > self.n_spots:
                chosen = np.random.choice(sample_idx, self.n_spots, replace=False)
            else:
                chosen = sample_idx
            idx.extend(chosen)

        self.adata = self.adata[idx].copy()
        logger.info(f"Dev mode applied: {len(idx)} spots selected from {len(sample_ids)} samples")

    def _cache_all(self):
        """Cache all data from the AnnData object."""
        # Cache features
        self._features = {
            "data": sparse.csr_array(self.adata.X),
            "index": self.adata.obs_names,
            "columns": self.adata.var_names,
        }

        # Cache labels
        self._labels = pd.DataFrame(
            {
                "sample_id": self.adata.obs["sample_id"],
                "dominantcelltype": self.adata.obs["DominantCellType"],
            },
            index=self.adata.obs.index,
        )

        # Cache deconvolution fractions
        frac = self.adata.obsm["deconvolution_frac"]
        if isinstance(frac, pd.DataFrame):
            self._deconvolution_fractions = frac.copy()
        else:
            self._deconvolution_fractions = pd.DataFrame(
                frac, index=self.adata.obs.index
            )

        # Cache spatial coordinates
        self._ensure_spatial_coordinates()
        self._spatial = pd.DataFrame(
            self.adata.obsm["spatial"],
            index=self.adata.obs_names,
            columns=["imagerow", "imagecol"],
        )

    def clean_up(self):
        """Clean up the dataset to save memory."""
        del self.adata.layers["raw_count"]
        for sample_id in self.cohort_data.list_sample_ids:
            del self.cohort_data._dict_visium_samples[sample_id]

    def get_adata(self) -> ad.AnnData:
        """Get the AnnData object for the loaded indication."""
        return self.adata

    def get_features(self):
        return self._features

    def get_labels(self):
        return self._labels

    def get_spatial(self):
        return self._spatial

    def get_deconvolution_fractions(self):
        return self._deconvolution_fractions

    def filter_cancer_cells(self, cancer_fraction_threshold: float = 0.2) -> ad.AnnData:
        """
        Filter spots with cancer cell fraction below the threshold for the indication.
        Updates the AnnData object in place.
        """
        adata = self.get_adata()
        cancer_cell_type = f"Malignant_{self.cohort.lower()}"
        logger.info(
            f"Loading deconvolution data to filter spots with < {cancer_fraction_threshold} cancer fraction for {self.cohort}..."
        )
        # Load deconvolution if not already loaded
        if not getattr(self.cohort_data, "loaded_deconvolution", False):
            deconv_data = self.cohort_data.load_deconvolution_cohort(frac=True)
        else:
            deconv_data = self.cohort_data.load_deconvolution_cohort(frac=True, reload=False)
        valid_spots = []
        for sample_id in self.cohort_data.list_sample_ids:
            sample_deconv = pd.DataFrame(
                deconv_data[sample_id],
                columns=self.cohort_data.common_celltypes,
                index=self.cohort_data._dict_visium_samples[sample_id]._coords.index,
            )
            if cancer_cell_type not in sample_deconv.columns:
                raise ValueError(
                    f"Cancer cell type '{cancer_cell_type}' not found in deconvolution data. "
                    f"Available cell types: {list(sample_deconv.columns)}"
                )
            valid_spots.extend(
                list(sample_deconv[cancer_cell_type] <= cancer_fraction_threshold)
            )
        logger.info(
            f"Filtering spots... {sum(valid_spots)} spots remaining out of {len(valid_spots)}"
        )
        self.adata = adata[valid_spots].copy()
        return self.adata

    def select_hvgs(self, n_top_genes: int = 2000) -> ad.AnnData:
        """
        Select highly variable genes in the AnnData object using scanpy.
        Updates the AnnData object in place.
        """
        adata = self.get_adata()
        logger.info(
            f"Selecting {n_top_genes} highly variable genes for {self.cohort}..."
        )
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes)
        logger.info(f"Subsetting to highly variable genes for {self.cohort}...")
        self.adata = adata[:, adata.var.highly_variable].copy()
        return self.adata




# =========================
# Module-level Getter Functions (using cache)
# =========================


def get_labels_from_cohort(cohort, sample_type="patient", **kwargs):
    """Get labels for a cohort. Accepts full or code names (e.g., "Mesothelioma" or "meso")."""
    dataset = get_dataset_from_cache(VisiumDataset, cohort, sample_type=sample_type, **kwargs)
    return dataset.get_labels()


def get_features_from_cohort(cohort, sample_type="patient", **kwargs):
    """Get features for a cohort. Accepts full or code names (e.g., "Mesothelioma" or "meso")."""
    dataset = get_dataset_from_cache(VisiumDataset, cohort, sample_type=sample_type, **kwargs)
    return dataset.get_features()


def get_spatial_from_cohort(cohort, sample_type="patient", **kwargs):
    """Get spatial data for a cohort. Accepts full or code names (e.g., "Mesothelioma" or "meso")."""
    dataset = get_dataset_from_cache(VisiumDataset, cohort, sample_type=sample_type, **kwargs)
    return dataset.get_spatial()


def get_deconvolution_fractions_from_cohort(cohort, sample_type="patient", **kwargs):
    """Get deconvolution fractions for a cohort. Accepts full or code names (e.g., "Mesothelioma" or "meso")."""
    dataset = get_dataset_from_cache(VisiumDataset, cohort, sample_type=sample_type, **kwargs)
    return dataset.get_deconvolution_fractions()





if __name__ == "__main__":
    # Test regular mode (all spots)
    logger.info("=== Testing Regular Mode ===")
    bladder_dataset = VisiumDataset(cohort="Bladder")
    adata = bladder_dataset.get_adata()
    logger.info(f"Loaded AnnData shape for {bladder_dataset.cohort}: {adata.shape}")
    logger.info(f"Number of samples: {len(adata.obs['sample_id'].unique())}")
    logger.info(f"Total spots: {len(adata)}")

    # Test dev mode (limited spots per sample)
    logger.info("\n=== Testing Dev Mode ===")
    bladder_dataset_dev = VisiumDataset(
        cohort="Bladder",
        dev=True,
        n_spots=50,
        random_seed=42
    )
    adata_dev = bladder_dataset_dev.get_adata()
    logger.info(f"Loaded AnnData shape for {bladder_dataset_dev.cohort} (dev mode): {adata_dev.shape}")
    logger.info(f"Number of samples: {len(adata_dev.obs['sample_id'].unique())}")
    logger.info(f"Total spots: {len(adata_dev)}")

    # Test module-level functions with dev parameter
    logger.info("\n=== Testing Module-Level Functions ===")
    labels = get_labels_from_cohort("Bladder")
    labels_dev = get_labels_from_cohort("Bladder", dev=True, n_spots=15)
    logger.info(f"Regular labels shape: {labels.shape}")
    logger.info(f"Dev labels shape: {labels_dev.shape}")

    features = get_features_from_cohort("Bladder")
    features_dev = get_features_from_cohort("Bladder", dev=True, n_spots=15)
    logger.info(f"Regular features shape: {features['data'].shape}")
    logger.info(f"Dev features shape: {features_dev['data'].shape}")

    # Demonstrate filtering cancer cells (regular mode)
    logger.info("\n=== Testing Cancer Cell Filtering ===")
    adata_filtered = bladder_dataset.filter_cancer_cells(cancer_fraction_threshold=0.2)
    logger.info(
        f"AnnData shape after cancer cell filtering for {bladder_dataset.cohort}: {adata_filtered.shape}"
    )

    # Demonstrate selecting highly variable genes (regular mode)
    logger.info("\n=== Testing HVG Selection ===")
    adata_hvg = bladder_dataset.select_hvgs(n_top_genes=2000)
    logger.info(
        f"AnnData shape after HVG selection for {bladder_dataset.cohort}: {adata_hvg.shape}"
    )

    logger.info("\n=== All tests completed successfully! ===")
