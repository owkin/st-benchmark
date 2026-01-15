"""Loading functions for MOSAIC Window Visium data from Space Ranger outputs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from loguru import logger

from st_benchmark.datasets.data_utils.visium_cohort import VisiumCohort
from st_benchmark.datasets.constants.mosaic_window import INDICATIONS


def normalize_indication_name(indication: str) -> str:
    """Normalize indication name from code name to full name.
    
    Accepts both full names (e.g., "Mesothelioma") and code names (e.g., "meso")
    and returns the full name.
    
    Parameters
    ----------
    indication : str
        Indication name (full or code name)
    
    Returns
    -------
    str
        Full indication name
    
    Raises
    ------
    ValueError
        If indication is not recognized
    """
    # Create reverse mapping from code names to full names
    code_to_full = {code: full for full, code in INDICATIONS.items()}
    
    # Check if it's already a full name
    if indication in INDICATIONS:
        return indication
    
    # Check if it's a code name
    if indication in code_to_full:
        return code_to_full[indication]
    
    # Try case-insensitive matching
    indication_lower = indication.lower()
    for full_name, code in INDICATIONS.items():
        if full_name.lower() == indication_lower or code.lower() == indication_lower:
            return full_name
    
    # Not found
    available = list(INDICATIONS.keys()) + list(INDICATIONS.values())
    raise ValueError(
        f"Indication '{indication}' not recognized. "
        f"Available: {available}"
    )


# Base paths for different indications in the new EGA-downloaded data structure
# These can be overridden with the EGA_DATA_BASE_PATH environment variable
# If set, it should point to the base directory containing all indication folders
_EGA_BASE_PATH = os.getenv(
    "EGA_DATA_BASE_PATH",
    "data/ega_data"
)

EGA_DATA_BASE_PATHS = {
    "Mesothelioma": os.path.join(_EGA_BASE_PATH, "Meso/Visium/results/spaceranger_count"),
    "Bladder": os.path.join(_EGA_BASE_PATH, "Bladder/Visium/results/spaceranger_count"),
    "Ovarian": os.path.join(_EGA_BASE_PATH, "Ovarian/Visium/results/spaceranger_count"),
    "Glioblastoma": os.path.join(_EGA_BASE_PATH, "GBM/Visium/results/spaceranger_count"),
}

# Path to deconvolution outputs
# Can be overridden with DECONVOLUTION_OUTPUTS_PATH environment variable
DECONVOLUTION_OUTPUTS_PATH = Path(
    os.getenv(
        "DECONVOLUTION_OUTPUTS_PATH",
        "data/deconvolution_outputs"
    )
)


def get_spaceranger_sample_path(
    indication: str,
    sample_id: str,
    base_data_path: str | None = None,
) -> Path:
    """Get the path to a Space Ranger sample output directory.
    
    Systematically tries different variations of the sample ID to find the directory:
    1. Sample ID as-is
    2. Without suffix (if ends with _vis or _vbu)
    3. With _vis suffix (if not already present)
    4. With _vbu suffix (if not already present)
    
    Parameters
    ----------
    indication : str
        The indication (full name or code name, e.g., "Mesothelioma" or "meso")
    sample_id : str
        The sample ID (e.g., "MW_M_051a_vis", "MW_M_051a", etc.)
    base_data_path : str | None
        Optional base path override. If None, uses EGA_DATA_BASE_PATHS
    
    Returns
    -------
    Path
        Path to the sample's Space Ranger output directory
    
    Raises
    ------
    FileNotFoundError
        If no valid sample directory is found after trying all variations
    """
    # Normalize indication name (convert code names to full names)
    indication_full = normalize_indication_name(indication)
    
    if base_data_path is None:
        if indication_full not in EGA_DATA_BASE_PATHS:
            raise ValueError(
                f"Indication '{indication_full}' not found in EGA_DATA_BASE_PATHS. "
                f"Available: {list(EGA_DATA_BASE_PATHS.keys())}"
            )
        base_path = Path(EGA_DATA_BASE_PATHS[indication_full])
    else:
        base_path = Path(base_data_path)
    
    # Generate candidate directory names to try
    candidates = []
    
    # 1. Try as-is
    candidates.append(sample_id)
    
    # 2. Try without suffix if it has one
    if sample_id.endswith('_vis') or sample_id.endswith('_vbu'):
        base_name = sample_id.rsplit('_', 1)[0]
        candidates.append(base_name)
        
        # 3. If we stripped _vis, also try _vbu (and vice versa)
        if sample_id.endswith('_vis'):
            candidates.append(base_name + '_vbu')
        else:
            candidates.append(base_name + '_vis')
    else:
        # 4. If no suffix, try adding both
        candidates.append(sample_id + '_vis')
        candidates.append(sample_id + '_vbu')
    
    # Try each candidate
    for candidate in candidates:
        sample_path = base_path / candidate / "outs"
        if sample_path.exists():
            if candidate != sample_id:
                logger.debug(f"Found sample using '{candidate}' (original: '{sample_id}')")
            return sample_path
    
    # If nothing found, list what's actually there
    error_msg = f"Sample path not found for '{sample_id}'\n"
    error_msg += f"Tried variations: {candidates}\n"
    error_msg += f"Base path: {base_path}\n"
    
    if base_path.exists():
        try:
            available = [d.name for d in base_path.iterdir() if d.is_dir()]
            error_msg += f"Available directories: {available[:20]}"  # Show first 20
            if len(available) > 20:
                error_msg += f" ... and {len(available) - 20} more"
        except Exception:
            error_msg += "Could not list available directories"
    else:
        error_msg += f"Base path does not exist: {base_path}"
    
    raise FileNotFoundError(error_msg)


def load_spaceranger_as_anndata(
    sample_path: Path,
    sample_id: str,
    indication: str | None = None,
    use_csv_deconvolution: bool = True,
) -> ad.AnnData:
    """Load Space Ranger output as AnnData object.
    
    Always loads filtered data (since raw may not be available in all datasets).
    Additional filtering can be applied using the VisiumCohort.filter_umi() method.
    
    Supports two formats:
    1. HDF5 format: filtered_feature_bc_matrix.h5
    2. MTX format: filtered_feature_bc_matrix/ directory with barcodes.tsv.gz, features.tsv.gz, matrix.mtx.gz
    
    Parameters
    ----------
    sample_path : Path
        Path to the Space Ranger outs/ directory
    sample_id : str
        Sample identifier
    indication : str | None
        Indication name (for loading deconvolution from CSV). If None, attempts to infer from sample_id
    use_csv_deconvolution : bool
        If True, load deconvolution from CSV files. If False, use Space Ranger deconvolution directory
    
    Returns
    -------
    ad.AnnData
        AnnData object with counts, spatial coordinates, and metadata
    """
    # Try to load count matrix - prefer h5 format, fall back to MTX format
    h5_file = sample_path / "filtered_feature_bc_matrix.h5"
    mtx_dir = sample_path / "filtered_feature_bc_matrix"
    
    if h5_file.exists():
        logger.info(f"Loading {sample_id} from {h5_file}")
        adata = sc.read_10x_h5(h5_file)
    elif mtx_dir.exists():
        logger.info(f"Loading {sample_id} from {mtx_dir} (MTX format)")
        adata = sc.read_10x_mtx(mtx_dir, var_names='gene_symbols', make_unique=True)
    else:
        # List what's actually available
        available_files = list(sample_path.glob("*"))
        raise FileNotFoundError(
            f"No count matrix found for {sample_id}\n"
            f"Looked for:\n"
            f"  - {h5_file}\n"
            f"  - {mtx_dir}/\n"
            f"Available files in {sample_path}:\n"
            f"  {[f.name for f in available_files]}"
        )
    
    # Make gene names unique
    adata.var_names_make_unique()
    
    # Load spatial coordinates
    spatial_dir = sample_path / "spatial"
    if spatial_dir.exists():
        # Load tissue positions
        tissue_positions_file = (
            spatial_dir / "tissue_positions.csv"
            if (spatial_dir / "tissue_positions.csv").exists()
            else spatial_dir / "tissue_positions_list.csv"
        )
        
        if tissue_positions_file.exists():
            tissue_positions = pd.read_csv(tissue_positions_file, header=None if "list" in tissue_positions_file.name else 0)
            
            # Handle both formats (with/without header)
            if tissue_positions.shape[1] == 5:
                # Format without barcode column: in_tissue, array_row, array_col, pxl_row_in_fullres, pxl_col_in_fullres
                tissue_positions.columns = ["in_tissue", "array_row", "array_col", "imagerow", "imagecol"]
                tissue_positions.index.name = "barcode"
            elif tissue_positions.shape[1] == 6:
                # New format with barcode column
                if "barcode" not in tissue_positions.columns:
                    # No header case
                    tissue_positions.columns = ["barcode", "in_tissue", "array_row", "array_col", "imagerow", "imagecol"]
                else:
                    # Has header - need to rename pxl_* columns to imagerow/imagecol
                    column_mapping = {
                        "pxl_row_in_fullres": "imagerow",
                        "pxl_col_in_fullres": "imagecol",
                    }
                    tissue_positions.rename(columns=column_mapping, inplace=True)
                
                tissue_positions.set_index("barcode", inplace=True)
            else:
                # Unexpected format
                logger.warning(f"Unexpected tissue_positions format with {tissue_positions.shape[1]} columns")
                if "barcode" in tissue_positions.columns:
                    # Try to handle it anyway
                    column_mapping = {
                        "pxl_row_in_fullres": "imagerow",
                        "pxl_col_in_fullres": "imagecol",
                    }
                    tissue_positions.rename(columns=column_mapping, inplace=True)
                    tissue_positions.set_index("barcode", inplace=True)
            
            # Match barcodes between adata and tissue positions
            common_barcodes = adata.obs_names.intersection(tissue_positions.index)
            adata = adata[common_barcodes].copy()
            
            # Add spatial information to obs
            for col in ["in_tissue", "array_row", "array_col", "imagerow", "imagecol"]:
                if col in tissue_positions.columns:
                    adata.obs[col] = tissue_positions.loc[adata.obs_names, col]
            
            # Create normalized coordinates (norm_x, norm_y) for compatibility
            if "array_col" in adata.obs.columns and "array_row" in adata.obs.columns:
                adata.obs["norm_x"] = adata.obs["array_col"].astype(float)
                adata.obs["norm_y"] = adata.obs["array_row"].astype(float)
            
            # Store spatial coordinates in obsm
            if "imagerow" in adata.obs.columns and "imagecol" in adata.obs.columns:
                adata.obsm["spatial"] = adata.obs[["imagecol", "imagerow"]].values
    
    # Add sample_id to obs
    adata.obs["sample_id"] = sample_id
    adata.obs["barcode"] = adata.obs_names
    
    # Load deconvolution if available
    if use_csv_deconvolution:
        # Use new CSV-based deconvolution
        if indication is None:
            # Try to infer indication from sample_id
            # Sample ID format: MW_{INDICATION_CODE}_XXXa_vis (e.g., MW_M_051a_vis -> Mesothelioma)
            indication_codes = {"M": "Mesothelioma", "B": "Bladder", "O": "Ovarian", "G": "Glioblastoma", "D": "Lymphoma"}
            parts = sample_id.split("_")
            if len(parts) >= 2 and parts[1] in indication_codes:
                indication = indication_codes[parts[1]]
            else:
                logger.warning(f"Could not infer indication from sample_id {sample_id}, deconvolution not loaded")
        
        if indication is not None:
            deconv_data = load_deconvolution_from_csv(indication, sample_id, adata.obs_names)
            if deconv_data is not None:
                adata.obsm["deconvolution_frac"] = deconv_data["fractions"]
                adata.obsm["deconvolution"] = deconv_data["weights"]
                # Add dominant cell type
                adata.obs["DominantCellType"] = deconv_data["dominant_celltype"]
                
                # Add metadata if available
                if deconv_data["metadata"] is not None:
                    for col in deconv_data["metadata"].columns:
                        # Only add if not already present
                        if col not in adata.obs.columns:
                            adata.obs[col] = deconv_data["metadata"][col]
    else:
        # Use legacy Space Ranger deconvolution directory
        deconv_dir = sample_path / "deconvolution"
        if deconv_dir.exists():
            logger.info(f"Loading deconvolution data from Space Ranger directory for {sample_id}")
            deconv_data = load_deconvolution_data(deconv_dir, adata.obs_names)
            if deconv_data is not None:
                adata.obsm["deconvolution_frac"] = deconv_data["fractions"]
                adata.obsm["deconvolution"] = deconv_data["weights"]
                # Add dominant cell type
                adata.obs["DominantCellType"] = deconv_data["dominant_celltype"]
    
    # Store raw counts in layers
    adata.layers["raw_count"] = adata.X.copy()
    
    return adata


def load_deconvolution_from_csv(
    indication: str,
    sample_id: str,
    barcodes: pd.Index,
    deconv_base_path: Path | None = None,
) -> Optional[Dict[str, pd.DataFrame | pd.Series]]:
    """Load deconvolution data from CSV files.
    
    Loads deconvolution fractions and metadata from the structured CSV files at:
    deconv_base_path/{indication}/{sample_id}/deconvolution.csv
    deconv_base_path/{indication}/{sample_id}/metadata.csv
    
    Parameters
    ----------
    indication : str
        The indication/cohort name (e.g., "Mesothelioma")
    sample_id : str
        Sample identifier (e.g., "MW_M_051a_vis")
    barcodes : pd.Index
        Barcodes to match with deconvolution data
    deconv_base_path : Path | None
        Base path to deconvolution outputs. If None, uses DECONVOLUTION_OUTPUTS_PATH
    
    Returns
    -------
    Optional[Dict]
        Dictionary with 'fractions', 'weights', 'dominant_celltype', and 'metadata', or None if not found
    """
    if deconv_base_path is None:
        deconv_base_path = DECONVOLUTION_OUTPUTS_PATH
    
    # Normalize indication name
    indication_full = normalize_indication_name(indication)
    
    # Path to sample deconvolution directory
    sample_deconv_dir = deconv_base_path / indication_full / sample_id
    deconv_file = sample_deconv_dir / "deconvolution.csv"
    metadata_file = sample_deconv_dir / "metadata.csv"
    
    if not deconv_file.exists():
        logger.warning(f"Deconvolution file not found: {deconv_file}")
        return None
    
    logger.info(f"Loading deconvolution from {deconv_file}")
    
    # Read deconvolution data
    # Format: barcode,cell_type_1,cell_type_2,...
    deconv_df = pd.read_csv(deconv_file, index_col="barcode")
    
    # Match barcodes
    common_barcodes = barcodes.intersection(deconv_df.index)
    if len(common_barcodes) == 0:
        logger.warning("No matching barcodes between AnnData and deconvolution data")
        return None
    
    logger.info(f"Matched {len(common_barcodes)}/{len(barcodes)} barcodes with deconvolution data")
    
    deconv_df = deconv_df.loc[common_barcodes]
    
    # Ensure all barcodes are present (fill missing with zeros)
    deconv_df = deconv_df.reindex(barcodes, fill_value=0)
    
    # The data is already in fraction format (sums to ~1), but let's normalize to be sure
    fractions = deconv_df.div(deconv_df.sum(axis=1), axis=0).fillna(0)
    
    # For weights, use same as fractions (raw unnormalized counts not available)
    weights = fractions.copy()
    
    # Get dominant cell type
    dominant_celltype = fractions.idxmax(axis=1)
    
    # Load metadata if available
    metadata = None
    if metadata_file.exists():
        logger.info(f"Loading metadata from {metadata_file}")
        metadata_df = pd.read_csv(metadata_file, index_col="barcode")
        # Match barcodes and reindex
        metadata = metadata_df.reindex(barcodes, fill_value=np.nan)
    
    return {
        "fractions": fractions,
        "weights": weights,
        "dominant_celltype": dominant_celltype,
        "metadata": metadata,
    }


def load_deconvolution_data(
    deconv_dir: Path,
    barcodes: pd.Index,
    k_value: int = 10,
) -> Optional[Dict[str, pd.DataFrame | pd.Series]]:
    """Load deconvolution data from the deconvolution directory (legacy Space Ranger format).
    
    DEPRECATED: This function loads from the old Space Ranger deconvolution format.
    Use load_deconvolution_from_csv() for the new CSV-based format.
    
    The deconvolution directory contains subdirectories (deconvolution_k2, deconvolution_k3, etc.)
    each with deconvolved_spots_kXX.csv files containing topic/celltype fractions per spot.
    
    Parameters
    ----------
    deconv_dir : Path
        Path to the deconvolution directory
    barcodes : pd.Index
        Barcodes to match with deconvolution data
    k_value : int
        Which k-value clustering to use (default: 10)
    
    Returns
    -------
    Optional[Dict]
        Dictionary with 'fractions', 'weights', and 'dominant_celltype', or None if not found
    """
    # Look for deconvolution subdirectory
    deconv_subdir = deconv_dir / f"deconvolution_k{k_value}"
    
    if not deconv_subdir.exists():
        # Try to find any available k-value
        logger.warning(f"Deconvolution k{k_value} not found, looking for alternatives...")
        k_dirs = sorted([d for d in deconv_dir.iterdir() if d.is_dir() and d.name.startswith("deconvolution_k")])
        if not k_dirs:
            logger.warning(f"No deconvolution directories found in {deconv_dir}")
            return None
        deconv_subdir = k_dirs[0]  # Use first available
        logger.info(f"Using {deconv_subdir.name} instead")
    
    # Look for deconvolved spots file
    deconv_file = deconv_subdir / f"deconvolved_spots_k{k_value}.csv"
    if not deconv_file.exists():
        # Try to find any deconvolved_spots file
        deconv_files = list(deconv_subdir.glob("deconvolved_spots*.csv"))
        if not deconv_files:
            logger.warning(f"No deconvolved_spots file found in {deconv_subdir}")
            return None
        deconv_file = deconv_files[0]
        logger.info(f"Using {deconv_file.name}")
    
    logger.info(f"Loading deconvolution from {deconv_file}")
    
    # Read deconvolution data
    # Format: Barcode,Topic 1,Topic 2,Topic 3,...
    deconv_df = pd.read_csv(deconv_file, index_col=0)
    
    # Match barcodes
    common_barcodes = barcodes.intersection(deconv_df.index)
    if len(common_barcodes) == 0:
        logger.warning("No matching barcodes between AnnData and deconvolution data")
        return None
    
    logger.info(f"Matched {len(common_barcodes)}/{len(barcodes)} barcodes with deconvolution data")
    
    deconv_df = deconv_df.loc[common_barcodes]
    
    # Ensure all barcodes are present (fill missing with zeros)
    deconv_df = deconv_df.reindex(barcodes, fill_value=0)
    
    # The data is already in fraction format (sums to ~1), but let's normalize to be sure
    fractions = deconv_df.div(deconv_df.sum(axis=1), axis=0).fillna(0)
    
    # For weights, we could use raw values, but since we don't have them, use fractions
    # In the original implementation, weights might be unnormalized counts
    weights = fractions.copy()  # Use same as fractions for now
    
    # Get dominant cell type (topic)
    dominant_celltype = fractions.idxmax(axis=1)
    
    return {
        "fractions": fractions,
        "weights": weights,
        "dominant_celltype": dominant_celltype,
    }


def spaceranger_to_zarr_compatible(
    adata: ad.AnnData,
    normalization: str = "raw_count",
) -> ad.AnnData:
    """Convert Space Ranger AnnData to zarr-compatible format.
    
    Ensures the AnnData has the same structure as zarr stores used in the original implementation.
    
    Parameters
    ----------
    adata : ad.AnnData
        AnnData from Space Ranger
    normalization : str
        Normalization method to apply
    
    Returns
    -------
    ad.AnnData
        AnnData with zarr-compatible structure
    """
    # Ensure raw_count layer exists
    if "raw_count" not in adata.layers:
        adata.layers["raw_count"] = adata.X.copy()
    
    # Add other normalizations if needed
    if "log_norm" in normalization:  # Handles log_norm, log_norm_count, log_normalized
        if normalization not in adata.layers:
            # Start from raw counts
            adata_temp = adata.copy()
            adata_temp.X = adata.layers["raw_count"].copy()
            sc.pp.normalize_total(adata_temp, target_sum=1e4)
            sc.pp.log1p(adata_temp)
            adata.layers[normalization] = adata_temp.X.copy()
            logger.info(f"Created {normalization} layer")
    elif "norm" in normalization and normalization != "raw_count":  # Handles norm_count
        if normalization not in adata.layers:
            # Start from raw counts
            adata_temp = adata.copy()
            adata_temp.X = adata.layers["raw_count"].copy()
            sc.pp.normalize_total(adata_temp, target_sum=1e4)
            adata.layers[normalization] = adata_temp.X.copy()
            logger.info(f"Created {normalization} layer")
    
    # Set X to the requested normalization layer
    if normalization in adata.layers:
        adata.X = adata.layers[normalization].copy()
    
    # Ensure required metadata columns exist
    required_columns = ["sample_id", "barcode"]
    for col in required_columns:
        if col not in adata.obs.columns:
            if col == "barcode":
                adata.obs["barcode"] = adata.obs_names
            elif col == "sample_id":
                logger.warning(f"Missing sample_id in adata.obs")
    
    return adata


def load_cohort_from_dict(
    cohort_dict: Dict[str, List[str]],
    cohort_name: str,
    normalization: str = "raw_count",
    filter_umi: bool = True,
    base_data_path: str | None = None,
    version: int = 5,
    **kwargs,
) -> VisiumCohort:
    """Load a cohort from Space Ranger outputs using a sample dictionary.
    
    This function loads Space Ranger outputs and creates a VisiumCohort
    object compatible with the existing VisiumDataset pipeline.
    
    Parameters
    ----------
    cohort_dict : Dict[str, List[str]]
        Dictionary mapping cohort names to lists of sample IDs
    cohort_name : str
        Name of the cohort to load (full name or code name, e.g., "Mesothelioma" or "meso")
    normalization : str
        Normalization method to use
    filter_umi : bool
        Whether to filter by UMI threshold
    base_data_path : str | None
        Base path to data. If None, uses EGA_DATA_BASE_PATHS
    version : int
        Version number (for compatibility)
    **kwargs
        Additional arguments (for compatibility)
    
    Returns
    -------
    VisiumCohort
        Cohort wrapper object with loaded samples, compatible with VisiumDataset
    """
    # Normalize cohort name (convert code names to full names)
    cohort_name_normalized = normalize_indication_name(cohort_name)
    
    # Check both normalized and original name in cohort_dict
    if cohort_name_normalized in cohort_dict:
        cohort_key = cohort_name_normalized
    elif cohort_name in cohort_dict:
        cohort_key = cohort_name
    else:
        raise ValueError(
            f"Cohort '{cohort_name}' (normalized: '{cohort_name_normalized}') not found in cohort_dict. "
            f"Available: {list(cohort_dict.keys())}"
        )
    
    sample_ids = cohort_dict[cohort_key]
    logger.info(f"Loading cohort '{cohort_key}' with {len(sample_ids)} samples")
    
    # Load all samples as AnnData objects
    adata_list = []
    for sample_id in sample_ids:
        try:
            # Determine indication from cohort name or sample prefix
            # Use the normalized cohort key as the indication
            indication = cohort_key  # Use the normalized cohort key
            
            # For Space Ranger data, we use indication-based paths from EGA_DATA_BASE_PATHS
            # So we pass None for base_data_path to trigger the EGA path lookup
            sr_base_path = None if indication in EGA_DATA_BASE_PATHS else base_data_path
            
            sample_path = get_spaceranger_sample_path(
                indication=indication,
                sample_id=sample_id,
                base_data_path=sr_base_path,
            )
            
            adata = load_spaceranger_as_anndata(
                sample_path=sample_path,
                sample_id=sample_id,
                indication=indication,
                use_csv_deconvolution=True,
            )
            
            adata = spaceranger_to_zarr_compatible(adata, normalization=normalization)
            adata_list.append(adata)
            
        except Exception as e:
            logger.error(f"Failed to load sample {sample_id}: {e}")
            continue
    
    if not adata_list:
        raise ValueError(f"No samples successfully loaded for cohort '{cohort_key}'")
    
    # Create the VisiumCohort wrapper
    cohort = VisiumCohort(
        adata_list=adata_list,
        sample_ids=[adata.obs["sample_id"].iloc[0] for adata in adata_list],
        normalization=normalization,
    )
    
    logger.info(
        f"Created VisiumCohort with {len(adata_list)} samples, "
        f"{len(cohort.common_genes)} common genes, "
        f"{len(cohort.common_celltypes)} common cell types"
    )
    
    # Apply UMI filtering if requested
    if filter_umi:
        logger.info("Applying UMI filtering to cohort...")
        cohort.filter_umi()
        logger.info(f"After filtering: {len(cohort.list_sample_ids)} samples remaining")
    
    return cohort

if __name__ == "__main__":
    # Test indication name normalization
    logger.info("=== Testing indication name normalization ===")
    test_names = ["Mesothelioma", "meso", "MESO", "bladder", "Bladder"]
    for name in test_names:
        try:
            normalized = normalize_indication_name(name)
            logger.info(f"  '{name}' -> '{normalized}'")
        except ValueError as e:
            logger.error(f"  '{name}' -> ERROR: {e}")
    
    # Test loading a single sample with full name
    logger.info("\n=== Testing sample loading with full name ===")
    sample_id = "MW_M_051a_vis"
    indication = "Mesothelioma"
    
    sample_path = get_spaceranger_sample_path(indication, sample_id)
    logger.info(f"Sample path: {sample_path}")
    
    adata = load_spaceranger_as_anndata(sample_path, sample_id)
    logger.info(f"Loaded AnnData shape: {adata.shape}")
    logger.info(f"Observations columns: {list(adata.obs.columns)}")
    logger.info(f"Layers: {list(adata.layers.keys())}")
    logger.info(f"Obsm: {list(adata.obsm.keys())}")
    
    # Test loading with code name
    logger.info("\n=== Testing sample loading with code name ===")
    sample_path_code = get_spaceranger_sample_path("meso", sample_id)
    logger.info(f"Sample path (using 'meso'): {sample_path_code}")
    logger.info(f"Paths match: {sample_path == sample_path_code}")

