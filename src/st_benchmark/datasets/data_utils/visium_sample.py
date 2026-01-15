"""Visium Sample for Space Ranger data.

This module provides the VisiumSample class for loading and processing
Visium spatial transcriptomics data from Space Ranger outputs.
"""

from __future__ import annotations

from typing import List

import anndata as ad
import numpy as np
import pandas as pd
from loguru import logger


class VisiumSample:
    """Wrapper for Space Ranger-loaded AnnData to provide unified interface.
    
    This class provides a unified interface for working with Visium spatial
    transcriptomics data loaded from Space Ranger outputs, compatible with
    existing VisiumDataset workflows.
    """
    
    def __init__(
        self,
        adata: ad.AnnData,
        sample_id: str,
        normalization: str = "raw_count",
    ):
        """Initialize the sample wrapper.
        
        Parameters
        ----------
        adata : ad.AnnData
            AnnData object for this sample
        sample_id : str
            Sample identifier
        normalization : str
            Normalization method used
        """
        self._adata = adata
        self._sample_id = sample_id
        self._normalization = normalization
        
        # Extract coordinates in the expected format
        self._coords = adata.obs.copy()
        
        # Extract deconvolution data
        if "deconvolution_frac" in adata.obsm:
            self._deconvolution_frac = adata.obsm["deconvolution_frac"]
            self._deconvolution = adata.obsm.get("deconvolution", self._deconvolution_frac)
            self._list_celltypes = list(self._deconvolution_frac.columns)
            self._loaded_deconvolution = True
        else:
            self._deconvolution_frac = None
            self._deconvolution = None
            self._list_celltypes = []
            self._loaded_deconvolution = False
        
        # Store gene names
        self._list_gene_names = list(adata.var_names)
        
        # Store barcodes
        self._list_barcodes = list(adata.obs_names)
        
        # Store counts from the appropriate layer based on normalization
        if normalization in adata.layers:
            self._counts = adata.layers[normalization]
        else:
            self._counts = adata.X
    
    @property
    def sample_id(self) -> str:
        """Return the sample id."""
        return self._sample_id
    
    @property
    def normalization(self) -> str:
        """Return the normalization."""
        return self._normalization
    
    @property
    def list_gene_names(self) -> List[str]:
        """Return the genes."""
        return self._list_gene_names
    
    @property
    def list_celltypes(self) -> List[str]:
        """Return the cell types."""
        return self._list_celltypes
    
    @property
    def list_barcodes(self) -> List[str]:
        """Return the barcodes."""
        return self._list_barcodes
    
    @property
    def coords(self) -> pd.DataFrame:
        """Return the coordinates of the spots."""
        return self._coords
    
    @property
    def counts(self) -> np.ndarray | None:
        """Return the counts."""
        return self._counts
    
    @property
    def deconvolution(self) -> np.ndarray | None:
        """Return the deconvolution."""
        if isinstance(self._deconvolution, pd.DataFrame):
            return self._deconvolution.values
        return self._deconvolution
    
    @property
    def deconvolution_frac(self) -> np.ndarray | None:
        """Return the deconvolution fraction."""
        if isinstance(self._deconvolution_frac, pd.DataFrame):
            return self._deconvolution_frac.values
        return self._deconvolution_frac
    
    def get_adata(self, load_images: bool = False, load_obs: bool = False) -> ad.AnnData:
        """Get the AnnData object.
        
        Parameters
        ----------
        load_images : bool
            Whether to load images (not implemented for Space Ranger wrapper)
        load_obs : bool
            Whether to load observation metadata
        
        Returns
        -------
        ad.AnnData
            Copy of the AnnData object
        """
        return self._adata.copy()
    
    def load_deconvolution(
        self,
        list_common_cell_types: List[str] | None = None,
        celltype_mapping_dict: dict | None = None,
        store: bool = True,
        keep_original_celltypes: bool = False,
        reload: bool = False,
    ):
        """Load the deconvolution data for this sample.
        
        This method always returns a tuple of (deconvolution, deconvolution_frac).
        
        Parameters
        ----------
        list_common_cell_types : List[str], optional
            List of cell types to extract. If None, uses all available cell types.
        celltype_mapping_dict : dict, optional
            Mapping for cell type consolidation (not implemented for Space Ranger wrapper)
        store : bool
            Whether to store the result (always True for Space Ranger wrapper)
        keep_original_celltypes : bool
            Whether to keep original cell types when mapping
        reload : bool
            Whether to reload data
        
        Returns
        -------
        tuple
            (deconvolution, deconvolution_frac) as numpy arrays
        """
        if self._deconvolution is None or self._deconvolution_frac is None:
            return None, None
        
        # Filter by cell types if specified
        if list_common_cell_types is not None:
            if isinstance(self._deconvolution, pd.DataFrame):
                deconv = self._deconvolution.loc[:, list_common_cell_types]
                deconv_frac = self._deconvolution_frac.loc[:, list_common_cell_types]
            else:
                # If numpy array, filter by matching cell type names
                indices = [
                    i for i, ct in enumerate(self._list_celltypes)
                    if ct in list_common_cell_types
                ]
                deconv = self._deconvolution[:, indices]
                deconv_frac = self._deconvolution_frac[:, indices]
        else:
            deconv = self._deconvolution
            deconv_frac = self._deconvolution_frac
        
        # Convert to numpy arrays if DataFrames
        if isinstance(deconv, pd.DataFrame):
            deconv = deconv.values
        if isinstance(deconv_frac, pd.DataFrame):
            deconv_frac = deconv_frac.values
        
        return deconv, deconv_frac
    
    def load_counts(
        self,
        list_common_genes: List[str] | None = None,
        store: bool = True,
        reload: bool = False,
    ) -> np.ndarray:
        """Load count matrix.
        
        Parameters
        ----------
        list_common_genes : List[str], optional
            List of genes to extract. If None, returns all genes.
        store : bool
            Whether to store the result (always True for Space Ranger wrapper)
        reload : bool
            Whether to reload data
        
        Returns
        -------
        np.ndarray
            Count matrix
        """
        if list_common_genes is not None:
            # Filter by common genes
            gene_indices = [
                i for i, gene in enumerate(self._list_gene_names)
                if gene in list_common_genes
            ]
            counts = self._counts[:, gene_indices]
        else:
            counts = self._counts
        
        # Convert to dense if sparse
        if hasattr(counts, "toarray"):
            counts = counts.toarray()
        
        return counts

