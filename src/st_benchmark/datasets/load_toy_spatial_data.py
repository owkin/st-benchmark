"""Generate synthetic spatial transcriptomics data for testing.

This module creates toy Visium-like spatial transcriptomics data with:
- Spatial coordinates in a grid pattern
- Synthetic gene expression with spatial patterns
- Cell type labels with spatial organization
- Deconvolution fractions
- Multiple samples with batch effects
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from loguru import logger
from scipy import sparse


class ToyVisiumDataGenerator:
    """Generate synthetic Visium-like spatial transcriptomics data.
    
    Parameters
    ----------
    n_samples : int
        Number of samples to generate (default: 3)
    n_spots_per_sample : int
        Number of spots per sample (default: 100)
    n_genes : int
        Number of genes (default: 500)
    grid_size : Tuple[int, int]
        Grid dimensions for spatial layout (default: (10, 10))
    n_cell_types : int
        Number of cell types (default: 5)
    random_seed : int
        Random seed for reproducibility (default: 42)
    spatial_pattern : bool
        Whether to add spatial patterns to gene expression (default: True)
    batch_effect : bool
        Whether to add batch effects between samples (default: True)
    """
    
    def __init__(
        self,
        n_samples: int = 3,
        n_spots_per_sample: int = 100,
        n_genes: int = 500,
        grid_size: Tuple[int, int] = (10, 10),
        n_cell_types: int = 5,
        random_seed: int = 42,
        spatial_pattern: bool = True,
        batch_effect: bool = True,
    ):
        self.n_samples = n_samples
        self.n_spots_per_sample = n_spots_per_sample
        self.n_genes = n_genes
        self.grid_size = grid_size
        self.n_cell_types = n_cell_types
        self.random_seed = random_seed
        self.spatial_pattern = spatial_pattern
        self.batch_effect = batch_effect
        
        self.rng = np.random.default_rng(random_seed)
        
        # Define cell type names
        self.cell_type_names = [
            f"CellType_{i}" for i in range(n_cell_types)
        ]
        
        # Store generated data
        self._spatial_coords = None
        self._gene_expression = None
        self._cell_types = None
        self._deconv_fractions = None
        self._metadata = None
        
    def generate_spatial_coordinates(self) -> pd.DataFrame:
        """Generate spatial coordinates in a grid pattern with some noise.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with columns: sample_id, spot_id, imagerow, imagecol, x, y
        """
        logger.info("Generating spatial coordinates...")
        
        all_coords = []
        spot_counter = 0
        
        for sample_idx in range(self.n_samples):
            sample_id = f"sample_{sample_idx:03d}"
            
            # Generate grid coordinates
            max_row, max_col = self.grid_size
            n_spots_grid = max_row * max_col
            
            # If we need more spots than grid size, sample with replacement
            if self.n_spots_per_sample <= n_spots_grid:
                # Sample random positions from grid
                grid_positions = self.rng.choice(
                    n_spots_grid, 
                    size=self.n_spots_per_sample, 
                    replace=False
                )
            else:
                # Need more spots than grid allows
                grid_positions = self.rng.choice(
                    n_spots_grid,
                    size=self.n_spots_per_sample,
                    replace=True
                )
            
            rows = grid_positions // max_col
            cols = grid_positions % max_col
            
            # Add some noise to make it more realistic
            row_noise = self.rng.normal(0, 0.1, size=self.n_spots_per_sample)
            col_noise = self.rng.normal(0, 0.1, size=self.n_spots_per_sample)
            
            for i in range(self.n_spots_per_sample):
                spot_id = f"spot_{spot_counter:06d}"
                
                coords = {
                    "sample_id": sample_id,
                    "spot_id": spot_id,
                    "imagerow": rows[i] * 100,  # Scale to image coordinates
                    "imagecol": cols[i] * 100,
                    "x": rows[i] + row_noise[i],
                    "y": cols[i] + col_noise[i],
                }
                all_coords.append(coords)
                spot_counter += 1
        
        df = pd.DataFrame(all_coords)
        df.set_index("spot_id", inplace=True)
        self._spatial_coords = df
        
        logger.info(f"Generated {len(df)} spatial coordinates for {self.n_samples} samples")
        return df
    
    def generate_gene_expression(self) -> pd.DataFrame:
        """Generate synthetic gene expression with optional spatial patterns.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with spots as rows and genes as columns
        """
        logger.info("Generating gene expression data...")
        
        if self._spatial_coords is None:
            self.generate_spatial_coordinates()
        
        n_total_spots = len(self._spatial_coords)
        
        # Base expression: negative binomial distribution
        # Most genes have low expression, few have high
        mu = self.rng.exponential(scale=5, size=self.n_genes)
        
        # Generate expression for each spot
        expression = np.zeros((n_total_spots, self.n_genes))
        
        for i in range(n_total_spots):
            # Negative binomial counts
            expression[i, :] = self.rng.negative_binomial(
                n=5, 
                p=5 / (5 + mu)
            )
        
        # Add spatial patterns if requested
        if self.spatial_pattern:
            logger.info("Adding spatial patterns to gene expression...")
            # Select subset of genes to have spatial patterns
            n_spatial_genes = self.n_genes // 4
            spatial_gene_idx = self.rng.choice(
                self.n_genes, 
                size=n_spatial_genes, 
                replace=False
            )
            
            x = self._spatial_coords["x"].values
            y = self._spatial_coords["y"].values
            
            for gene_idx in spatial_gene_idx:
                # Create spatial gradient or clusters
                if self.rng.random() > 0.5:
                    # Gradient pattern
                    direction = self.rng.random(2)
                    direction = direction / np.linalg.norm(direction)
                    spatial_effect = (x * direction[0] + y * direction[1])
                    spatial_effect = (spatial_effect - spatial_effect.min()) / (spatial_effect.max() - spatial_effect.min())
                else:
                    # Cluster pattern (multiple centers)
                    n_centers = self.rng.integers(2, 5)
                    centers = self.rng.uniform(
                        low=[x.min(), y.min()],
                        high=[x.max(), y.max()],
                        size=(n_centers, 2)
                    )
                    # Distance to nearest center
                    distances = np.zeros((n_total_spots, n_centers))
                    for j, center in enumerate(centers):
                        distances[:, j] = np.sqrt((x - center[0])**2 + (y - center[1])**2)
                    spatial_effect = 1 / (1 + distances.min(axis=1))
                
                # Apply spatial effect (multiply then round to maintain integer counts)
                expression[:, gene_idx] *= (1 + 2 * spatial_effect)
        
        # Add batch effects if requested
        if self.batch_effect:
            logger.info("Adding batch effects...")
            for sample_idx in range(self.n_samples):
                sample_id = f"sample_{sample_idx:03d}"
                sample_mask = self._spatial_coords["sample_id"] == sample_id
                
                # Random batch effect per sample
                batch_multiplier = self.rng.lognormal(mean=0, sigma=0.2, size=self.n_genes)
                expression[sample_mask, :] *= batch_multiplier
        
        # Round to integers and ensure non-negative (preserve count nature)
        expression = np.round(expression).astype(int)
        expression = np.maximum(expression, 0)  # Ensure no negative values
        
        # Create DataFrame with realistic gene names (common protein-coding genes)
        # Use a mix of common housekeeping and marker genes
        common_genes = [
            "GAPDH", "ACTB", "B2M", "PPIA", "RPL13A", "RPLP0", "HSP90AB1",
            "PTPRC", "CD3D", "CD3E", "CD4", "CD8A", "CD19", "MS4A1", "CD79A",
            "CD14", "FCGR3A", "CD68", "LYZ", "S100A8", "S100A9",
            "COL1A1", "COL1A2", "COL3A1", "VIM", "ACTA2", "MYH11",
            "EPCAM", "KRT8", "KRT18", "KRT19", "CDH1",
            "PECAM1", "VWF", "CD34", "FLT1", "KDR",
            "PDGFRA", "PDGFRB", "NG2", "CSPG4",
            "MKI67", "TOP2A", "PCNA", "CCNA2", "CCNB1",
            "TP53", "CDKN1A", "CDKN2A", "RB1", "MYC",
        ]
        
        # Generate gene names - use common genes and add numbered versions if needed
        gene_names = []
        for i in range(self.n_genes):
            if i < len(common_genes):
                gene_names.append(common_genes[i])
            else:
                # Cycle through common genes with numbers
                base_gene = common_genes[i % len(common_genes)]
                suffix = i // len(common_genes)
                gene_names.append(f"{base_gene}.{suffix}")
        
        df = pd.DataFrame(
            expression,
            index=self._spatial_coords.index,
            columns=gene_names
        )
        
        self._gene_expression = df
        logger.info(f"Generated expression data: {df.shape}")
        return df
    
    def generate_cell_types(self) -> pd.DataFrame:
        """Generate cell type labels with spatial organization.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with spot_id as index and cell type labels
        """
        logger.info("Generating cell type labels...")
        
        if self._spatial_coords is None:
            self.generate_spatial_coordinates()
        
        x = self._spatial_coords["x"].values
        y = self._spatial_coords["y"].values
        n_total_spots = len(self._spatial_coords)
        
        # Create spatially organized cell types
        # Use Voronoi-like regions for each cell type
        n_regions = self.n_cell_types
        region_centers = self.rng.uniform(
            low=[x.min(), y.min()],
            high=[x.max(), y.max()],
            size=(n_regions, 2)
        )
        
        # Assign each spot to nearest region (cell type)
        cell_types = np.zeros(n_total_spots, dtype=int)
        for i in range(n_total_spots):
            distances = np.sqrt(
                (x[i] - region_centers[:, 0])**2 + 
                (y[i] - region_centers[:, 1])**2
            )
            cell_types[i] = np.argmin(distances)
        
        # Add some noise: randomly reassign some spots
        noise_fraction = 0.1
        n_noise = int(noise_fraction * n_total_spots)
        noise_idx = self.rng.choice(n_total_spots, size=n_noise, replace=False)
        cell_types[noise_idx] = self.rng.integers(0, self.n_cell_types, size=n_noise)
        
        # Convert to cell type names
        cell_type_labels = [self.cell_type_names[ct] for ct in cell_types]
        
        df = pd.DataFrame(
            {
                "dominantcelltype": cell_type_labels,
                "celltype_numeric": cell_types,
            },
            index=self._spatial_coords.index
        )
        
        self._cell_types = df
        logger.info(f"Generated cell type labels: {df['dominantcelltype'].value_counts().to_dict()}")
        return df
    
    def generate_deconvolution_fractions(self) -> pd.DataFrame:
        """Generate deconvolution fractions for each spot.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with spot_id as index and cell type fractions as columns
        """
        logger.info("Generating deconvolution fractions...")
        
        if self._cell_types is None:
            self.generate_cell_types()
        
        n_total_spots = len(self._spatial_coords)
        
        # Generate fractions with dominant cell type
        fractions = np.zeros((n_total_spots, self.n_cell_types))
        
        for i in range(n_total_spots):
            # Dominant cell type gets higher fraction
            dominant_type = self._cell_types.iloc[i]["celltype_numeric"]
            
            # Generate Dirichlet distribution (sums to 1)
            # Higher alpha for dominant type
            alpha = np.ones(self.n_cell_types) * 0.5
            alpha[dominant_type] = 5.0  # Dominant cell type
            
            fractions[i, :] = self.rng.dirichlet(alpha)
        
        # Create DataFrame
        df = pd.DataFrame(
            fractions,
            index=self._spatial_coords.index,
            columns=self.cell_type_names
        )
        
        self._deconv_fractions = df
        logger.info(f"Generated deconvolution fractions: {df.shape}")
        return df
    
    def generate_metadata(self) -> pd.DataFrame:
        """Generate metadata for each spot.
        
        Returns
        -------
        pd.DataFrame
            DataFrame with metadata including sample_id, patient_id, etc.
        """
        logger.info("Generating metadata...")
        
        if self._spatial_coords is None:
            self.generate_spatial_coordinates()
        
        metadata = {
            "sample_id": self._spatial_coords["sample_id"].values,
            "patient_id": self._spatial_coords["sample_id"].values,  # Same as sample for toy data
            "batch": [f"batch_{int(sid.split('_')[1]) % 2}" for sid in self._spatial_coords["sample_id"]],
            "center": [f"center_{int(sid.split('_')[1]) % 2}" for sid in self._spatial_coords["sample_id"]],
        }
        
        df = pd.DataFrame(metadata, index=self._spatial_coords.index)
        self._metadata = df
        
        logger.info(f"Generated metadata: {df.shape}")
        return df
    
    def generate_all(self) -> Dict[str, pd.DataFrame]:
        """Generate all synthetic data components.
        
        Returns
        -------
        Dict[str, pd.DataFrame]
            Dictionary containing all generated data:
            - 'spatial': spatial coordinates
            - 'expression': gene expression
            - 'cell_types': cell type labels
            - 'deconvolution': deconvolution fractions
            - 'metadata': sample metadata
        """
        logger.info(f"Generating complete toy spatial transcriptomics dataset...")
        logger.info(f"  Samples: {self.n_samples}")
        logger.info(f"  Spots per sample: {self.n_spots_per_sample}")
        logger.info(f"  Genes: {self.n_genes}")
        logger.info(f"  Cell types: {self.n_cell_types}")
        
        spatial = self.generate_spatial_coordinates()
        expression = self.generate_gene_expression()
        cell_types = self.generate_cell_types()
        deconvolution = self.generate_deconvolution_fractions()
        metadata = self.generate_metadata()
        
        logger.info("✓ Toy spatial transcriptomics dataset generated successfully!")
        
        return {
            "spatial": spatial,
            "expression": expression,
            "cell_types": cell_types,
            "deconvolution": deconvolution,
            "metadata": metadata,
        }


# Module-level convenience functions compatible with existing pipeline
_global_generator = None


def _get_or_create_generator(
    n_samples: int = 3,
    n_spots_per_sample: int = 100,
    n_genes: int = 500,
    random_seed: int = 42,
    **kwargs
) -> ToyVisiumDataGenerator:
    """Get or create global generator instance."""
    global _global_generator
    
    if _global_generator is None:
        _global_generator = ToyVisiumDataGenerator(
            n_samples=n_samples,
            n_spots_per_sample=n_spots_per_sample,
            n_genes=n_genes,
            random_seed=random_seed,
            **kwargs
        )
        _global_generator.generate_all()
    
    return _global_generator


def load_toy_spatial_expression(
    n_samples: int = 3,
    n_spots_per_sample: int = 100,
    n_genes: int = 500,
    random_seed: int = 42,
) -> Dict[str, any]:
    """Load toy spatial gene expression data.
    
    Returns
    -------
    Dict[str, any]
        Dictionary with keys 'data' (sparse matrix or array), 'index', 'columns'
        matching the Visium dataset format
    """
    generator = _get_or_create_generator(
        n_samples=n_samples,
        n_spots_per_sample=n_spots_per_sample,
        n_genes=n_genes,
        random_seed=random_seed,
    )
    # Return in the same format as VisiumDataset.get_features()
    # Ensure data is integer type (counts) for compatibility with scVI and other count-based models
    return {
        "data": sparse.csr_array(generator._gene_expression.values.astype(int)),  # Convert to CSR sparse array with integer dtype
        "index": generator._gene_expression.index,
        "columns": generator._gene_expression.columns,
    }


def load_toy_spatial_coordinates(
    n_samples: int = 3,
    n_spots_per_sample: int = 100,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Load toy spatial coordinates.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with imagerow and imagecol columns (matching Visium format)
    """
    generator = _get_or_create_generator(
        n_samples=n_samples,
        n_spots_per_sample=n_spots_per_sample,
        random_seed=random_seed,
    )
    # Return only imagerow and imagecol columns to match Visium format
    return generator._spatial_coords[["imagerow", "imagecol"]]


def load_toy_spatial_labels(
    n_samples: int = 3,
    n_spots_per_sample: int = 100,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Load toy cell type labels.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with sample_id and dominantcelltype columns (matching Visium format)
    """
    generator = _get_or_create_generator(
        n_samples=n_samples,
        n_spots_per_sample=n_spots_per_sample,
        random_seed=random_seed,
    )
    
    # Return sample_id and dominantcelltype to match Visium format
    result = pd.DataFrame({
        "sample_id": generator._metadata["sample_id"],
        "dominantcelltype": generator._cell_types["dominantcelltype"],
    }, index=generator._cell_types.index)
    return result


def load_toy_deconvolution_fractions(
    n_samples: int = 3,
    n_spots_per_sample: int = 100,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Load toy deconvolution fractions.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with deconvolution fractions
    """
    generator = _get_or_create_generator(
        n_samples=n_samples,
        n_spots_per_sample=n_spots_per_sample,
        random_seed=random_seed,
    )
    return generator._deconv_fractions


def load_toy_clinical_data(
    n_samples: int = 3,
    n_spots_per_sample: int = 100,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Load toy clinical data (same as metadata for spatial data).
    
    Returns
    -------
    pd.DataFrame
        DataFrame with clinical/sample metadata
    """
    generator = _get_or_create_generator(
        n_samples=n_samples,
        n_spots_per_sample=n_spots_per_sample,
        random_seed=random_seed,
    )
    return generator._metadata


if __name__ == "__main__":
    # Demo: generate toy spatial data
    logger.info("=== Generating Toy Spatial Transcriptomics Data ===")
    
    generator = ToyVisiumDataGenerator(
        n_samples=3,
        n_spots_per_sample=100,
        n_genes=500,
        n_cell_types=5,
        random_seed=42,
        spatial_pattern=True,
        batch_effect=True,
    )
    
    data = generator.generate_all()
    
    logger.info("\n=== Summary ===")
    for key, df in data.items():
        logger.info(f"{key}: {df.shape}")
        logger.info(f"  Columns: {list(df.columns[:5])}...")
    
    logger.info("\n=== Cell Type Distribution ===")
    logger.info(data['cell_types']['dominantcelltype'].value_counts())

