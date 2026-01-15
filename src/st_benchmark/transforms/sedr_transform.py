"""Wrapper class for the SEDR model."""

import os
import random

import numpy as np
import SEDR
import torch
from anndata import AnnData
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from sklearn.decomposition import PCA

from st_benchmark.transforms.adata_transform import AdataTransform


class SEDRAlignmentTransform(AdataTransform):
    """Wrapper class for the SEDR model."""

    def __init__(
        self,
        batch_key: str,
        label_key: str,
        device: str = "cuda",
        n_epochs: int = 200,
        random_seed: int = 2023,
        modality: str = "visium",
        n_pca_components: int = 200,
        k_neighbors: int = 12,
        mode: str = "clustering",
        max_negative_samples: int = 500,
    ):
        super().__init__(modality=modality)
        self.DATA_BATCH_KEY = batch_key
        self.DATA_LABEL_KEY = label_key
        self.device = device
        self.n_epochs = n_epochs
        self.random_seed = random_seed
        self.n_pca_components = n_pca_components
        self.k_neighbors = k_neighbors
        self.mode = mode
        self.max_negative_samples = max_negative_samples
        self.do_plot_losses = False  # SEDR doesn't store training losses
        self.model = None



    def _create_efficient_mask(self, adj_label, cell_num, N=1, max_negative_samples=None):
        """
        Create mask using SEDR's original algorithm but on CPU to avoid GPU memory issues.
        """
        # Get original adjacency indices and values (keep on CPU)
        orig_indices = adj_label.indices().cpu()
        orig_values = adj_label.values().cpu()

        # SEDR's original algorithm (CPU version)
        idx = orig_indices
        list_non_neighbor = []

        for i in range(0, cell_num):
            neighbor = idx[1, torch.where(idx[0, :] == i)[0]]
            n_selected = len(neighbor) * N

            # Limit negative samples if specified
            if max_negative_samples is not None:
                n_selected = min(n_selected, max_negative_samples)

            # non neighbors
            total_idx = torch.arange(0, cell_num, dtype=torch.float32)
            non_neighbor = total_idx[~torch.isin(total_idx, neighbor)]

            if len(non_neighbor) > 0:
                indices = torch.randperm(len(non_neighbor), dtype=torch.float32)
                random_non_neighbor = indices[:n_selected]
                list_non_neighbor.append(random_non_neighbor)
            else:
                list_non_neighbor.append(torch.tensor([], dtype=torch.float32))

        x = torch.repeat_interleave(orig_indices[0], N)
        y = torch.concat(list_non_neighbor)

        indices = torch.stack([x, y])
        indices = torch.concat([orig_indices, indices], axis=1)

        value = torch.concat([orig_values, torch.zeros(len(x), dtype=torch.float32)])
        adj_mask = torch.sparse_coo_tensor(indices, value, (cell_num, cell_num))

        return adj_mask

    def _preprocess_adata_batch_integration(self, adata: AnnData):
        """
        Preprocess AnnData for SEDR using batch integration strategy.
        Creates block diagonal adjacency matrix following SEDR tutorial approach.
        """
        # Get unique batch names
        batch_names = adata.obs[self.DATA_BATCH_KEY].unique()
        logger.info(f"Processing {len(batch_names)} batches for SEDR batch integration")

        # Process each batch separately and combine
        adata_combined = None
        graph_dict_combined = None

        for i, batch_name in enumerate(batch_names):
            logger.info(f"Processing batch {i+1}/{len(batch_names)}: {batch_name}")
            batch_mask = adata.obs[self.DATA_BATCH_KEY] == batch_name
            adata_batch = adata[batch_mask].copy()
            adata_batch.obs['batch_name'] = batch_name
            adata_X = PCA(n_components=self.n_pca_components, random_state=42).fit_transform(adata_batch.X)
            adata_batch.obsm['X_pca'] = adata_X
            graph_dict_batch = SEDR.graph_construction(adata_batch, self.k_neighbors)
            if i == 0:
                adata_combined = adata_batch
                graph_dict_combined = graph_dict_batch
            else:
                var_names = adata_combined.var_names.intersection(adata_batch.var_names)
                adata_combined = adata_combined[:, var_names]
                adata_batch = adata_batch[:, var_names]
                import anndata as ad
                adata_combined = ad.concat([adata_combined, adata_batch])
                graph_dict_combined = SEDR.combine_graph_dict(graph_dict_combined, graph_dict_batch)

        # Add pre-computed efficient mask to graph_dict
        logger.info("Creating memory-efficient mask...")
        graph_dict_combined['mask'] = self._create_efficient_mask(
            graph_dict_combined['adj_label'],
            len(adata_combined),
            N=1,
            max_negative_samples=self.max_negative_samples
        )

        logger.info(f"Batch integration completed. Final shape: {adata_combined.shape}")
        return adata_combined, graph_dict_combined

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the SEDR model according to the given training data."""
        super().fit(train_dataset)

        # Set random seed
        SEDR.fix_seed(self.random_seed)
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)

        # Ensure spatial coordinates are present
        if (
            hasattr(self, "modality")
            and hasattr(self, "adata")
            and "spatial" in train_dataset.features_dataframes
        ):
            spatial = train_dataset.features_dataframes["spatial"]
            if hasattr(self.adata, "obs") and not spatial.index.equals(
                self.adata.obs.index
            ):
                spatial = spatial.loc[self.adata.obs.index]
            self.adata.obsm["spatial"] = spatial.values

        # Preprocess data using batch integration strategy
        adata_processed, graph_dict = self._preprocess_adata_batch_integration(self.adata)

        # Create and train SEDR model
        logger.info("Creating SEDR model...")
        self.model = SEDR.Sedr(
            adata_processed.obsm['X_pca'],
            graph_dict,
            mode=self.mode,
            device=self.device
        )

        # Note: Multi-GPU support removed as it doesn't help with memory issues
        # and SEDR doesn't natively support DataParallel

        logger.info(f"Training SEDR model for {self.n_epochs} epochs...")
        # Use SEDR's train_with_dec method
        self.model.train_with_dec(N=1)

        # Save the trained model
        import tempfile
        self.model_save_path = os.path.join(tempfile.gettempdir(), f"sedr_model_{id(self)}.pt")
        self.model.save_model(self.model_save_path)
        logger.info(f"Saved trained SEDR model to {self.model_save_path}")

        # Extract features
        sedr_feat, _, _, _ = self.model.process()
        self.adata.obsm['SEDR'] = sedr_feat

        logger.info("SEDR training completed successfully!")
        return self

    def transform(self, batch: types.Batch):
        """Return the SEDR embedding for the batch using the trained model."""
        adata = super().transform(batch)

        # Ensure spatial coordinates are present
        if "spatial" in batch["features"]:
            adata.obsm["spatial"] = batch["features"]["spatial"]
        if "spatial" not in adata.obsm:
            raise ValueError(
                "Spatial coordinates are required for SEDR but were not found in the batch or AnnData."
            )

        # Use SEDR batch integration strategy: create block diagonal adjacency matrix
        adata_processed, graph_dict = self._preprocess_adata_batch_integration(adata)

        # Create SEDR model and load the trained weights
        sedr_net = SEDR.Sedr(
            adata_processed.obsm['X_pca'],
            graph_dict,
            mode=self.mode,
            device=self.device
        )

        # Load the trained model weights
        if hasattr(self, 'model_save_path') and os.path.exists(self.model_save_path):
            sedr_net.load_model(self.model_save_path)
            logger.info("Loaded trained SEDR model for inference")
        else:
            logger.warning("No saved model found, using untrained model for inference")

        # Extract features
        sedr_feat, _, _, _ = sedr_net.process()
        emb = sedr_feat

        batch["features"][f"{self.modality}_aligned"] = emb
        return batch

    def __del__(self):
        """Clean up temporary model file when the transform is destroyed."""
        if hasattr(self, 'model_save_path') and os.path.exists(self.model_save_path):
            try:
                os.remove(self.model_save_path)
                logger.info(f"Cleaned up temporary model file: {self.model_save_path}")
            except OSError as e:
                logger.warning(f"Failed to clean up temporary model file: {e}")
