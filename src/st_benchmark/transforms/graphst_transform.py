"""Wrapper class for the GraphST model."""

# Import GraphST from the local repo
import sys
from pathlib import Path

import torch
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit

from st_benchmark.transforms.adata_transform import AdataTransform


sys.path.append(
    str(Path(__file__).resolve().parent.parent.parent / "repos" / "GraphST" / "GraphST")
)
from GraphST import GraphST


class GraphSTAlignmentTransform(AdataTransform):
    """Wrapper class for the GraphST model."""

    def __init__(
        self,
        device: str = "cuda",
        learning_rate: float = 0.001,
        epochs: int = 600,
        dim_output: int = 64,
        random_seed: int = 41,
        alpha: float = 10,
        beta: float = 1,
        theta: float = 0.1,
        lamda1: float = 10,
        lamda2: float = 1,
        deconvolution: bool = False,
        datatype: str = "10X",
        modality: str = "visium",
    ):
        super().__init__(modality=modality)
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.dim_output = dim_output
        self.random_seed = random_seed
        self.alpha = alpha
        self.beta = beta
        self.theta = theta
        self.lamda1 = lamda1
        self.lamda2 = lamda2
        self.deconvolution = deconvolution
        self.datatype = datatype
        self.graphst_model = None

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the GraphST model according to the given training data X."""
        super().fit(train_dataset)
        logger.info("Fitting GraphST model...")
        self.graphst_model = GraphST(
            adata=self.adata,
            device=self.device,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            dim_output=self.dim_output,
            random_seed=self.random_seed,
            alpha=self.alpha,
            beta=self.beta,
            theta=self.theta,
            lamda1=self.lamda1,
            lamda2=self.lamda2,
            deconvolution=self.deconvolution,
            datatype=self.datatype,
        )
        self.adata = self.graphst_model.train()
        return self

    def transform(self, batch: types.Batch):
        """Return the GraphST embedding for the batch."""
        adata = super().transform(batch)
        # If the embedding is not present, raise an error
        if "emb" not in adata.obsm:
            raise ValueError(
                "GraphST embedding ('emb') not found in AnnData.obsm. Did you call fit()?"
            )
        emb = adata.obsm["emb"]
        batch["features"][f"{self.modality}_aligned"] = emb
        return batch
