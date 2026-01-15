"""Wrapper returning Adata object from st_benchmark BaseTransform."""

import anndata as ad
import pandas as pd
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from st_benchmark.core import BaseTransform
from scipy import sparse


class AdataTransform(BaseTransform):
    """Wrapper class to create anndata objects from st_benchmark objects.

    Attributes
    ----------
        adata: Anndata,
            object where the training data is stored.
        data_batch_col_id: int,
            Index of the origin_col_id in the 'metadata' features dataframe.
        label_col_id: int,
            Index of the primary_site_col_id in the 'metadata' features dataframe.
        batch_key: str,
            Key for the batch column in the metadata.
        label_key: str,
            Key for the label column in the metadata.
        anchor_batch: str,
            Batch to use as anchor for the alignment.
    """

    def __init__(
        self,
        modality: str = "rnaseq",
        DATA_BATCH_KEY: str = "sample_id",
        DATA_LABEL_KEY: str = "celltype",
    ):
        self.modality = modality
        self.adata = None
        self.data_batch_col_id = None
        self.label_col_id = None
        self.batch_key = DATA_BATCH_KEY
        self.label_key = DATA_LABEL_KEY

    def fit(self, train_dataset: MultiDatasetSplit):
        """Create the `self.adata` object.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            training data.

        Returns
        -------
        ScVIAlignmentTransform
            self with fitted decoder/encoder.
        """
        # if train_dataset.features_datasets["rnaseq"].is_csr_array:
        x = train_dataset.get_x(self.modality)

        self.data_batch_col_id = (
            train_dataset.features_dataframes["metadata"].columns.values
            == self.DATA_BATCH_KEY
        ).argmax()
        self.label_col_id = (
            train_dataset.features_dataframes["metadata"].columns.values
            == self.DATA_LABEL_KEY
        ).argmax()
        metadata = train_dataset.labels_dataframes["celltype"]
        adata = ad.AnnData(
            X=sparse.csr_matrix(x),
            obs=metadata,
        )

        # Setup Anndata
        self.adata = adata

        return self

    def transform(self, batch: types.Batch):
        """Return an anndata object with counts and metadata.

        Parameters
        ----------
        batch : types.Batch
            training data.

        Returns
        -------
        anndata.AnnData
            AnnData object.
        """
        x = batch["features"][self.modality]
        origin = batch["features"]["metadata"][:, self.data_batch_col_id]
        label = batch["features"]["metadata"][:, self.label_col_id]
        obs = pd.DataFrame({self.DATA_BATCH_KEY: origin, self.DATA_LABEL_KEY: label})

        adata = ad.AnnData(X=sparse.csr_matrix(x), obs=obs)

        return adata
