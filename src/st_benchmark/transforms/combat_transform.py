"""Wrapper class for the Combat model."""

import anndata
import scanpy as sc
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit

from st_benchmark.transforms.adata_transform import AdataTransform


class CombatAlignmentTransform(AdataTransform):
    """Wrapper class for the Representation model: Combat.

    Parameters
    ----------
        batch_key : str, optional
            Key for the batch column in the metadata.
        label_key : str, optional
            Key for the label column in the metadata.
        batch_size : (int | None), optional
            Size of minibatches for stochastic optimizers. If the solver is "lbfgs", the
            classifier will not use minibatch, by default 256
        max_num_epochs : int, optional
            Maximum number of iterations if early stopping, by default 300
        early_stopping_use : bool, optional
            Use early stopping in scVI, by default True
        gene_likelihood : str, optional
            Distribution of the decoded data. Can be "nb" (Negative Binomial) or
            "poisson" (Poisson), by default "nb"
        model_output_form : str, optional
            Form of the model output. Can be "latent" (latent representation) or
            "unscaled" (unscaled transcriptome) or "scaled" (scaled raw transcriptome),
            by default "unscaled"
        device : (str | None), optional
            'cpu' or 'cuda', by default "cuda"
        random_state : int, optional
            seed, by default 42
        plan_kwargs : (dict | None), optional
            kwargs passed on to the training function of the scVI model, see
            scvi.train.TrainingPlan, by default None
        model_kwargs : (dict | None), optional
            kwargs passed on to the declaration of the scVI model, see
            scvi.model.SCVI, by default None
        anchor_batch : str, optional
            Batch to use as anchor for the alignment. If None, the first batch
            (alphabetically) in the metadata is used, by default None.
        surgery : bool, optional
            For OODG, by default False

    Attributes
    ----------
        adata: Anndata,
            object where the training data is stored.
        origin_col_id: int,
            Index of the DATA_BATCH_KEY in the 'metadata' features dataframe.
        primary_site_col_id: int,
            Index of the DATA_LABEL_KEY in the 'metadata' features dataframe.
        batch_key: str,
            Key for the batch column in the metadata.
        label_key: str,
            Key for the label column in the metadata.
        anchor_batch: str,
            Batch to use as anchor for the alignment.
    """

    def __init__(
        self,
        batch_key: str,
        label_key: str,
        device: str | None = "cuda",
        modality: str = "rnaseq",
    ):
        super().__init__()
        self.batch_key = batch_key
        self.label_key = label_key
        self.device = device
        self.modality = modality
        self.do_plot_losses = False

        # Where the data will be stored at each training run
        self.adata = None
        self.data_batch_col_id = None
        self.label_col_id = None

    def _init_models(self):
        """Init method to register the Anndata object and initializes the Combat model."""
        pass

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the Combat model according to the given training data X."""
        pass

    def transform(self, batch: types.Batch):
        """Encode the data using the fitted Combat model (scanpy/anndata).

        Parameters
        ----------
        batch : types.Batch
            training data.

        Returns
        -------
        np.ndarray
            encoded data.
        """
        X = batch["features"][self.modality]
        metadata = batch["features"].get("metadata", None)
        if metadata is None:
            raise ValueError("'metadata' not found in batch['features'].")
        # For now, only support sample_id as batch_key, column 0
        if self.batch_key == "sample_id":
            batch_label_col_num = 0
        else:
            raise ValueError(f"Batch key '{self.batch_key}' not supported.")
        batch_labels = metadata[:, batch_label_col_num]
        if hasattr(X, "toarray"):
            X_dense = X.toarray()
        else:
            X_dense = X
        adata = anndata.AnnData(X=X_dense)
        adata.obs[self.batch_key] = batch_labels
        sc.pp.combat(adata, key=self.batch_key)
        batch["features"][f"{self.modality}_aligned"] = adata.X

        # clean up
        del X_dense
        del adata.X

        return batch
