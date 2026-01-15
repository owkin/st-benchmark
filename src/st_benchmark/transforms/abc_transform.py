"""Wrapper class for the ABC model."""

import gc
from typing import Literal

import scvi
import torch
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit

from st_benchmark.models.ABC import ABC
from st_benchmark.transforms.adata_transform import AdataTransform


class ABCAlignmentTransform(AdataTransform):
    """Wrapper class for the Representation model: ABC.

    Parameters
    ----------
        repr_dim : int, optional
            Size of the representation dimension, by default 10
        hidden_n_layers : int, optional
            number of hidden layers, by default 1
        hidden_n_units_first : int, optional
            number of units of the first hidden layer, by default 128
        dropout : float, optional
            Probability p corresponding to all hidden layers. During
           training, randomly zeroes (with p probability) some units of the hidden
           layers, by default 0.1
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
        ref_path: str,
            Path to the reference model.
        DATA_BATCH_KEY: str,
            Key for the batch column in the metadata.
        DATA_LABEL_KEY: str,
            Key for the label column in the metadata.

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
        surgery: bool,
            For OODG, by default False
        ref_path: str,
            Path to the reference model.
        modality: str,
            Modality of the data, by default "rnaseq"
    """

    def __init__(
        self,
        repr_dim: int = 10,
        hidden_n_layers: int = 1,
        hidden_n_units_first: int = 128,
        dropout: float = 0.1,
        batch_size: int | None = 256,
        max_num_epochs: int = 10,
        early_stopping_use: bool = True,
        gene_likelihood: str = "nb",
        model_output_form: Literal["latent", "scaled", "unscaled"] = "unscaled",
        device: str | None = "cuda",
        random_state: int = 42,
        plan_kwargs: dict | None = None,
        model_kwargs: dict | None = None,
        anchor_batch: str | None = None,
        surgery: bool = False,
        ref_path: str = "basemodel/scvi/",
        DATA_BATCH_KEY: str = "sample_id",
        DATA_LABEL_KEY: str = "celltype",
    ):
        super().__init__(DATA_BATCH_KEY, DATA_LABEL_KEY)
        self.random_state = random_state
        torch.manual_seed(self.random_state)
        scvi.settings.seed = self.random_state
        self.repr_dim = repr_dim
        self.hidden_n_layers = hidden_n_layers
        self.hidden_n_units_first = hidden_n_units_first
        self.dropout = dropout
        self.max_num_epochs = max_num_epochs
        self.batch_size = batch_size
        self.early_stopping_use = early_stopping_use
        self.gene_likelihood = gene_likelihood
        self.model_output_form = model_output_form
        self.device = device
        if plan_kwargs is None:
            plan_kwargs = {}
        self.plan_kwargs = plan_kwargs
        if model_kwargs is None:
            model_kwargs = {}
        self.model_kwargs = model_kwargs
        self.DATA_BATCH_KEY = DATA_BATCH_KEY
        self.DATA_LABEL_KEY = DATA_LABEL_KEY

        # Where the data will be stored at each training run
        self.adata = None
        self.data_batch_col_id = None
        self.label_col_id = None
        self.anchor_batch = anchor_batch

        # For OODG
        self.surgery = surgery
        # self.model_tr = ABC(None)
        self.ref_path = ref_path

        # to check if there are losses for the plots
        self.do_plot_losses = True

    def _init_models(self):
        """Init method to register the Anndata object and initializes the scVI model."""
        ABC.setup_anndata(
            self.adata,
            batch_key=self.DATA_BATCH_KEY,
            labels_key=self.DATA_LABEL_KEY,
        )

        # pylint: disable=attribute-defined-outside-init
        self.model = ABC(
            self.adata,
            n_hidden=self.hidden_n_units_first,
            n_latent=self.repr_dim,
            n_layers=self.hidden_n_layers,
            dropout_rate=self.dropout,
            gene_likelihood=self.gene_likelihood,
            **self.model_kwargs,
        )

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the scVI model according to the given training data X.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            training data.

        Returns
        -------
        ScVIAlignmentTransform
            self with fitted decoder/encoder.
        """
        # Setup adata

        super().fit(train_dataset)
        if self.anchor_batch is None:
            self.anchor_batch = sorted(self.adata.obs[self.DATA_BATCH_KEY].unique())[0]

        # Initialize model
        self._init_models()
        # Fit model
        # use_gpu = self.device == "cuda"

        self.model.train(
            log_every_n_steps=5,
            max_epochs=self.max_num_epochs,
            # use_gpu=use_gpu,
            train_size=0.7,
            batch_size=self.batch_size,
            early_stopping=self.early_stopping_use,
        )

        del self.adata
        gc.collect()

        if self.surgery:
            self.model.save(self.ref_path, overwrite=True)

        return self.model.module

    def transform(self, batch: types.Batch):
        """Encode the data using the fitted scVI model.

        Parameters
        ----------
        batch : types.Batch
            training data.

        Returns
        -------
        np.ndarray
            encoded data.
        """
        adata = super().transform(batch)

        if self.surgery:
            # ensure the surgery is performed only the first time the transform is applied
            # if self.model_tr is None:
            print("\n -> START SURGERY")
            self.model_tr = ABC.load_query_data(
                adata, self.model, freeze_dropout=True, accelerator="cpu"
            )
            self.model_tr.train(max_epochs=self.max_num_epochs // 2)
            print("\n ---> DONE")

        else:
            self.model_tr = self.model

        if self.model_output_form == "latent":
            scvi_output = self.model_tr.get_latent_representation(adata)
        else:
            lib_size = "latent" if self.model_output_form == "scaled" else 1.0
            scvi_output = self.model_tr.get_normalized_expression(
                adata, transform_batch=self.anchor_batch, library_size=lib_size
            ).values
            batch["feature_names"]["rnaseq_aligned"] = batch["feature_names"]["rnaseq"]
        batch["features"]["rnaseq_aligned"] = scvi_output

        del adata
        gc.collect()

        return batch
