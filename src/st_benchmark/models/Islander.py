"""Base class for Islander (torch based)."""

# mypy: disable-error-code="assignment, var-annotated"
# removal for losses type annotations and optimizer definition
# ruff: noqa: PLR0915, N999, PLR0912
# for "too many branches" & "Invalid module name"

from collections import defaultdict
from typing import Literal

import numpy as np
import torch
from anndata import AnnData
from loguru import logger
from scvi.model.base import ArchesMixin
from torch.optim.lr_scheduler import ReduceLROnPlateau

from st_benchmark.models.architectures._base_mlp import MLPEasy
from st_benchmark.models.base_methods._base_methods import BaseMethodsAnndata
from st_benchmark.models.utils.dataloader import AnnDataLoader


class Islander(BaseMethodsAnndata, ArchesMixin):  # VAEMethods,
    """Basic Islander model :cite:p:`Wang24`.

    Parameters
    ----------
    adata: AnnData | None, default None,
        AnnData object that has been registered via :meth:`~scvi.model.SCVI.setup_anndata`. If
        ``None``, then the underlying module will not be initialized until training, and a
        :class:`~lightning.pytorch.core.LightningDataModule` must be passed in during training
        (``EXPERIMENTAL``).
    n_hidden: int, default 128
        Number of nodes per hidden layer.
    n_latent: int, default 10
        Dimensionality of the latent space.
    n_layers: int, default 1
        Number of hidden layers used for encoder and decoder NNs.
    dropout_rate: float, default 0.1
        Dropout rate for neural networks.

    latent_distribution: Literal["normal", "ln"], default "normal"
        One of:
        * ``'normal'`` - Normal distribution
        * ``'ln'`` - Logistic normal distribution (Normal(0, I) transformed by softmax)

    **kwargs
        Additional keyword arguments for :class:`~scvi_torch.base_methods.VAE`.
    """

    _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(
        self,
        adata: AnnData | None = None,
        n_hidden: int = 128,
        n_latent: int = 10,
        n_layers: int = 1,
        dropout_rate: float = 0.1,
        **kwargs,
    ):
        super().__init__(adata)

        self._module_kwargs = {
            "n_hidden": n_hidden,
            "n_latent": n_latent,
            "n_layers": n_layers,
            "dropout_rate": dropout_rate,
            **kwargs,
        }
        self._model_summary_string = (
            "Islander model with the following parameters: \n"
            f"n_hidden: {n_hidden}, n_latent: {n_latent}, n_layers: {n_layers}, "
            f"dropout_rate: {dropout_rate}"
        )

        self.module = MLPEasy(
            n_input=self.summary_stats.n_vars,
            n_batch=self.summary_stats.n_batch,
            n_labels=self.summary_stats.n_labels,
            n_hidden=n_hidden,
            n_latent=n_latent,
            n_layers=n_layers,
            dropout_rate=dropout_rate,
            **kwargs,
        )

        self.init_params_ = self._get_init_params(locals())

    def train(
        self,
        max_epochs: int = 5,
        train_size: float = 0.7,
        shuffle_set_split: bool = True,
        batch_size: int = 128,
        early_stopping: bool = False,
        early_stopping_patience: int = 1000,
        optimizer_name: Literal["Adam", "AdamW"] = "Adam",
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        eps: float = 1e-2,
        lr_patience: int = 5,
        lr_factor: float = 0.5,
        lr_threshold: float = 0.0,
        lr_min: float = 0,
    ):
        """Train the model.

        Args:
            max_epochs (int, optional): _description_. Defaults to 5.
            train_size (float, optional): _description_. Defaults to 0.9.
            shuffle_set_split (bool, optional): _description_. Defaults to True.
            batch_size (int, optional): _description_. Defaults to 128.
            early_stopping (bool, optional): _description_. Defaults to False.
            early_stopping_patience (int, optional): _description_. Defaults to 1000.
            optimizer_name (Literal[&quot;Adam&quot;, &quot;AdamW&quot;], optional): _description_. Defaults to "Adam".
            lr (float, optional): _description_. Defaults to 1e-3.
            weight_decay (float, optional): _description_. Defaults to 1e-6.
            eps (float, optional): _description_. Defaults to 1e-2.
            lr_patience (int, optional): _description_. Defaults to 5.
            lr_factor (float, optional): _description_. Defaults to 0.5.
            lr_threshold (float, optional): _description_. Defaults to 0.0.
            lr_min (float, optional): _description_. Defaults to 0.
            n_epochs_kl_warmup (int, optional): _description_. Defaults to 100.
            max_kl_weight (float, optional): _description_. Defaults to 0.8.
            min_kl_weight (float, optional): _description_. Defaults to 0.2.

        Raises
        ------
            ValueError: _description_
        """
        # create the data splitter and the dataoaders

        n_samples = self.adata_manager.adata.n_obs
        n_train = int(n_samples * train_size)
        n_val = n_samples - n_train

        indices = np.arange(n_samples)
        if shuffle_set_split:
            random_state = (
                np.random.RandomState()
            )  # seed=settings.seed  # MUST FIX SEEDS
            indices = random_state.permutation(indices)
        val_idx = indices[:n_val]
        train_idx = indices[n_val : (n_val + n_train)]

        train_dataloader = AnnDataLoader(
            self.adata_manager,
            indices=train_idx,
            batch_size=batch_size,
            shuffle=shuffle_set_split,
            sampler=None,
            drop_last=False,
            data_and_attributes=None,
            iter_ndarray=False,
        )

        val_dataloader = AnnDataLoader(
            self.adata_manager,
            indices=val_idx,
            batch_size=batch_size,
            shuffle=shuffle_set_split,
            sampler=None,
            drop_last=False,
            data_and_attributes=None,
            iter_ndarray=False,
        )

        best_val_loss = float("inf")

        # Optimizer & scheduler initialisation
        params = filter(lambda p: p.requires_grad, self.module.parameters())
        if optimizer_name == "Adam":
            optimizer = torch.optim.Adam(
                params, lr=lr, weight_decay=weight_decay, eps=eps
            )
        elif optimizer_name == "AdamW":
            optimizer = torch.optim.AdamW(
                params, lr=lr, weight_decay=weight_decay, eps=eps
            )
        else:
            raise ValueError("Optimizer not understood.")

        scheduler = ReduceLROnPlateau(
            optimizer,
            patience=lr_patience,
            factor=lr_factor,
            threshold=lr_threshold,
            min_lr=lr_min,
            threshold_mode="abs",
            verbose=True,
        )

        self.losses = defaultdict(list)

        self.train_loss = []
        self.val_loss = []

        for epoch in range(1, max_epochs + 1):
            # Training phase
            self.module.train()
            train_loss = defaultdict(list)

            for _, batch in enumerate(train_dataloader):
                optimizer.zero_grad()
                _, loss = self.forward(batch)
                for key, value in loss.items():
                    if isinstance(value, torch.Tensor):
                        train_loss[key].append(torch.mean(value))

                loss["loss"].backward()
                optimizer.step()

            self.update_losses_epochs(train_loss, "train")
            # Validation phase

            self.module.eval()
            val_loss = defaultdict(list)

            with torch.no_grad():
                for _, batch in enumerate(val_dataloader):
                    _, loss = self.forward(batch)
                    for key, value in loss.items():
                        if isinstance(value, torch.Tensor):
                            val_loss[key].append(torch.mean(value))

            self.update_losses_epochs(val_loss, "val")

            val = sum(val_loss["loss"]) / len(val_dataloader)
            scheduler.step(val)

            # Early stopping logic
            if early_stopping:
                if val < best_val_loss:
                    best_val_loss = val
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1

                if no_improvement_count >= early_stopping_patience:
                    logger.info(
                        f"Early stopping after {epoch} epochs with no improvement."
                    )
                    break

        self.is_trained = True
        # print(self.losses)

    def forward(self, *args, **kwargs):
        """Passthrough to the module's forward method."""
        return self.module(*args, **kwargs)

    ### To update losses dictionnary (to isolate loss components during training for future plots)

    def update_losses_epochs(self, loss: dict, mode: str):
        """Update the losses dict with current epoch."""
        for key, values in loss.items():
            self.losses[mode + "_" + key].append(float(sum(values) / len(values)))
        # self.losses[mode+'_elbo'].append()
