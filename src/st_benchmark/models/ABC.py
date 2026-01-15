"""Base class for ABC model (torch based)."""

# mypy: disable-error-code="assignment, var-annotated, empty-body"
# ruff: noqa: PLR0915, PLR0912, N999

from collections import defaultdict
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from anndata import AnnData
from loguru import logger
from scvi.model._utils import _init_library_size
from scvi.model.base import ArchesMixin
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from st_benchmark.models.architectures._base_abc import ABCBase
from st_benchmark.models.base_methods._base_methods import BaseMethodsAnndata
from st_benchmark.models.base_methods._base_vae_components import Classifier
from st_benchmark.models.base_methods._keys import REGISTRY_KEYS
from st_benchmark.models.utils.dataloader import AnnDataLoader


class ABC(ArchesMixin, BaseMethodsAnndata):  # VAEMethods,
    """Autoencoder-based Batch Correction (ABC) :cite:p:`Danino24`.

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

    dispersion: Literal["gene", "gene-batch", "gene-label", "gene-cell"], default "gene"
        One of the following:
        * ``'gene'`` - dispersion parameter of NB is constant per gene across cells
        * ``'gene-batch'`` - dispersion can differ between different batches
        * ``'gene-label'`` - dispersion can differ between different labels
        * ``'gene-cell'`` - dispersion can differ for every gene in every cell

    gene_likelihood: Literal["zinb", "nb", "poisson"], default "zinb"
        One of:
        * ``'nb'`` - Negative binomial distribution
        * ``'zinb'`` - Zero-inflated negative binomial distribution
        * ``'poisson'`` - Poisson distribution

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
        dispersion: Literal["gene", "gene-batch", "gene-label", "gene-cell"] = "gene",
        gene_likelihood: Literal["zinb", "nb", "poisson"] = "zinb",
        latent_distribution: Literal["normal", "ln"] = "normal",
        **kwargs,
    ):
        super().__init__(adata)

        self._module_kwargs = {
            "n_hidden": n_hidden,
            "n_latent": n_latent,
            "n_layers": n_layers,
            "dropout_rate": dropout_rate,
            "dispersion": dispersion,
            "gene_likelihood": gene_likelihood,
            "latent_distribution": latent_distribution,
            **kwargs,
        }
        self._model_summary_string = (
            "SCVI model with the following parameters: \n"
            f"n_hidden: {n_hidden}, n_latent: {n_latent}, n_layers: {n_layers}, "
            f"dropout_rate: {dropout_rate}, dispersion: {dispersion}, "
            f"gene_likelihood: {gene_likelihood}, latent_distribution: {latent_distribution}."
        )

        if REGISTRY_KEYS.CAT_COVS_KEY in self.adata_manager.data_registry:
            n_cats_per_cov = self.adata_manager.get_state_registry(
                REGISTRY_KEYS.CAT_COVS_KEY
            ).n_cats_per_key
        else:
            n_cats_per_cov = None

        n_batch = self.summary_stats.n_batch
        use_size_factor_key = (
            REGISTRY_KEYS.SIZE_FACTOR_KEY in self.adata_manager.data_registry
        )
        library_log_means, library_log_vars = None, None
        if not use_size_factor_key and self.minified_data_type is None:
            library_log_means, library_log_vars = _init_library_size(
                self.adata_manager, n_batch
            )
        self.module = ABCBase(
            n_input=self.summary_stats.n_vars,
            n_batch=n_batch,
            n_labels=self.summary_stats.n_labels,
            n_continuous_cov=self.summary_stats.get("n_extra_continuous_covs", 0),
            n_cats_per_cov=n_cats_per_cov,
            n_hidden=n_hidden,
            n_latent=n_latent,
            n_layers=n_layers,
            dropout_rate=dropout_rate,
            dispersion=dispersion,
            gene_likelihood=gene_likelihood,
            latent_distribution=latent_distribution,
            use_size_factor_key=use_size_factor_key,
            library_log_means=library_log_means,
            library_log_vars=library_log_vars,
            **kwargs,
        )
        self.module.minified_data_type = self.minified_data_type

        self.init_params_ = self._get_init_params(locals())

        self.adv_module = Classifier(
            n_input=self.summary_stats.n_vars,  # + self.summary_stats.n_labels,
            n_hidden=128,
            n_labels=n_batch,
            n_layers=2,
        )

        self.adv_criterion = nn.CrossEntropyLoss()

    def train(
        self,
        log_every_n_steps: int = 100,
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
        adversarial_ratio: int = 50,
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

        # Optimizer & scheduler initialisation
        params = filter(
            lambda p: p.requires_grad,
            list(self.module.z_encoder.parameters())
            + list(self.module.l_encoder.parameters())
            + list(self.module.decoder.parameters()),
        )
        if optimizer_name == "Adam":
            optimizer_ae = torch.optim.Adam(
                params, lr=lr, weight_decay=weight_decay, eps=eps
            )
        elif optimizer_name == "AdamW":
            optimizer_ae = torch.optim.AdamW(
                params, lr=lr, weight_decay=weight_decay, eps=eps
            )
        else:
            raise ValueError("Optimizer not understood.")
        scheduler_ae = ReduceLROnPlateau(
            optimizer_ae,
            patience=lr_patience,
            factor=lr_factor,
            threshold=lr_threshold,
            min_lr=lr_min,
            threshold_mode="abs",
            verbose=True,
        )

        params = filter(lambda p: p.requires_grad, self.adv_module.parameters())
        if optimizer_name == "Adam":
            optimizer_adv = torch.optim.Adam(
                params, lr=lr, weight_decay=weight_decay, eps=eps
            )
        elif optimizer_name == "AdamW":
            optimizer_adv = torch.optim.AdamW(
                params, lr=lr, weight_decay=weight_decay, eps=eps
            )
        else:
            raise ValueError("Optimizer not understood.")
        scheduler_adv = ReduceLROnPlateau(
            optimizer_adv,
            patience=lr_patience,
            factor=lr_factor,
            threshold=lr_threshold,
            min_lr=lr_min,
            threshold_mode="abs",
            verbose=True,
        )

        self.losses = defaultdict(list)

        for epoch in tqdm(range(1, max_epochs + 1)):
            # Training phase
            # torch.autograd.set_detect_anomaly(True)
            self.module.train()
            self.adv_module.train()

            train_loss = defaultdict(list)

            for _, batch in enumerate(train_dataloader):
                optimizer_adv.zero_grad()
                _, embedded_batch = self.module.forward(batch, compute_loss=False)
                # adv_input = torch.concat([embedded_batch["px"], one_hot(batch["labels"], self.summary_stats.n_labels)], dim= 1)
                adv_input = embedded_batch["px"]
                adv_predictions = self.adv_module(adv_input)

                adv_loss = self.adv_criterion(
                    adv_predictions, batch["batch"].squeeze(1)
                ) * adversarial_ratio + compute_model_parameters_norm(self.adv_module)
                adv_loss.backward()
                optimizer_adv.step()

                optimizer_ae.zero_grad()
                _, embedded_batch = self.module.forward(batch, compute_loss=False)
                # adv_input = torch.concat([embedded_batch["px"], one_hot(batch["labels"], self.summary_stats.n_labels)], dim= 1)
                adv_input = embedded_batch["px"]
                adv_predictions = self.adv_module(adv_input)

                ae_loss = multi_class_cross_entropy_loss(
                    adv_predictions, batch["batch"].squeeze(1)
                )
                ae_loss.backward()
                optimizer_ae.step()

                optimizer.zero_grad()
                _, _, loss = self.module.forward(batch, compute_loss=True)
                # _, loss = self.training_step(batch, batch_idx)

                # loss["loss"] -= adv_loss.detach()
                loss["loss"].backward()

                optimizer.step()

                loss["adversarial_loss"] = adv_loss
                loss["autoencoder_loss"] = ae_loss

                for key, value in loss.items():
                    if isinstance(value, torch.Tensor):
                        train_loss[key].append(torch.mean(value))

            self.update_losses_epochs(train_loss, "train")
            # Validation phase

            self.module.eval()
            self.adv_module.eval()
            val_loss = defaultdict(list)

            with torch.no_grad():
                for _, batch in enumerate(val_dataloader):
                    _, embedded_batch, loss = self.module.forward(
                        batch, compute_loss=True
                    )

                    adv_input = embedded_batch["px"]
                    adv_predictions = self.adv_module(adv_input)

                    adv_loss = self.adv_criterion(
                        adv_predictions, batch["batch"].squeeze(1)
                    ) * adversarial_ratio + compute_model_parameters_norm(
                        self.adv_module
                    )
                    ae_loss = multi_class_cross_entropy_loss(
                        adv_predictions, batch["batch"].squeeze(1)
                    )

                    loss["adversarial_loss"] = adv_loss
                    loss["autoencoder_loss"] = ae_loss

                    for key, value in loss.items():
                        if isinstance(value, torch.Tensor):
                            val_loss[key].append(torch.mean(value))

            self.update_losses_epochs(val_loss, "val")
            # breakpoint()
            val = sum(val_loss["loss"]) / len(val_dataloader)
            scheduler.step(val)
            scheduler_adv.step(sum(val_loss["adversarial_loss"]) / len(val_dataloader))
            scheduler_ae.step(sum(val_loss["autoencoder_loss"]) / len(val_dataloader))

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

    def forward(self, *args, **kwargs):
        """Passthrough to the module's forward method."""
        return self.module(*args, **kwargs)

    ### To update losses dictionnary (to isolate loss components during training for future plots)

    def update_losses_epochs(self, loss: dict, mode: str):
        """Update the losses dict with current epoch."""
        for key, values in loss.items():
            self.losses[mode + "_" + key].append(float(sum(values) / len(values)))
        # self.losses[mode+'_elbo'].append()


def compute_model_parameters_norm(model):
    """Compute the L2 norm of the model's parameters.

    Parameters
    ----------
    model (torch.nn.Module): The model whose parameters' norm needs to be computed.

    Returns
    -------
    float: L2 norm of the model's parameters.
    """
    total_norm = 0.0

    # Iterate through all parameters of the model
    for param in model.parameters():
        param_norm = param.norm(2)  # Compute L2 norm of parameter
        total_norm += param_norm.item() ** 2  # Add square of parameter norm to total

    # Take square root of the sum of squares to get the overall L2 norm
    total_norm = total_norm**0.5

    return total_norm


def one_hot(index: torch.Tensor, n_cat: int) -> torch.Tensor:
    """One hot a tensor of categories."""
    onehot = torch.zeros(index.size(0), n_cat, device=index.device)
    onehot.scatter_(1, index.type(torch.long), 1)
    return onehot.type(torch.float32)


def multi_class_cross_entropy_loss(y_pred, y_true):
    """Compute multi-class cross entropy loss calculation.

    Parameters
    ----------
    y_true (torch.Tensor): True class labels (integers).
    y_pred (torch.Tensor): Predicted class probabilities (logits).

    Returns
    -------
    torch.Tensor: Multi-class cross entropy loss.
    """
    # Apply softmax to get predicted probabilities
    y_pred = F.softmax(y_pred, dim=1)

    # Ensure predictions are within valid range for log operation
    y_pred = torch.clamp(y_pred, min=1e-9, max=1 - 1e-9)

    # Compute log(1 - predicted probabilities)
    log_one_minus_y_pred = torch.log(1 - y_pred)

    # One-hot encode the true labels
    y_true_one_hot = F.one_hot(y_true, num_classes=y_pred.size(1)).float()

    # Compute multi-class cross entropy loss
    loss = -torch.sum(y_true_one_hot * log_one_minus_y_pred, dim=1)

    # Return mean loss
    return torch.mean(loss)
