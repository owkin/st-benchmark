from collections import defaultdict

import scvi


class scVIVA:
    """
    scVIVA model wrapper for scvi-tools.
    
    scVIVA (Spatial Cell Variational Inference with Autoencoder) integrates
    spatial information, niche composition, and gene expression for spatial
    transcriptomics data analysis.

    Parameters
    ----------
    adata : AnnData
        The AnnData object with spatial, niche composition, and expression data.
    device : str, optional
        The device to use for training.
    model_kwargs : dict, optional
        Additional keyword arguments for the scVIVA model.

    Attributes
    ----------
    adata : AnnData
        The AnnData object.
    device : str
        The device to use for training.
    model_kwargs : dict
        Additional keyword arguments for the scVIVA model.
    model : scvi.external.SCVIVA
        The scVIVA model.
    losses : dict
        The losses of the scVIVA model.
    is_trained : bool
        Whether the model has been trained.
    """

    def __init__(
        self,
        adata,
        device="cuda",
        **model_kwargs,
    ):
        self.adata = adata
        self.device = device
        self.model_kwargs = model_kwargs
        self.model = None
        self.losses = defaultdict(list)
        self.is_trained = False

    def train(self, max_epochs=400, accelerator="auto", devices="auto", **train_kwargs):
        """
        Train the scVIVA model.
        
        Parameters
        ----------
        max_epochs : int, default=400
            Maximum number of epochs for training
        accelerator : str, default="auto"
            Accelerator to use ("auto", "cpu", "gpu", "tpu")
        devices : str, default="auto"
            Devices to use ("auto", "cpu", "gpu", "tpu")
        **train_kwargs
            Additional training arguments
        """
        # Create the model
        self.model = scvi.external.SCVIVA(self.adata, **self.model_kwargs)

        # Train the model with proper parameters
        self.model.train(
            max_epochs=max_epochs,
            check_val_every_n_epoch=1,
            accelerator=accelerator,
            devices=devices,
            **train_kwargs,
        )

        # Collect training history/losses
        if hasattr(self.model, "history") and self.model.history is not None:
            self.losses["train_loss"] = self.model.history.get("elbo_train", [])
            self.losses["val_loss"] = self.model.history.get("elbo_validation", [])

        self.is_trained = True

    def get_latent(self, adata=None, indices=None):
        """
        Get latent representation from the trained model.
        
        Parameters
        ----------
        adata : AnnData, optional
            AnnData object to get latent representation for. If None, uses self.adata
        indices : array-like, optional
            Indices to get latent representation for
            
        Returns
        -------
        np.ndarray
            Latent representation
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting latent representation")

        if adata is None:
            adata = self.adata

        return self.model.get_latent_representation(adata, indices=indices)
