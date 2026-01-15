from collections import defaultdict

import scvi


class SysVI:
    """
    SysVI model wrapper for scvi-tools.

    Parameters
    ----------
    adata : AnnData
        The AnnData object.
    device : str, optional
        The device to use for training.
    embed_categorical_covariates : bool, optional
        Whether to embed categorical covariates.
    model_kwargs : dict, optional
        Additional keyword arguments for the SysVI model.

    Attributes
    ----------
    adata : AnnData
        The AnnData object.
    device : str
        The device to use for training.
    embed_categorical_covariates : bool
        Whether to embed categorical covariates.
    model_kwargs : dict
        Additional keyword arguments for the SysVI model.
    model : scvi.external.SysVI
        The SysVI model.
    losses : dict
        The losses of the SysVI model.
    is_trained : bool
        Whether the model has been trained.
    """

    def __init__(
        self,
        adata,
        device="cuda",
        embed_categorical_covariates=True,
        **model_kwargs,
    ):
        self.adata = adata
        self.device = device
        self.embed_categorical_covariates = embed_categorical_covariates
        self.model_kwargs = model_kwargs
        self.model = None
        self.losses = defaultdict(list)
        self.is_trained = False

    def train(self, max_epochs=200, accelerator="auto", devices="auto", **train_kwargs):
        """
        Train the SysVI model.
        
        Parameters
        ----------
        max_epochs : int, default=200
            Maximum number of epochs for training
        accelerator : str, default="auto"
            Accelerator to use ("auto", "cpu", "gpu", "tpu")
        devices : str, default="auto"
            Devices to use ("auto", "cpu", "gpu", "tpu")
        **train_kwargs
            Additional training arguments including plan_kwargs for loss weights
        """
        # Create the model
        self.model = scvi.external.SysVI(
            self.adata,
            embed_categorical_covariates=self.embed_categorical_covariates,
            **self.model_kwargs
        )

        # Train the model with proper parameters
        self.model.train(
            max_epochs=max_epochs,
            accelerator=accelerator,
            devices=devices,
            **train_kwargs
        )

        # Collect training history/losses
        if hasattr(self.model, "trainer") and hasattr(self.model.trainer, "logger"):
            history = self.model.trainer.logger.history
            if history is not None:
                # Collect various loss components
                for key in history.keys():
                    if "train" in key:
                        self.losses[key] = history[key]

        self.is_trained = True

    def get_latent(self, anndata_loader=None, adata=None, indices=None):
        """
        Get latent representation from the trained model.
        
        Parameters
        ----------
        anndata_loader : AnnDataLoader, optional
            AnnDataLoader for the data. If None, uses self.adata
        adata : AnnData, optional
            AnnData object for the data. If None, uses self.adata
        indices : array-like, optional
            Indices to get latent representation for
            
        Returns
        -------
        np.ndarray
            Latent representation
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before getting latent representation")

        if anndata_loader is not None:
            # For validation data, use the dataloader approach
            return self.model.get_latent_representation(dataloader=anndata_loader)
        if adata is not None:
            # Use the provided adata directly
            return self.model.get_latent_representation(adata=adata)
        raise ValueError("No data provided to get latent representation")
