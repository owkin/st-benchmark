from collections import defaultdict
from typing import Literal

import numpy as np
import pandas as pd
import torch
from loguru import logger
from st_benchmark.core import MultiDatasetSplit
from torch.optim.lr_scheduler import ReduceLROnPlateau

from st_benchmark.models.architectures._base_deconv import BaseDeconv


class DeconvolutionRegression:
    """Standalone deconvolution regression model using neural networks.
    
    This model predicts deconvolution fractions (cell type proportions) from aligned spatial transcriptomics data.
    """

    def __init__(
        self,
        input_dim: int | None = None,
        output_dim: int | None = None,
    ):
        """Initialize the deconvolution regression model.
        
        Parameters
        ----------
        input_dim : int, optional
            Input dimension (number of features). If None, will be set during training.
        output_dim : int, optional
            Output dimension (number of cell types). If None, will be set during training.
        """
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.module = None
        self.is_trained = False
        self.losses = defaultdict(list)
        self.column_names = None

    def train(
        self,
        train_data: np.ndarray,
        label_data: pd.DataFrame,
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

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            Training dataset containing aligned features
        label_dataset : pd.DataFrame
            Target deconvolution fractions
        max_epochs : int, optional
            Maximum number of training epochs, by default 5
        train_size : float, optional
            Fraction of data to use for training, by default 0.7
        shuffle_set_split : bool, optional
            Whether to shuffle data before splitting, by default True
        batch_size : int, optional
            Batch size for training, by default 128
        early_stopping : bool, optional
            Whether to use early stopping, by default False
        early_stopping_patience : int, optional
            Number of epochs to wait before early stopping, by default 1000
        optimizer_name : str, optional
            Optimizer to use ("Adam" or "AdamW"), by default "Adam"
        lr : float, optional
            Learning rate, by default 1e-3
        weight_decay : float, optional
            Weight decay, by default 1e-6
        eps : float, optional
            Epsilon for optimizer, by default 1e-2
        lr_patience : int, optional
            Learning rate scheduler patience, by default 5
        lr_factor : float, optional
            Learning rate reduction factor, by default 0.5
        lr_threshold : float, optional
            Learning rate threshold, by default 0.0
        lr_min : float, optional
            Minimum learning rate, by default 0
        """
        # Get the aligned data and deconvolution fractions
        aligned_data = train_data
        deconv_fractions = label_data
        self.column_names = deconv_fractions.columns

        # Set dimensions if not provided
        if self.input_dim is None:
            self.input_dim = aligned_data.shape[1]
        if self.output_dim is None:
            self.output_dim = deconv_fractions.shape[1]

        # Store the datasets for later use
        self.aligned_data = aligned_data
        self.deconv_fractions = deconv_fractions

        # Initialize the neural network module
        self.module = BaseDeconv(self.input_dim, self.output_dim)

        n_samples = len(self.aligned_data)
        n_train = int(n_samples * train_size)
        n_val = n_samples - n_train

        indices = np.arange(n_samples)
        if shuffle_set_split:
            random_state = np.random.RandomState()  # seed=settings.seed  # MUST FIX SEEDS
            indices = random_state.permutation(indices)
        val_idx = indices[:n_val]
        train_idx = indices[n_val : (n_val + n_train)]

        # Create simple data loaders
        def create_batch_loader(indices, batch_size, shuffle):
            """Create a simple batch loader that returns data in the correct format."""
            if shuffle:
                np.random.shuffle(indices)

            for i in range(0, len(indices), batch_size):
                batch_indices = indices[i:i + batch_size]
                X_batch = torch.tensor(self.aligned_data[batch_indices], dtype=torch.float32)
                y_batch = torch.tensor(self.deconv_fractions.iloc[batch_indices].values, dtype=torch.float32)
                yield {"X": X_batch, "y": y_batch}

        train_dataloader = create_batch_loader(train_idx, batch_size, shuffle_set_split)
        val_dataloader = create_batch_loader(val_idx, batch_size, False)

        best_val_loss = float("inf")
        no_improvement_count = 0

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
        )

        for epoch in range(1, max_epochs + 1):
            # Training phase
            self.module.train()
            train_loss = defaultdict(list)

            for batch in train_dataloader:
                optimizer.zero_grad()
                # Batch already contains X and y
                _, loss = self.module.forward(batch)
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
                for batch in val_dataloader:
                    # Batch already contains X and y
                    _, loss = self.module.forward(batch)
                    for key, value in loss.items():
                        if isinstance(value, torch.Tensor):
                            val_loss[key].append(torch.mean(value))

            self.update_losses_epochs(val_loss, "val")

            # Calculate average validation loss
            if val_loss["loss"]:
                val = sum(val_loss["loss"]) / len(val_loss["loss"])
            else:
                val = float("inf")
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

    def fit(self, train_dataset: MultiDatasetSplit, label_dataset: pd.DataFrame, **kwargs):
        """Fit method for compatibility with sklearn-style interface.
        
        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            Training data
        label_dataset : pd.DataFrame
            Target labels (deconvolution fractions)
        **kwargs
            Additional arguments passed to train method
        """
        return self.train(train_dataset, label_dataset, **kwargs)

    def predict(self, X):
        """Predict deconvolution fractions for input data.
        
        Parameters
        ----------
        X : np.ndarray or torch.Tensor
            Input data to predict on
            
        Returns
        -------
        np.ndarray
            Predicted deconvolution fractions
        """
        if not hasattr(self, 'is_trained') or not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        # Convert to tensor if needed
        if not isinstance(X, torch.Tensor):
            X = torch.tensor(X, dtype=torch.float32)

        self.module.eval()
        with torch.no_grad():
            # Pass input as a batch with no targets for prediction
            batch = {"X": X, "y": None}
            predictions, _ = self.module.forward(batch)
            # Convert back to numpy
            if isinstance(predictions, torch.Tensor):
                predictions = predictions.cpu().numpy()
        predictions = pd.DataFrame(predictions, columns=self.column_names)
        return predictions

    def update_losses_epochs(self, loss: dict, mode: str):
        """Update the losses dict with current epoch.
        
        Parameters
        ----------
        loss : dict
            Dictionary containing loss values for the current epoch
        mode : str
            Mode of training ('train' or 'val')
        """
        for key, values in loss.items():
            self.losses[mode + "_" + key].append(float(sum(values) / len(values)))
