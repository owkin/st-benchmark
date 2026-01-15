import torch.nn.functional as F
from torch import nn


class BaseDeconv(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.fc1 = nn.Linear(input_dim, output_dim)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, batch):
        """Forward pass for deconvolution regression.
        
        Parameters
        ----------
        batch : dict
            Batch containing 'X' (input features) and 'y' (target deconvolution fractions)
            
        Returns
        -------
        tuple
            (predictions, loss_dict) where loss_dict contains the computed losses
        """
        if isinstance(batch, dict):
            X = batch['X']
            y = batch.get('y', None)  # Use get() to handle None case
        else:
            # Handle case where batch is just the input tensor
            X = batch
            y = None

        # Forward pass
        logits = self.fc1(X)
        predictions = self.softmax(logits)

        # Calculate loss if targets are provided
        loss_dict = {}
        if y is not None:
            # Use MSE loss for regression
            mse_loss = F.mse_loss(predictions, y)
            loss_dict['mse_loss'] = mse_loss
            loss_dict['loss'] = mse_loss  # Main loss for optimization

        return predictions, loss_dict
