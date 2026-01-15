from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F


class STAGATE:
    def __init__(self, input_dim, hidden_dims, device="cuda", random_seed=0):
        import STAGATE_pyG

        self.device = torch.device(device)
        self.model = STAGATE_pyG.STAGATE(hidden_dims=[input_dim] + hidden_dims).to(
            self.device
        )
        self.losses = defaultdict(list)
        self.random_seed = random_seed
        self._pyg = STAGATE_pyG

    @staticmethod
    def cal_spatial_net(adata, k_cutoff=10, model="KNN"):
        import STAGATE_pyG

        STAGATE_pyG.Cal_Spatial_Net(adata, k_cutoff=k_cutoff, model=model)

    @staticmethod
    def to_pyg_data(adata):
        import STAGATE_pyG

        return STAGATE_pyG.Transfer_pytorch_Data(adata)

    def train(
        self,
        data,
        edge_index,
        n_epochs=1000,
        lr=0.001,
        weight_decay=0.0001,
        gradient_clipping=5.0,
    ):
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        for epoch in range(1, n_epochs + 1):
            self.model.train()
            optimizer.zero_grad()
            z, out = self.model(data, edge_index)
            loss = F.mse_loss(data, out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clipping)
            optimizer.step()
            self.losses["train_loss"].append(float(loss.item()))
        return self

    def forward(self, data, edge_index):
        self.model.eval()
        with torch.no_grad():
            z, out = self.model(data, edge_index)
        return z
