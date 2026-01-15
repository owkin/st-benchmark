"""SPIRAL alignment transform with automatic preprocessing.

This transform wraps the SPIRAL integration pipeline and adds preprocessing to
generate the required input files directly from a `MultiDatasetSplit`.

Preprocessing performed when file lists are not supplied:
- Features (feat_file): writes the visium modality as a tab-delimited .txt with
  shape n_spot x n_gene (index = spot ids, columns = genes), one file per batch/sample.
- Edges (edge_file): builds a within-batch kNN graph from the spatial modality
  (default k=6) and writes a CSV with shape n_edges x 2 (0-based integer indices),
  one file per batch/sample.
- Metadata (meta_file): writes a .txt per batch containing at least a 'batch'
  column (sample id) and a 'celltype' column if available (from labels),
  with index = spot ids.

Key SPIRAL params (see demo notebook):
- AEdims, AEdimsR: encoder/decoder dims; 
- GSdims: GraphSAGE dims; 
- zdim: embedding dim;
- znoise_dim: noise dim; 
- CLdims: classifier dims; 
- DIdims: discriminator dims;
- beta: weight for GraphSAGE; 
- agg_class: aggregator function; 
- num_samples: k for SAGE;
- N_WALKS/WALK_LEN/N_WALK_LEN/NUM_NEG: random-walk positive/negative sampling;
- epochs, batch_size, lr, weight_decay; 
- alpha1..alpha4: loss weights; 
- lamda: GRL weight;
- Q: negative loss weight.
"""

import gc
from argparse import Namespace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import sklearn.neighbors
import torch
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from sklearn.neighbors import NearestNeighbors
from spiral.layers import MeanAggregator
from spiral.main import SPIRAL_integration
from spiral.utils import layer_map

from st_benchmark.transforms.adata_transform import AdataTransform


class SPIRALAlignmentTransform(AdataTransform):
    """SPIRAL alignment transform.

    Arguments
    - batch_key: column in obs/labels used to identify batches for adversarial training (required)
    - label_key: column in obs/labels used for cell type labels (required)
    - device: device string (kept for parity)
    - epochs, batch_size, random_seed: training hyperparameters (fallbacks if not
      specified in `params`)
    - modality: input modality name (e.g., 'visium')
    - feat_file/edge_file/meta_file: optional explicit lists of per-sample files
      for SPIRAL. If None, they will be generated from the dataset.
    - params: dict or argparse.Namespace with SPIRAL params (as in the demo).
    - work_dir: directory to write generated files.
    - knn: neighbors for kNN graph on spatial coordinates (default 6).
    """

    def __init__(
        self,
        batch_key: str,
        label_key: str,
        device: str = "cuda",
        epochs: int = 200,
        batch_size: int = 128,
        random_seed: int = 2023,
        modality: str = "visium",
        feat_file: Optional[List[str]] = None,
        edge_file: Optional[List[str]] = None,
        meta_file: Optional[List[str]] = None,
        params: Optional[Dict] = None,
        work_dir: Optional[str] = None,
        knn: int = 6,
    ):
        super().__init__(modality=modality)
        self.device = device
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_seed = random_seed
        self.feat_file = feat_file
        self.edge_file = edge_file
        self.meta_file = meta_file
        self.params = params
        self.work_dir = (
            Path(work_dir) if work_dir is not None else Path.cwd() / "tmp/spiral_work"
        )
        self.knn = knn
        self.spiral_model = None
        self._params_ns: Optional[Namespace] = None
        # Store batch and label keys with consistent naming
        self.DATA_BATCH_KEY = batch_key
        self.DATA_LABEL_KEY = label_key
        # Data dimensions (will be set during fit)
        self.N = None  # number of genes
        self.M = None  # number of samples

        self.do_plot_losses = False

    def Cal_Spatial_Net(self, adata, rad_cutoff=None, k_cutoff=None, model='KNN', verbose=True):
        """\
        Construct the spatial neighbor networks.

        Parameters
        ----------
        adata
            AnnData object of scanpy package.
        rad_cutoff
            radius cutoff when model='Radius'
        k_cutoff
            The number of nearest neighbors when model='KNN'
        model
            The network construction model. When model=='Radius', the spot is connected to spots whose distance is less than rad_cutoff. When model=='KNN', the spot is connected to its first k_cutoff nearest neighbors.
        
        Returns
        -------
        The spatial networks are saved in adata.uns['Spatial_Net']
        """
        assert(model in ['Radius', 'KNN'])
        if verbose:
            logger.info('------Calculating spatial graph...')
        coor = pd.DataFrame(adata.obsm['spatial'])
        coor.index = adata.obs.index
    #     coor.columns = ['imagerow', 'imagecol']

        if model == 'Radius':
            nbrs = sklearn.neighbors.NearestNeighbors(radius=rad_cutoff).fit(coor)
            distances, indices = nbrs.radius_neighbors(coor, return_distance=True)
            KNN_list = []
            for it in range(indices.shape[0]):
                KNN_list.append(pd.DataFrame(zip([it]*indices[it].shape[0], indices[it], distances[it])))

        if model == 'KNN':
            nbrs = sklearn.neighbors.NearestNeighbors(n_neighbors=k_cutoff+1).fit(coor)
            distances, indices = nbrs.kneighbors(coor)
            KNN_list = []
            for it in range(indices.shape[0]):
                KNN_list.append(pd.DataFrame(zip([it]*indices.shape[1],indices[it,:], distances[it,:])))

        KNN_df = pd.concat(KNN_list)
        KNN_df.columns = ['Cell1', 'Cell2', 'Distance']

        Spatial_Net = KNN_df.copy()
        Spatial_Net = Spatial_Net.loc[Spatial_Net['Distance']>0,]
        id_cell_trans = dict(zip(range(coor.shape[0]), np.array(coor.index), ))
        Spatial_Net['Cell1'] = Spatial_Net['Cell1'].map(id_cell_trans)
        Spatial_Net['Cell2'] = Spatial_Net['Cell2'].map(id_cell_trans)
        if verbose:
            logger.info('The graph contains %d edges, %d cells.' %(Spatial_Net.shape[0], adata.n_obs))
            logger.info('%.4f neighbors per cell on average.' %(Spatial_Net.shape[0]/adata.n_obs))

        adata.uns['Spatial_Net'] = Spatial_Net
        return Spatial_Net

    def _ensure_namespace(self, params: Optional[Dict | Namespace]) -> Namespace:
        """Return an argparse-like Namespace with defaults filled."""
        if isinstance(params, Namespace):
            ns = params
        else:
            ns = Namespace(**(params or {}))

        # Use class attributes for data dimensions
        N = self.N  # number of genes
        M = self.M  # number of samples

        # Fallbacks mirroring the demo when not provided
        defaults = dict(
            seed=self.random_seed,
            epochs=self.epochs,
            batch_size=self.batch_size,
            # SPIRAL model architecture parameters
            AEdims=[N, [512], 32] if N is not None else [512, [512], 32],
            AEdimsR=[32, [512], N] if N is not None else [32, [512], 512],
            GSdims=[512, 32],
            zdim=32,
            znoise_dim=4,
            CLdims=[4, [], M] if M is not None else [4, [], 512],
            DIdims=[28, [32, 16], M] if M is not None else [28, [32, 16], 512],
            beta=1.0,
            agg_class=MeanAggregator,
            num_samples=self.knn,
            # Random walk parameters
            N_WALKS=10,
            WALK_LEN=5,
            N_WALK_LEN=5,
            NUM_NEG=5,
            # Training parameters
            lr=1e-3,
            weight_decay=5e-4,
            alpha1=N if N is not None else 512,
            alpha2=1,
            alpha3=1,
            alpha4=1,
            lamda=1,
            Q=10,
        )
        for k, v in defaults.items():
            if not hasattr(ns, k):
                setattr(ns, k, v)
        return ns

    def _obs_with_required_columns(self, obs: pd.DataFrame) -> pd.DataFrame:
        """Ensure obs has at least batch and label columns."""
        obs = obs.copy()
        if self.DATA_BATCH_KEY not in obs.columns:
            if "batch" in obs.columns:
                self.DATA_BATCH_KEY = "batch"
            else:
                obs[self.DATA_BATCH_KEY] = "batch0"
        if self.DATA_LABEL_KEY not in obs.columns:
            obs[self.DATA_LABEL_KEY] = ""
        return obs

    def _write_inputs(self, X: pd.DataFrame, coords: np.ndarray, obs: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
        """Create per-batch feature, edge, and meta files under work_dir.

        - X: DataFrame (spots x genes) with index matching obs_names
        - coords: numpy array of shape (n_spot, 2) from spatial modality (y, x)
        - obs: DataFrame with at least batch_key and label_key
        """
        self.work_dir.mkdir(parents=True, exist_ok=True)
        feat_files: list[str] = []
        edge_files: list[str] = []
        meta_files: list[str] = []

        batches = obs[self.DATA_BATCH_KEY].astype(str).values
        unique_batches = sorted(pd.unique(batches))
        logger.info(f"Preparing SPIRAL inputs for {len(unique_batches)} batches in {self.work_dir}")

        # Get variable features (genes) from the full dataset
        vf = np.array(X.columns)

        for b in unique_batches:
            mask = batches == b
            X_b = X.loc[mask]
            coords_b = coords[mask]
            obs_b = obs.loc[mask, [self.DATA_BATCH_KEY, self.DATA_LABEL_KEY]]

            # Prepare files in SPIRAL format
            feat_path = self.work_dir / f"{b}_mat.csv"
            edge_path = self.work_dir / f"{b}_edge_KNN_{self.knn}.csv"
            meta_path = self.work_dir / f"{b}_meta.csv"
            coord_path = self.work_dir / f"{b}_coord.csv"

            # Feature file (mat.csv) - cells x genes matrix
            cells = X_b.index
            mat = pd.DataFrame(X_b.values, index=cells, columns=vf)
            mat.to_csv(feat_path)

            # Coordinate file (coord.csv) - cells x coordinates
            coord = pd.DataFrame(coords_b, index=cells, columns=['x', 'y'])
            coord.to_csv(coord_path)

            # Meta file (meta.csv) - cells x metadata
            meta = pd.DataFrame(index=cells)
            meta['batch'] = obs_b[self.DATA_BATCH_KEY].values
            if self.DATA_LABEL_KEY in obs_b.columns:
                meta['celltype'] = obs_b[self.DATA_LABEL_KEY].values
            else:
                meta['celltype'] = ''  # Empty celltype if not available
            meta.to_csv(meta_path)

            # Edge file using Cal_Spatial_Net
            if len(X_b) == 0:
                # Create empty edge file
                with open(edge_path, 'w') as f:
                    pass
            else:
                # Create temporary AnnData for spatial network calculation
                import scanpy as sc
                temp_adata = sc.AnnData(X=X_b.values, obs=obs_b)
                temp_adata.obsm['spatial'] = coords_b

                # Generate spatial network using Cal_Spatial_Net
                Spatial_Net = self.Cal_Spatial_Net(temp_adata, k_cutoff=self.knn, model='KNN', verbose=False)

                # Save edges in the format expected by SPIRAL (actual cell names)
                if Spatial_Net is not None and len(Spatial_Net) > 0:
                    # Use actual cell names from Spatial_Net
                    edges = []
                    for _, row in Spatial_Net.iterrows():
                        edges.append(f"{row['Cell1']}:{row['Cell2']}")
                    # Save as text file with one edge per line
                    with open(edge_path, 'w') as f:
                        for edge in edges:
                            f.write(f"{edge}\n")
                else:
                    # Fallback to original kNN if spatial network is empty
                    n_neighbors = min(self.knn + 1, len(X_b))
                    nn = NearestNeighbors(n_neighbors=n_neighbors)
                    nn.fit(coords_b)
                    _, indices = nn.kneighbors(coords_b)
                    edges = []
                    for i in range(indices.shape[0]):
                        for j in indices[i, 1:]:  # skip self
                            # Use actual cell names instead of indices
                            cell1_name = X_b.index[i]
                            cell2_name = X_b.index[int(j)]
                            edges.append(f"{cell1_name}:{cell2_name}")
                    # Save as text file with one edge per line
                    with open(edge_path, 'w') as f:
                        for edge in edges:
                            f.write(f"{edge}\n")

            feat_files.append(str(feat_path))
            edge_files.append(str(edge_path))
            meta_files.append(str(meta_path))

        del X, coords, obs
        gc.collect()

        return feat_files, edge_files, meta_files

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the SPIRAL model according to the given training data X."""
        super().fit(train_dataset)
        logger.info("Fitting SPIRAL model...")
        # Build matrices
        X = self.adata.to_df()
        if 'spatial' not in train_dataset.modalities:
            raise ValueError("Spatial coordinates not found in adata.obsm['spatial']")
        coords = np.asarray(train_dataset.get_x("spatial"))
        obs = self._obs_with_required_columns(train_dataset.labels_dataframes["celltype"])

        # Set data dimensions from training data
        self.N = X.shape[1]  # number of genes
        self.M = len(obs[self.DATA_BATCH_KEY].unique())  # number of samples/batches
        logger.info(f"Data dimensions: N={self.N} (genes), M={self.M} (samples)")

        # Generate files if not provided
        if not (self.feat_file and self.edge_file and self.meta_file):
            self.feat_file, self.edge_file, self.meta_file = self._write_inputs(X, coords, obs)
        else:
            logger.info("Using user-provided SPIRAL input file lists.")

        params_ns = self._ensure_namespace(self.params)
        self._params_ns = params_ns

        self.spiral_model = SPIRAL_integration(
            params_ns,
            self.feat_file,
            self.edge_file,
            self.meta_file,
        )
        self.spiral_model.train()
        # Extract the learned embedding
        if hasattr(self.spiral_model, 'feat1'):
            emb = self.spiral_model.feat1.detach().cpu().numpy()
        else:
            raise ValueError("SPIRAL model does not expose 'feat1' for embedding extraction.")
        self.adata.obsm["SPIRAL"] = emb
        return self

    def transform(self, batch: types.Batch):
        """Attach SPIRAL embedding as aligned representation for the given batch.

        If the model has been fit, we run the trained `self.spiral_model.model` in eval
        on the batch data by constructing SPIRAL inputs for this batch and computing
        the embedding via a forward pass, mirroring the demo procedure.
        """
        adata = super().transform(batch)

        # Prepare batch inputs
        X_b = adata.to_df()
        X_b.index = batch["features"]["visium"].index
        if 'spatial' not in batch["features"]:
            raise ValueError("Spatial coordinates not found in adata.obsm['spatial'] for batch")
        coords_b = np.asarray(batch["features"]['spatial'])
        obs_b = pd.DataFrame(batch["features"]["metadata"],
                            index=batch["features"]["visium"].index,
                            columns=[self.DATA_BATCH_KEY, self.DATA_LABEL_KEY])

        # Generate temp files for this batch under work_dir/infer
        infer_dir = self.work_dir / "infer"
        orig_work_dir = self.work_dir
        try:
            self.work_dir = infer_dir
            feat_files_b, edge_files_b, meta_files_b = self._write_inputs(X_b, coords_b, obs_b)
        finally:
            self.work_dir = orig_work_dir

        # Build a temporary integration object for adjacency/feature graph
        if self._params_ns is None:
            self._params_ns = self._ensure_namespace(self.params)
        infer_integ = SPIRAL_integration(self._params_ns, feat_files_b, edge_files_b, meta_files_b)

        # Reuse trained weights if available
        if self.spiral_model is not None and hasattr(self.spiral_model, 'model'):
            infer_integ.model.load_state_dict(self.spiral_model.model.state_dict())
        infer_integ.model.eval()

        # Compute embedding like in the demo
        all_idx = np.arange(infer_integ.feat.shape[0])
        all_layer, all_mapping = layer_map(all_idx.tolist(), infer_integ.adj, len(infer_integ.params.GSdims))
        all_rows = infer_integ.adj.tolil().rows[all_layer[0]]
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        infer_integ.model.to(device)
        all_feature = torch.tensor(infer_integ.feat.iloc[all_layer[0], :].values, dtype=torch.float32, device=device)
        with torch.no_grad():
            all_embed, _, _, _ = infer_integ.model(
                all_feature, all_layer, all_mapping, all_rows, infer_integ.params.lamda, infer_integ.de_act, infer_integ.cl_act
            )
        embed_tensor = all_embed[-1] if isinstance(all_embed, (list, tuple)) else all_embed
        emb = embed_tensor.detach().cpu().numpy()

        # Attach
        adata.obsm["SPIRAL"] = emb
        batch["features"][f"{self.modality}_aligned"] = emb
        return batch
