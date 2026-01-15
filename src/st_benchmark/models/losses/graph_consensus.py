"""Base code to compute scGraph."""

# ruff: noqa: C401
# unnecessary generator for the set object. (line 100)

import itertools
from collections import defaultdict
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import trim_mean
from sklearn.decomposition import PCA

from st_benchmark.configs.constants import DATA_BATCH_KEY, DATA_LABEL_KEY


class PermutationInvariantDict(dict):
    """Permutation invariant dict for tuple indexed dict.

    Parameters
    ----------
    dict : dict
        _description_
    """

    def __setitem__(self, key, value):
        # Ensure the key is a sorted tuple
        if isinstance(key, tuple):
            key = tuple(sorted(key))
        super().__setitem__(key, value)

    def __getitem__(self, key):
        # Ensure the key is a sorted tuple
        if isinstance(key, tuple):
            key = tuple(sorted(key))
        return super().__getitem__(key)

    def __contains__(self, key):
        # Ensure the key is a sorted tuple
        if isinstance(key, tuple):
            key = tuple(sorted(key))
        return super().__contains__(key)


def perform_pca_and_compute_centroids(
    df_unaligned: pd.DataFrame,
    labels: pd.DataFrame,
    n_components: int = 2,
    trim_proportion: float = 0.2,
    ignore_: Sequence[str] = [],
) -> dict:
    """Compute the PCA and celltypes centroids.

    Parameters
    ----------
    df_unaligned : pd.Dataframe
        df containing the unaligned data
    labels : pd.Dataframe
        df containing batch and cell type information
    n_components : int, optional
        dimension of the latent space of the PCA, by default 2
    trim_proportion : float, optional
        proportion of outliers to remove when computing cetroids, by default 0.2
    ignore_ : list, optional
        list of labels to ignore, by default []

    Returns
    -------
    dict
        dict {(batch, celltype): centroid_coordinates}
    """
    # Dictionary to hold centroids for each batch and cell type
    centroids = {}

    # Get unique batches and cell types
    batches = labels[DATA_BATCH_KEY].unique()
    cell_types = labels[DATA_LABEL_KEY].unique()

    for batch in batches:
        df_batch = df_unaligned[labels[DATA_BATCH_KEY] == batch]
        labels_batch = labels[labels[DATA_BATCH_KEY] == batch]

        # Perform PCA
        pca = PCA(n_components=n_components)
        pca_data = pca.fit_transform(df_batch)

        df_batch.data = pca_data

        for cell_type in cell_types:
            if cell_type in ignore_:
                continue
            # Filter the dataframe for the current batch and cell type
            subset_df = df_batch[labels_batch[DATA_LABEL_KEY] == cell_type]
            subset_labels = labels_batch[labels_batch[DATA_LABEL_KEY] == cell_type]
            if subset_df.empty:
                continue

            # Compute centroid
            centroid = trim_mean(
                subset_df[subset_labels[DATA_LABEL_KEY] == cell_type],
                proportiontocut=trim_proportion,
                axis=0,
            )
            centroids[(batch, cell_type)] = centroid

    return centroids


def compute_proximity_graphs(centroids: dict) -> dict:
    """Compute the proximity graphs from the centroids locations.

    Parameters
    ----------
    centroids : dict
        location of centroids for reference graph

    Returns
    -------
    dict
        proximity graphs (one for each batch)
    """
    # Dictionary to hold proximity graphs for each batch
    proximity_graphs = {}

    # Extract unique batches from centroids keys
    batches = set(batch for batch, _ in centroids.keys())

    for batch in batches:
        # Get centroids for the current batch
        batch_centroids = {
            cell_type: centroid
            for (b, cell_type), centroid in centroids.items()
            if b == batch
        }

        # Compute Euclidean distances between centroids
        graph = {}
        cell_types = list(batch_centroids.keys())
        for i, j in itertools.combinations(cell_types, 2):
            distance = np.linalg.norm(batch_centroids[i] - batch_centroids[j])
            graph[(i, j)] = distance

        proximity_graphs[batch] = graph

    return proximity_graphs


def compute_averaged_proximity_graph(proximity_graphs: dict) -> dict:
    """Compute the consensus graph from batches proximity graphs.

    Parameters
    ----------
    proximity_graphs : dict
        proximity graphs

    Returns
    -------
    dict
        consensus graph
    """
    avg_graph = defaultdict(list)
    for graph in proximity_graphs.values():
        for edge, distance in graph.items():
            avg_graph[edge].append(distance)
    avg_graph_mean = PermutationInvariantDict()
    for edge, distances in avg_graph.items():
        avg_graph_mean[edge] = np.mean(distances)
    # avg_graph_mean = {edge: np.mean(distances) for edge, distances in avg_graph.items()}
    return avg_graph_mean


def compute_consensus_graph(
    df_unaligned: pd.DataFrame,
    labels: pd.DataFrame,
    n_components: int = 2,
    trim_proportion: float = 0.2,
    ignore_: Sequence[str] = [],
) -> dict:
    """Compute consensus graph.

    Parameters
    ----------
    df_unaligned : pd.DataFrame
        _description_
    labels : pd.DataFrame
        _description_
    n_components : int, optional
        _description_, by default 2
    trim_proportion : float, optional
        _description_, by default 0.2
    ignore_ : Sequence[str], optional
        _description_, by default []

    Returns
    -------
    dict
        _description_
    """
    centroids = perform_pca_and_compute_centroids(
        df_unaligned, labels, n_components, trim_proportion, ignore_
    )
    prox_graphs = compute_proximity_graphs(centroids)
    consensus_graph = compute_averaged_proximity_graph(prox_graphs)

    return consensus_graph
