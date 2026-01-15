"""Base code to compute scGraph."""

# ruff: noqa: C401
# unnecessary generator for the set object. (line 100)

import itertools
from collections import defaultdict
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, trim_mean
from sklearn.decomposition import PCA

from st_benchmark.constants import DATA_BATCH_KEY, DATA_LABEL_KEY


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
    n_components: int = 20,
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

        # df_batch.iloc[:, :] = pca_data

        df_pca = pd.DataFrame(
            pca_data,
            columns=[f"PC{i}" for i in range(n_components)],
            index=df_batch.index,
        )

        for cell_type in cell_types:
            if cell_type in ignore_:
                continue
            # Filter the dataframe for the current batch and cell type
            subset_df = df_pca[labels_batch[DATA_LABEL_KEY] == cell_type]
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


def compute_averaged_proximity_graph(
    proximity_graphs: dict,
) -> PermutationInvariantDict:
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
    return avg_graph_mean


def compute_centroids(
    df: pd.DataFrame,
    labels: pd.DataFrame,
    trim_proporion: float = 0.2,
    ignore_: Sequence[str] = [],
) -> dict:
    """Compute centroids for embeddings.

    Parameters
    ----------
    df : pd.DataFrame
        aligned dataframe
    labels : pd.DataFrame
        dataframe with batch and celltype information

    Returns
    -------
    dict
        location of centroids for aligned dataframe
    """
    centroids = {}
    labels_unique = labels[DATA_LABEL_KEY].unique()
    for label in labels_unique:
        if label in ignore_:
            continue
        subset_df = df[labels[DATA_LABEL_KEY] == label]
        centroid = trim_mean(subset_df, proportiontocut=trim_proporion, axis=0)
        centroids[label] = centroid
    return centroids


def compute_proximity_graph(centroids: dict) -> PermutationInvariantDict:
    """Compute the embedding graph from the centroids.

    Parameters
    ----------
    centroids : dict
        celltype centroids location.

    Returns
    -------
    dict
        embedding graph
    """
    graph = PermutationInvariantDict()
    labels = list(centroids.keys())
    for i, j in itertools.combinations(labels, 2):
        distance = np.linalg.norm(centroids[i] - centroids[j])
        graph[(i, j)] = distance
    return graph


def compute_consensus_and_embedding(
    df_unaligned: pd.DataFrame,
    df_aligned: pd.DataFrame,
    labels: pd.DataFrame,
    ignore_: Sequence[str],
) -> tuple[PermutationInvariantDict, PermutationInvariantDict]:
    """Compute consensus & embeddings proximity graphs.

    Parameters
    ----------
    df_unaligned : pd.DataFrame
        raw data
    df_aligned : pd.DataFrame
        embedded data
    labels : pd.DataFrame
        batch and celltype information
    ignore_ : Sequence[str]
        list of labels to ignore

    Returns
    -------
    Tuple(dict, dict)
        consensus & embeddings graphs
    """
    # take number of components from the embedded data or if too large take 100
    n_components = min(len(df_aligned.iloc[0]), 30)

    # compute consensus graph
    centroids_consensus = perform_pca_and_compute_centroids(
        df_unaligned, labels, n_components=n_components, ignore_=ignore_
    )
    proximity_graphs = compute_proximity_graphs(centroids_consensus)
    consensus_graph = compute_averaged_proximity_graph(proximity_graphs)

    # compute graph of embeddings
    centroids_embeddings = compute_centroids(df_aligned, labels, ignore_=ignore_)
    embeddings_graph = compute_proximity_graph(centroids_embeddings)

    return consensus_graph, embeddings_graph


def scgraph_metric(
    x_train_unaligned: pd.DataFrame,
    x_train: pd.DataFrame,
    train_labels: pd.DataFrame,
    x_val_unaligned: pd.DataFrame = None,
    x_val: pd.DataFrame = None,
    val_labels: pd.DataFrame = None,
) -> dict:
    """Compute scgraph metric.

    Parameters
    ----------
    x_train_unaligned : pd.DataFrame
        Unaligned training data
    x_train : pd.DataFrame
        Aligned training data
    train_labels : pd.DataFrame
        Training labels containing batch and cell type information
    x_val_unaligned : pd.DataFrame, optional
        Unaligned validation data, by default None
    x_val : pd.DataFrame, optional
        Aligned validation data, by default None
    val_labels : pd.DataFrame, optional
        Validation labels containing batch and cell type information, by default None

    Returns
    -------
    dict
        compute scgraph by combining training and validation dataframes if provided
    """
    # Thresholds for batch and cell type sizes
    threshold_celltype = 10

    # Use training data only if no validation data is provided
    if x_val_unaligned is not None and x_val is not None and val_labels is not None:
        df_unaligned = pd.concat((x_train_unaligned, x_val_unaligned))
        df_aligned = pd.concat((x_train, x_val))
        labels = pd.concat((train_labels, val_labels))
    else:
        df_unaligned = x_train_unaligned
        df_aligned = x_train
        labels = train_labels

    # List to keep track of cell types to ignore
    ignore_ = []
    for celltype in labels[DATA_LABEL_KEY].unique():
        if (
            labels[labels[DATA_LABEL_KEY] == celltype].count() < threshold_celltype
        ).any():
            print(f"Ignored {celltype}")
            ignore_.append(celltype)

    consensus_graph, embeddings_graph = compute_consensus_and_embedding(
        df_unaligned, df_aligned, labels, ignore_
    )

    # Extracting keys (cell types) from the embedding and reference graphs
    embedding_keys = list(set(sum(embeddings_graph.keys(), ())))
    reference_keys = list(set(sum(consensus_graph.keys(), ())))

    # Compute Pearson's rank correlation coefficient for each cell type
    correlation_coefficients = {}
    for key in embedding_keys:
        if key in reference_keys:
            embedding_values = []
            reference_values = []

            for (
                k1,
                k2,
            ) in consensus_graph.keys():  # careful consensus_graph is in embeddings_graph but not the inverse (due to rare celltypes...)
                if k1 == key:
                    embedding_values.append(embeddings_graph[(k1, k2)])
                    reference_values.append(consensus_graph[(k1, k2)])
                elif k2 == key:
                    embedding_values.append(embeddings_graph[(k1, k2)])
                    reference_values.append(consensus_graph[(k1, k2)])
            if len(embedding_values) > 1:
                correlation_coefficient, _ = pearsonr(embedding_values, reference_values)
                correlation_coefficients[key] = correlation_coefficient

    # print("Pearson's Rank Correlation Coefficients for Each Cell Type:")
    # for key, value in correlation_coefficients.items():
    #    print(f"{key}: {value}")

    # Final score is simply the average of the Pearson correlation coefficients
    final_score = sum(correlation_coefficients.values()) / len(
        correlation_coefficients.values()
    )
    return {"scGraph": (final_score + 1) / 2}
