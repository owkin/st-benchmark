"""Scib metrics."""

import gc
from functools import partial

import anndata as ad
import numpy as np
import pandas as pd
from pynndescent import NNDescent
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
from scib_metrics.nearest_neighbors import NeighborsResults  # Output

from st_benchmark.constants import DATA_BATCH_KEY, DATA_LABEL_KEY


METRICS_TYPE = {
    "NMI_cluster/label": "Biological conservation",
    "ARI_cluster/label": "Biological conservation",
    "ASW_label": "Biological conservation",
    "ASW_label/batch": "Mixing w/ labels",
    "PCR_batch": "Mixing w/o labels",
    "graph_conn": "Mixing w/ labels",
    "kBET": "Mixing w/ labels",
    "iLISI": "Mixing w/o labels",
    "cLISI": "Biological conservation",
}

EXCLUDED_LABELS = [
    "adrenal gland",
    "peripheral nervous system",
    "nan",
    "myeloid",
    "fibroblast",
    "lymph noides",
    "lymphoid",
]


def pynndescent(
    x: np.ndarray,
    n_neighbors: int,
    random_state: int = 0,
    metric: str = "euclidean",
    n_jobs: int = -1,
) -> NeighborsResults:
    """Run pynndescent approximate nearest neighbor search (from scib-metrics).

    Parameters
    ----------
    X: np.ndarray
        Data matrix.
    n_neighbors: int
        Number of neighbors to search for.
    random_state: int
        Random state.
    metric: str
        Metric to use for the distance computation.
    n_jobs: int
        Number of jobs to use.

    Returns
    -------
    NeighborsOutput
        NeighborsOutput object for scib benchmarker.
    """
    # Variables from umap (https://github.com/lmcinnes/umap/blob/3f19ce19584de4cf99e3d0ae779ba13a57472cd9/umap/umap_.py#LL326-L327) # noqa # pylint: disable=line-too-long
    # which is used by scanpy under the hood
    n_trees = min(64, 5 + int(round((x.shape[0]) ** 0.5 / 20.0)))
    n_iters = max(5, int(round(np.log2(x.shape[0]))))
    max_candidates = 60

    knn_search_index = NNDescent(
        x,
        metric=metric,
        n_neighbors=n_neighbors,
        random_state=random_state,
        low_memory=True,
        n_jobs=n_jobs,
        compressed=False,
        n_trees=n_trees,
        n_iters=n_iters,
        max_candidates=max_candidates,
    )
    indices, distances = knn_search_index.neighbor_graph

    return NeighborsResults(indices=indices, distances=distances)


def scib_metrics_func(
    x_unaligned: pd.DataFrame,
    x_aligned: pd.DataFrame,
    labels: pd.DataFrame,
    prefix: str,
    metric: str,
    batch_key: str = DATA_BATCH_KEY,
    label_key: str = DATA_LABEL_KEY,
) -> pd.DataFrame:
    """Compute scib metrics."""
    # Handle NaN values in labels - convert to string "nan" to avoid mixed type errors
    labels = labels.copy()
    labels[label_key] = labels[label_key].fillna("nan").astype(str)
    labels[batch_key] = labels[batch_key].fillna("nan").astype(str)
    obs = labels[[label_key, batch_key]].astype("category")
    n_batches = obs[batch_key].nunique()
    n_labels = obs[label_key].nunique()
    import warnings

    results = {}

    # Control which metrics to compute
    silhouette_label_flag = n_labels >= 2
    silhouette_batch_flag = n_batches >= 2

    # Check if there are cell types that appear in multiple batches (required for silhouette_batch)
    celltype_batch_counts = obs.groupby(label_key)[batch_key].nunique()
    valid_celltypes_for_silhouette = celltype_batch_counts[celltype_batch_counts > 1]
    silhouette_batch_safe = len(valid_celltypes_for_silhouette) >= 2

    if not silhouette_label_flag:
        warnings.warn(
            "Skipping label silhouette metrics: only one label present in this split."
        )
        results[prefix + "ASW_label"] = float("nan")
    if not silhouette_batch_flag:
        warnings.warn(
            "Skipping batch silhouette metrics: only one batch present in this split."
        )
        results[prefix + "ASW_label/batch"] = float("nan")
    elif not silhouette_batch_safe:
        warnings.warn(
            f"Skipping batch silhouette metrics: only {len(valid_celltypes_for_silhouette)} cell types "
            f"appear in multiple batches. Need at least 2 for reliable silhouette calculation. "
            f"Available cell types: {list(valid_celltypes_for_silhouette.index)}"
        )
        results[prefix + "ASW_label/batch"] = float("nan")
        silhouette_batch_flag = False

    if silhouette_label_flag or silhouette_batch_flag:
        x_aligned.index = pd.Index([str(ind) for ind in x_aligned.index])
        adata = ad.AnnData(X=x_unaligned, obs=obs)
        adata.obsm["Aligned"] = x_aligned
        bm = Benchmarker(
            adata,
            batch_key=batch_key,
            label_key=label_key,
            bio_conservation_metrics=BioConservation(
                silhouette_label=silhouette_label_flag
            ),
            batch_correction_metrics=BatchCorrection(
                # silhouette_batch=silhouette_batch_flag
            ),
            embedding_obsm_keys=["Aligned"],
            n_jobs=-1,
        )
        bm.prepare(neighbor_computer=partial(pynndescent, metric=metric))
        bm.benchmark()
        bench_results = bm.get_results(min_max_scale=False)
        bench_results.columns = bench_results.columns.to_series().map(
            lambda x: prefix + x
        )
        bench_results = bench_results.T[["Aligned"]]
        results.update(bench_results["Aligned"].to_dict())
        del adata
        del bm
        gc.collect()
    return pd.DataFrame.from_dict(results, orient="index", columns=["Aligned"])
