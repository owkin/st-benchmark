"""Module implementing different ways to measure distances between two gene
distributions."""

import concurrent.futures
import functools
from typing import Optional

import numpy as np
from scipy.stats import wasserstein_distance


def ratio_variance(x: np.ndarray, y: np.ndarray, threshold=0.05):
    """Returns the ratio of the variances of two gene distributions, x over y, only if
    the variance of y is above a threshold, else returns 0.

    Parameters
    ----------
    x : array_like, shape (n_obs_x, n_genes)
        Values observed in the empirical distribution of the first gene.
    y : array_like, shape (n_obs_y, n_genes)
        Values observed in the empirical distribution of a second gene.
    threshold : float
        Minimum variance

    Returns
    -------
    array_like, shape (n_genes,)
        The computed ratio between the distributions per gene.
    """
    assert x.shape[1] == y.shape[1]
    var_x = np.var(x, axis=0)
    var_y = np.var(y, axis=0)
    ratios = var_x / var_y
    mask = var_y <= threshold
    ratios[mask] = 0.0
    return ratios
    # return np.var(x) / np.var(y) if np.var(y) > threshold else 0


def difference_variance(x: np.ndarray, y: np.ndarray):
    """Returns the difference of the variances of two gene distributions, x and y.

    Parameters
    ----------
    x : array_like, shape (n_obs_x, n_genes)
        Values observed in the empirical distribution of the first gene.
    y : array_like, shape (n_obs_y, n_genes)
        Values observed in the empirical distribution of a second gene.

    Returns
    -------
    array_like, shape (n_genes,)
        The computed difference between the distributions, per gene.
    """
    assert x.shape[1] == y.shape[1]
    return np.var(x, axis=0) - np.var(y, axis=0)


def wasserstein_distance_vectorized(x: np.ndarray, y: np.ndarray, n_jobs: Optional[int] = None):
    """Returns the difference of the variances of two gene distributions, x and y.

    Parameters
    ----------
    x : array_like, shape (n_obs_x, n_genes)
        Values observed in the empirical distribution of the first gene.
    y : array_like, shape (n_obs_y, n_genes)
        Values observed in the empirical distribution of a second gene.
    n_jobs: int, default=None
        Number of threads to use. If None, use maximum value.

    Returns
    -------
    array_like, shape (n_genes,)
        The computed distance between the gene distributions, per gene.
    """
    assert x.shape[1] == y.shape[1]
    n_genes = x.shape[1]
    executor_class = functools.partial(concurrent.futures.ThreadPoolExecutor)
    distances = np.zeros(n_genes)

    def _compute_wassertein_for_one_gene(gene_idx):
        distances[gene_idx] = wasserstein_distance(x[:, gene_idx], y[:, gene_idx])
        return gene_idx

    with executor_class(max_workers=n_jobs) as executor:
        futures = []
        for ii in range(n_genes):
            futures.append(executor.submit(_compute_wassertein_for_one_gene, gene_idx=ii))
        results = []
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    return distances


DISTANCE_FUNCTIONS = {
    "wasserstein": wasserstein_distance_vectorized,
    "ratio_variance": ratio_variance,
    "difference_variance": difference_variance,
}


if __name__ == "__main__":
    import time

    def time_it(func):
        def wrapper(*args, **kwargs):
            start_time = time.time()
            result = func(*args, **kwargs)
            end_time = time.time()
            print(f"Function {func.__name__} took {end_time - start_time} seconds to execute")
            return result

        return wrapper

    timed_fn = time_it(wasserstein_distance_vectorized)

    rng = np.random.default_rng(123)

    shape = (500, 20_000)
    X = rng.normal(size=shape)
    Y = rng.normal(size=shape)
    out1 = timed_fn(X, Y, n_jobs=1)
    out2 = timed_fn(X, Y, n_jobs=2)
    out3 = timed_fn(X, Y, n_jobs=4)
    out4 = timed_fn(X, Y, n_jobs=None)

    assert np.all(out1 == out2)
    assert np.all(out2 == out3)
    assert np.all(out3 == out4)

    # Example of output:

    # Function wasserstein_distance_vectorized took 4.804728269577026 seconds to execute
    # Function wasserstein_distance_vectorized took 3.4105820655822754 seconds to execute
    # Function wasserstein_distance_vectorized took 3.4309701919555664 seconds to execute
    # Function wasserstein_distance_vectorized took 3.450368881225586 seconds to execute
