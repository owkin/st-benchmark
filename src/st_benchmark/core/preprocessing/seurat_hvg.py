"""Seuratv3 gene filtering, used for raw counts normalization.

Scanpy code used under BSD 3-Clause License :

Copyright (c) 2017 F. Alexander Wolf, P. Angerer, Theis Lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from numbers import Integral

import numpy as np
import pandas as pd
from loguru import logger
from skmisc.loess import loess


def highly_variable_genes_seurat_v3(
    X: pd.DataFrame,
    span: float = 0.3,
) -> np.ndarray:
    """\
    See `highly_variable_genes`.

    For further implementation details see https://www.overleaf.com/read/ckptrbgzzzpg
    From scanpy https://github.com/scverse/scanpy/blob/master/scanpy/preprocessing/_highly_variable_genes.py

    Returns
    -------
    highly_variable_rank : float
        Rank of the gene according to normalized variance, median rank in the case of multiple batches.
    """
    df = pd.DataFrame(index=X.columns)

    X = X.values
    if not check_nonnegative_integers(X):
        logger.warning(
            "Gene filtering 'seuratv3' expects raw count data, but non-integers were found.",
            UserWarning,
        )

    df["means"], df["variances"] = _get_mean_var(X)

    norm_gene_vars = []

    mean, var = _get_mean_var(X)
    not_const = var > 0
    estimat_var = np.zeros(X.shape[1], dtype=np.float64)

    y = np.log10(var[not_const])
    x = np.log10(mean[not_const])
    model = loess(x, y, span=span, degree=2)
    model.fit()
    estimat_var[not_const] = model.outputs.fitted_values
    reg_std = np.sqrt(10**estimat_var)

    counts = X.astype(np.float64).copy()
    # clip large values as in Seurat
    n_samples = X.shape[0]
    vmax = np.sqrt(n_samples)
    clip_val = reg_std * vmax + mean
    clip_val_broad = np.broadcast_to(clip_val, counts.shape)
    np.putmask(
        counts,
        counts > clip_val_broad,
        clip_val_broad,
    )

    squared_batch_counts_sum = np.square(counts).sum(axis=0)
    batch_counts_sum = counts.sum(axis=0)

    norm_gene_var = (1 / ((n_samples - 1) * np.square(reg_std))) * (
        (n_samples * np.square(mean)) + squared_batch_counts_sum - 2 * batch_counts_sum * mean
    )
    norm_gene_vars.append(norm_gene_var.reshape(1, -1))

    # argsort twice gives ranks, small rank means most variable
    ranked_norm_gene_vars = pd.Series(-norm_gene_var, index=df.index).argsort().argsort()

    return ranked_norm_gene_vars


def check_nonnegative_integers(X: np.ndarray):
    """Checks values of X to ensure it is count data

    From scanpy https://github.com/scverse/scanpy.
    """
    data = X
    # Check no negatives
    if np.signbit(data).any():
        return False
    # Check all are integers
    if issubclass(data.dtype.type, Integral):
        return True
    if np.any(~np.equal(np.mod(data, 1), 0)):
        return False
    return True


def _get_mean_var(X, *, axis=0):
    """Returns mean anv variance of dataframe.

    From scanpy https://github.com/scverse/scanpy.
    """
    mean = np.mean(X, axis=axis, dtype=np.float64)
    mean_sq = np.multiply(X, X).mean(axis=axis, dtype=np.float64)
    var = mean_sq - mean**2
    # enforce R convention (unbiased estimator) for variance
    var *= X.shape[axis] / (X.shape[axis] - 1)
    return mean, var
