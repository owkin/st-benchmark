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

from __future__ import annotations

import numba
import numpy as np
import pandas as pd
import scipy.sparse as sp_sparse
from numpy.typing import NDArray
from scanpy.preprocessing._utils import _get_mean_var
from skmisc.loess import loess


def _highly_variable_genes_seurat_v3(
    X: sp_sparse.spmatrix,
    columns=list[str],
    *,
    flavor: str = "seurat_v3",
    n_top_genes: int = 100000,
    span: float = 0.5,
) -> pd.Series:
    r"""\ From scanpy, see `highly_variable_genes`.

    For further implementation details see https://www.overleaf.com/read/ckptrbgzzzpg

    Returns
    -------
    pd.Series
        Rank of genes' variances.
    """
    df = pd.DataFrame(index=columns)
    data = X

    # df["means"], df["variances"] = _get_mean_var(data)

    norm_gene_vars = []

    mean, var = _get_mean_var(data)
    not_const = var > 0
    estimat_var = np.zeros(data.shape[1], dtype=np.float64)

    y = np.log10(var[not_const])
    x = np.log10(mean[not_const])
    model = loess(x, y, span=span, degree=2)
    model.fit()
    estimat_var[not_const] = model.outputs.fitted_values
    reg_std = np.sqrt(10**estimat_var)

    # clip large values as in Seurat
    n = data.shape[0]
    vmax = np.sqrt(n)
    clip_val = reg_std * vmax + mean
    if sp_sparse.issparse(data):
        if sp_sparse.isspmatrix_csr(data):
            batch_counts = data
        else:
            batch_counts = sp_sparse.csr_matrix(data)

        squared_batch_counts_sum, batch_counts_sum = _sum_and_sum_squares_clipped(
            batch_counts.indices,
            batch_counts.data,
            n_cols=batch_counts.shape[1],
            clip_val=clip_val,
            nnz=batch_counts.nnz,
        )
    else:
        batch_counts = data.astype(np.float64).copy()
        clip_val_broad = np.broadcast_to(clip_val, batch_counts.shape)
        np.putmask(
            batch_counts,
            batch_counts > clip_val_broad,
            clip_val_broad,
        )

        squared_batch_counts_sum = np.square(batch_counts).sum(axis=0)
        batch_counts_sum = batch_counts.sum(axis=0)

    norm_gene_var = (1 / ((n - 1) * np.square(reg_std))) * (
        (n * np.square(mean)) + squared_batch_counts_sum - 2 * batch_counts_sum * mean
    )
    norm_gene_vars.append(norm_gene_var.reshape(1, -1))

    norm_gene_vars = np.concatenate(norm_gene_vars, axis=0)
    # argsort twice gives ranks, small rank means most variable
    ranked_norm_gene_vars = np.argsort(np.argsort(-norm_gene_vars, axis=1), axis=1)  # type: ignore

    # this is done in SelectIntegrationFeatures() in Seurat v3
    ranked_norm_gene_vars = ranked_norm_gene_vars.astype(np.float32)
    num_batches_high_var = np.sum(
        (ranked_norm_gene_vars < n_top_genes).astype(int), axis=0
    )
    ranked_norm_gene_vars[ranked_norm_gene_vars >= n_top_genes] = np.nan
    ma_ranked = np.ma.masked_invalid(ranked_norm_gene_vars)
    median_ranked = np.ma.median(ma_ranked, axis=0).filled(np.nan)

    df["gene_name"] = df.index
    df["highly_variable_nbatches"] = num_batches_high_var
    df["highly_variable_rank"] = median_ranked
    df["variances_norm"] = np.mean(norm_gene_vars, axis=0)
    if flavor == "seurat_v3":
        sort_cols = ["highly_variable_rank", "highly_variable_nbatches"]
        sort_ascending = [True, False]
    elif flavor == "seurat_v3_paper":
        sort_cols = ["highly_variable_nbatches", "highly_variable_rank"]
        sort_ascending = [False, True]
    else:
        raise ValueError(f"Did not recognize flavor {flavor}")
    sorted_index = (
        df[sort_cols]
        .sort_values(sort_cols, ascending=sort_ascending, na_position="last")
        .index
    )
    # Return rank
    return pd.DataFrame(
        np.arange(len(sorted_index)), index=sorted_index, columns=["rank"]
    ).loc[columns]


@numba.njit(cache=True)
def _sum_and_sum_squares_clipped(
    indices: NDArray[np.integer],
    data: NDArray[np.floating],
    *,
    n_cols: int,
    clip_val: NDArray[np.float64],
    nnz: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    squared_batch_counts_sum = np.zeros(n_cols, dtype=np.float64)
    batch_counts_sum = np.zeros(n_cols, dtype=np.float64)
    for i in range(nnz):
        idx = indices[i]
        element = min(np.float64(data[i]), clip_val[idx])
        squared_batch_counts_sum[idx] += element**2
        batch_counts_sum[idx] += element

    return squared_batch_counts_sum, batch_counts_sum
