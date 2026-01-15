"""Base transform for RnaSeq preprocessing."""

# mypy: disable-error-code="has-type"
# ruff: noqa: PLR0912, PLR0915

import os
from typing import Callable, Literal, Sequence

import numpy as np
import pandas as pd
import sklearn
from st_benchmark.core import MultiDatasetSplit        
from st_benchmark.core import RnaSeqPreprocessing
from st_benchmark.core import select_protein_coding_genes
from scipy import sparse
from sklearn.preprocessing import StandardScaler

from st_benchmark.transforms.preprocessing_transforms.gene_ontology_methods import (
    compute_highly_variable_genes_biologically_informed,
)
from st_benchmark.transforms.preprocessing_transforms.scanpy_sparse_highly_variable_genes import (
    _highly_variable_genes_seurat_v3,
)


class RnaSeqPreproTransform(RnaSeqPreprocessing):
    """Base transform for rnaseq preprocessing.

    max_genes : int, optional
        number of genes to keep, by default 5000
    scaling_method : str, optional
        scaling method to use, see st_benchmark.core.rnaseq_preprocessing.RnaSeqPreprocessing, by default "log-mean"
    filtering_method : str | list[str], optional
        filtering method, see st_benchmark.core.rnaseq_preprocessing.RnaSeqPreprocessing, by default "log-mad"
    protein_coding_only : bool, optional
        whether to only use proteins, by default False
    dataset_origin : tuple[str, str], optional
        see st_benchmark.core.rnaseq_preprocessing.RnaSeqPreprocessing, by default None
    gene_list : str | Sequence[str], optional
        see st_benchmark.core.rnaseq_preprocessing.RnaSeqPreprocessing, by default ""
    get_healthy_rnaseq : Callable[[], pd.DataFrame], optional
        see st_benchmark.core.rnaseq_preprocessing.RnaSeqPreprocessing, by default None
    """

    def __init__(
        self,
        max_genes: int = 5000,
        scaling_method: str = "log-mean",
        filtering_method: str | list[str] = "variance",
        protein_coding_only: bool = False,
        dataset_origin: tuple[str, str] | None = None,
        gene_list: str | Sequence[str] = "",
        get_healthy_rnaseq: Callable[[], pd.DataFrame] | None = None,
        ranking_method: Literal["normal", "ontology"] = "normal",
        path_ontology_information: str | None = None,
        preprocessing_kwargs: dict | None = None,
    ) -> None:
        super().__init__(
            max_genes,
            scaling_method,
            filtering_method,
            protein_coding_only,
            dataset_origin,
            gene_list,
            get_healthy_rnaseq,
        )

        self.ranking_method = ranking_method
        self.preprocessing_kwargs = preprocessing_kwargs or {}
        # Use environment variable if path_ontology_information is None
        self.path_gmt_file = path_ontology_information or os.getenv(
            "GENE_ONTOLOGY_PATH",
            "data/gene_ontology_C5_msigdb.gmt"
        )

    def fit(  # pylint: disable=too-many-statements
        self, train_dataset: MultiDatasetSplit
    ):
        """Compute gene list and fit the scaler used for later transformation.

        Parameters
        ----------
        train_dataset: MultiDatasetSplit
            Dataset with untransformed RNA-seq data

        Returns
        -------
        self

        Raises
        ------
        NotImplementedError
            Raises error for invalid gene selection methods
        """
        # Accept both 'rnaseq' and 'visium' as valid modalities
        modality = None
        for m in ["rnaseq", "visium"]:
            if m in train_dataset.modalities:
                modality = m
                break
        if modality is not None:
            x = train_dataset.features_dataframes[modality].copy()
            if sparse.issparse(x):
                columns = train_dataset.features_datasets[modality].columns
                index = train_dataset.features_datasets[modality].index
            else:
                columns = x.columns
                index = x.index

            original_columns = pd.Index(columns)

            # Create dummy batch, retrieve batch if any
            batch = pd.Series(0, index=index)
            if self.dataset_origin:
                batch = train_dataset.features_dataframes[self.dataset_origin[0]][
                    self.dataset_origin[1]
                ]

            #
            # Step 1: Intersection with input gene list and protein coding genes
            #
            if sparse.issparse(x):
                protein_coding_columns = select_protein_coding_genes(columns)
                x = x[
                    :,
                    [
                        c in self.predefined_gene_list or c in protein_coding_columns
                        for c in columns
                    ],
                ]
                columns = [
                    c
                    for c in columns
                    if c in self.predefined_gene_list or c in protein_coding_columns
                ]
            else:
                if len(self.predefined_gene_list) > 0:
                    x = x.loc[:, x.columns.intersection(self.predefined_gene_list)]
                if self.protein_coding_only:
                    x = x.loc[:, select_protein_coding_genes(columns)]
                columns = x.columns

            #
            # Step 2: compute gene ranks and take the top max_genes
            #

            if self._filters_to_apply and self.ranking_method == "ontology":
                if self.path_gmt_file is None:
                    raise ValueError("Please inform a GMT file path.")

                self._genes_kept = compute_highly_variable_genes_biologically_informed(
                    x,
                    columns,
                    self.max_genes,
                    self.path_gmt_file,
                    **self.preprocessing_kwargs,
                )

            elif self._filters_to_apply and self.max_genes > 0:
                if sparse.issparse(x):
                    gene_ranks = self.rank_genes_sparray(x, columns, batch)
                else:
                    gene_ranks = self.rank_genes(x, batch)
                self._genes_kept = gene_ranks.sort_values()[: self.max_genes].index
            else:
                self._genes_kept = x.columns

            #
            # Step 3: Scaler
            #

            # Save gene list for future fit_transform but keep the same columns.

            # Create a set to track seen column names
            if self._filters_to_apply and self.ranking_method == "ontology":
                seen_columns = set()
                # List to hold indices of first occurrences of genes in the columns
                columns_to_keep_unique = []
                for g in self._genes_kept:
                    if g in original_columns and g not in seen_columns:
                        k = original_columns.get_loc(g)
                        if isinstance(k, np.ndarray):
                            columns_to_keep_unique.append(np.argmax(k))
                        else:
                            columns_to_keep_unique.append(k)
                        seen_columns.add(g)
                self.columns_to_keep = columns_to_keep_unique

                self.max_genes = len(self.columns_to_keep)

            else:
                self.columns_to_keep = [
                    original_columns.get_loc(g) for g in self._genes_kept
                ]

            # x = x[self._genes_kept].values
            if sparse.issparse(x):
                # For sparse matrices, slice by gene indices
                x = x[:, [i for i, gene in enumerate(columns) if gene in self._genes_kept]]
                if hasattr(x, 'columns') and x.columns is not None:
                    x.columns = [columns[i] for i in self.columns_to_keep]
            else:
                x = x.iloc[:, self.columns_to_keep].values

            if sparse.issparse(x) and isinstance(self.scaler, sklearn.preprocessing._data.MinMaxScaler):
                    x_dense = x.toarray()
                    self.scaler.fit(x_dense)
                    del x_dense  # Clean up temporary dense array
            else:
                self.scaler.fit(x)

            # Future fit_transform with this object will re-use the same genes and just scale the data.
            self._filters_to_apply = None

        print("Done fitting RnaSeqPreproTransform")
        return self

    def rank_genes_sparray(
        self, X: sparse.sparray, columns: list[str], batch: pd.Series
    ) -> pd.Series:
        """Rank genes variances for sparse matrix.

        Rank genes according to each method contained in self.gene_filtering, then
        take the minimum rank of each gene across methods (and batches, if specified).

        Parameters
        ----------
        X : sparse.sparray
            RNA-seq data (Filtered on gene list, possibly log-scaled)
        batch : pd.Series
            Series containing the batch ID for each sample

        Returns
        -------
        pd.Series


        Raises
        ------
        NotImplementedError
            Raises error for invalid gene selection methods
        """
        gene_ranks = {}

        for filtering in self._filters_to_apply:  # type: ignore
            for _batch in batch.unique():
                X_batch = X[batch == _batch]
                method = filtering.lower()
                #
                # Classic filters
                #
                if method in {"variance", "log-variance"}:
                    scaler = StandardScaler(copy=False, with_mean=False)
                    if "log-" in method:
                        X_batch.data = np.log1p(X_batch.data)
                    scaler.fit(X_batch)
                    variances = pd.Series(scaler.var_, index=columns)
                    # Ranks, highest variance first
                    ranks = (-variances).argsort().argsort()
                elif method == "seuratv3":
                    ranks = _highly_variable_genes_seurat_v3(
                        sparse.csr_matrix(X_batch), columns
                    )
                else:
                    raise NotImplementedError(
                        f"Sparse matrix filtering method {method} not implemented."
                    )
                # Add ranks to results dict
                gene_ranks[f"{filtering}_{_batch}"] = ranks

        # Perform union of methods : take min ranks across methods and batches
        min_gene_ranks = pd.concat(
            [ranks for _, ranks in gene_ranks.items()], axis=1
        ).apply(min, axis=1)

        return min_gene_ranks

    def transform(self, batch):
        """Transform data following preprocessing steps."""
        # Accept both 'rnaseq' and 'visium' as valid modalities
        modality = None
        for m in ["rnaseq", "visium"]:
            if m in batch["features"]:
                modality = m
                break
        if modality is not None:
            x = batch["features"][modality]
            x = x[..., self.columns_to_keep]
            if sparse.issparse(x) and isinstance(self.scaler, sklearn.preprocessing._data.MinMaxScaler):
                x_dense = x.toarray()
                x_scaled = self.scaler.transform(x_dense)
                # Use csr_array to match the original data type
                x = sparse.csr_array(x_scaled)
                del x_dense, x_scaled  # Clean up temporary dense arrays
            else:
                x = self.scaler.transform(x)
            batch["features"][modality] = x
            if "feature_names" not in batch:  # avoid losing previously stored names
                batch["feature_names"] = {}
            batch["feature_names"][modality] = self._genes_kept
        return batch
