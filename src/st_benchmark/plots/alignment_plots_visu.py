"""Plotting funcions for the alignment."""

import gc
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd
import scanpy as sc

from st_benchmark.constants import DATA_BATCH_KEY, DATA_LABEL_KEY


# from st-benchmark.example_cla import config


class AlignmentPlotsVisu:
    """Basic alignment plots class.

    Parameters
    ----------
    adata : AnnData
        adata containing "X_aligned" obsm.
    save_plots : Boolean
        whether to save the plots, default True.
    """

    def __init__(
        self,
        x_train: pd.DataFrame,
        labels_train: pd.DataFrame,
        x_test: pd.DataFrame,
        labels_test: pd.DataFrame,
        output_dir: (Path | None) = None,
    ) -> None:
        x_aligned = pd.concat([x_train, x_test])
        labels = pd.concat([labels_train, labels_test])
        adata = ad.AnnData(X=x_aligned.values)
        adata.obs[DATA_LABEL_KEY] = labels[DATA_LABEL_KEY].values
        adata.obs[DATA_BATCH_KEY] = labels[DATA_BATCH_KEY].values

        self.adata = adata

        self.output_dir = output_dir

    def plot_umap_aligned(self):
        """Save umap of the aligned embedding."""
        adata = self.adata.copy()

        sc.pp.neighbors(adata)
        sc.tl.umap(adata)
        sc.pl.umap(
            adata, color=[DATA_BATCH_KEY, DATA_LABEL_KEY], wspace=1, show=False
        )  #  color= [DATA_BATCH_KEY, DATA_LABEL_KEY]
        plt.savefig(self.output_dir / "umap.png")
        # plot = plt.gcf()
        # with open(
        #    self.output_dir / "umap.html", "w", encoding="utf-8"
        # ) as fig:
        #    fig.write(plot.to_html(full_html=False, include_plotlyjs="cdn"))
        del adata
        gc.collect()

    def plot_tsne_aligned(self):
        """Save t-SNE of the aligned embedding."""
        adata = self.adata.copy()

        # adata.layers["X_aligned"] = adata.obsm["X_aligned"]
        # sc.pp.pca(adata, layer= "X_aligned")

        sc.tl.tsne(adata)
        sc.pl.tsne(
            adata, color=[DATA_BATCH_KEY, DATA_LABEL_KEY], wspace=1, show=False
        )  # color= [DATA_BATCH_KEY, DATA_LABEL_KEY],
        plt.savefig(self.output_dir / "tsne.png")
        # plot = plt.gcf()
        # with open(
        #    self.output_dir / "tsne.html", "w", encoding="utf-8"
        # ) as fig:
        #    fig.write(plot.to_html(full_html=False, include_plotlyjs="cdn"))
