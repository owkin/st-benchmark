"""Evaluation funcions for the alignment."""

from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pymde
import seaborn as sns
import torch.cuda
from sklearn import preprocessing

from st_benchmark.constants import DATA_BATCH_KEY, DATA_LABEL_KEY


class AlignmentPlots:
    """Basic alignment plots.

    Parameters
    ----------
    X_train : pd.DataFrame
        Aligned train data.
    labels_train : pd.DataFrame
        Train label dataframe.
    X_test : pd.DataFrame
        Aligned test data.
    labels_test : pd.DataFrame
        Test label dataframe.
    metrics : Dict[str, float]
        Dictionary with train and test metrics.
    compute_metrics : (bool | str)
        Flag for whether metrics are computed or not. Can be True, False or "train" for
        computing only on train data.
    """

    def __init__(
        self,
        x_train: pd.DataFrame,
        labels_train: pd.DataFrame,
        x_test: pd.DataFrame,
        labels_test: pd.DataFrame,
        output_dir: Path,
        distance_metric: str,
    ) -> None:
        self.X_train = x_train
        self.labels_train = labels_train
        self.X_test = x_test
        self.labels_test = labels_test
        self.output_dir = output_dir
        self.distance_metric = distance_metric

    def plot_aligned_embedding(
        self, save_html: bool = False, color_by: str = "sample_id"
    ) -> None:
        """Plot reduced dimension embedding of aligned space."""
        x = np.concatenate((self.X_train, self.X_test))

        labels_train = self.labels_train.copy()
        labels_train = labels_train.assign(cohort="train")
        labels_test = self.labels_test.copy()
        labels_test = labels_test.assign(cohort="test")
        labels = pd.concat([labels_train, labels_test], axis=0)

        if self.distance_metric == "cosine":
            # Euclidean distances on cosine-normalised data is equivalent to the use of
            # cosine distances on the original values.
            # https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6152897/
            l2_norm = np.linalg.norm(x, axis=1)
            x /= l2_norm[:, None]
        pymde.seed(0)
        mde = pymde.preserve_neighbors(
            x,
            embedding_dim=2,
            constraint=pymde.Standardized(),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        emb = mde.embed().cpu()

        labels = labels.assign(emb_0=emb[:, 0])
        labels = labels.assign(emb_1=emb[:, 1])

        # Create tumor_by_sample column
        def extract_tumor_sample(row):
            if 'malignant' in str(row['dominantcelltype']).lower():
                # Extract the last part after splitting by '.' from sample_id
                return row['sample_id'].split('_')[-1]
            else:
                return None

        labels = labels.assign(tumor_by_sample=labels.apply(extract_tumor_sample, axis=1))

        # --- Seaborn/Matplotlib PNG ---
        plt.figure(figsize=(8, 4))
        sns.scatterplot(data=labels, x="emb_0", y="emb_1", hue="sample_id", alpha=0.3)
        plt.title("Aligned Embedding (PNG)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "integrated_embedding_sample_id.png",
            format="png",
            bbox_inches="tight",
        )
        plt.close()

        plt.figure(figsize=(8, 4))
        sns.scatterplot(
            data=labels, x="emb_0", y="emb_1", hue="dominantcelltype", alpha=0.3
        )
        plt.title("Aligned Embedding (PNG)")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "integrated_embedding_dominant_cell_type.png",
            format="png",
            bbox_inches="tight",
        )
        plt.close()

        # Plot for tumor_by_sample with null values colored gray
        plt.figure(figsize=(8, 4))
        # Create a custom color palette where None/null values are gray
        tumor_samples = labels['tumor_by_sample'].dropna().unique()
        colors = plt.cm.Set3(np.linspace(0, 1, len(tumor_samples)))  # Use Set3 colormap for distinct colors
        color_dict = {sample: colors[i] for i, sample in enumerate(tumor_samples)}
        color_dict[None] = 'gray'  # Null values in gray

        # Plot null values in gray
        null_mask = labels['tumor_by_sample'].isna()
        if null_mask.any():
            plt.scatter(labels.loc[null_mask, 'emb_0'], labels.loc[null_mask, 'emb_1'],
                       c='gray', label='Non-malignant', alpha=0.5, s=20)

        # Create the plot
        for sample in tumor_samples:
            mask = labels['tumor_by_sample'] == sample
            plt.scatter(labels.loc[mask, 'emb_0'], labels.loc[mask, 'emb_1'],
                       c=[color_dict[sample]], label=sample, alpha=0.5, s=20)

        plt.title("Aligned Embedding - Tumor by Sample (PNG)")
        plt.xlabel("emb_0")
        plt.ylabel("emb_1")
        plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(
            self.output_dir / "integrated_embedding_tumor_by_sample.png",
            format="png",
            bbox_inches="tight",
        )
        plt.close()

        # --- Plotly HTML ---
        if save_html:
            fig = px.scatter(
                labels,
                x="emb_0",
                y="emb_1",
                color=color_by,
                title="Aligned Embedding (HTML)",
            )
            fig.write_html(
                self.output_dir / "aligned_embedding.html",
                full_html=True,
                include_plotlyjs="cdn",
            )


def alignment_scatterplot(df: pd.DataFrame, batch_key=None, label_key=None):
    """Plot scatterlpot for aligned embedding.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with embedding coordinates and metadata
    batch_key : str, optional
        Batch key in `df`, by default the value in configs.constants.DATA_BATCH_KEY
    label_key : str, optional
        Label key in `df`, by default the value in configs.constants.DATA_LABEL_KEY

    Returns
    -------
    go.Figure
        Scatterplot styled with batch and label.
    """
    if batch_key is None:
        batch_key = DATA_BATCH_KEY
    if label_key is None:
        label_key = DATA_LABEL_KEY
    colormap = px.colors.qualitative.Plotly
    hovertemplate = (
        "<b>%{customdata[1]}, %{customdata[3]}</b><br><br>"
        + "Cohort: %{customdata[2]}<br>"
        + f"{batch_key}: %{{customdata[3]}}<br>"
    )
    customdata_columns = [
        label_key,
        "cohort",
        batch_key,
    ]
    scatterplot = go.Figure()

    label_style: dict[str, List[List[str]]] = {"marker.color": [], "name": []}
    batch_style: dict[str, List[List[str]]] = {"marker.color": [], "name": []}

    batch_le = preprocessing.LabelEncoder()
    batch_le.fit(df[batch_key])

    for i, outer_label in enumerate(sorted(df[batch_key].unique())):
        for j, label in enumerate(sorted(df[label_key].unique())):
            # Add scatter trace with tumor samples
            tissue_tumor = df.query(
                f"{batch_key} == '{outer_label}' and {label_key} == '{label}'"
            )
            scatterplot.add_trace(
                go.Scattergl(
                    mode="markers",
                    x=tissue_tumor["emb_0"],
                    y=tissue_tumor["emb_1"],
                    customdata=tissue_tumor[customdata_columns].reset_index(),
                    hovertemplate=hovertemplate,
                    opacity=0.7,
                    marker={
                        "color": colormap[j % len(colormap)],
                        "size": 7,
                        "symbol": i % 12,
                        "opacity": 0.7,
                    },
                    name=f"{label} - {outer_label}",
                    visible="legendonly" if label == "nan" else None,
                )
            )

            label_style["marker.color"].append(colormap[j % len(colormap)])
            batch_style["marker.color"].append(
                [
                    colormap[m % len(colormap)]
                    for m in batch_le.transform(tissue_tumor[batch_key])
                ]
            )

    scatterplot.update_layout(
        updatemenus=[
            {
                "buttons": [
                    {
                        "args": ["marker.color", label_style["marker.color"]],
                        "label": label_key,
                        "method": "restyle",
                    },
                    {
                        "args": ["marker.color", batch_style["marker.color"]],
                        "label": batch_key,
                        "method": "restyle",
                    },
                ],
                "direction": "down",
                "pad": {"r": 10, "t": 10},
                "showactive": True,
                "x": 0.1,
                "xanchor": "left",
                "y": 1.1,
                "yanchor": "top",
            },
        ]
    )

    return scatterplot
