"""Plotting funcions for the batch embeddings."""

# mypy: disable-error-code="attr-defined"

from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger
from st_benchmark.core import BaseTransform
from sklearn.decomposition import PCA


class EmbeddingsPlots:
    """Embeddings plots class.

    Parameters
    ----------
    train_alignment_transform : Transform
        trained transform.
    save_plots : Boolean
        whether to save the plots, default True.
    """

    def __init__(
        self,
        train_alignment_transform: BaseTransform,
        output_dir: Path,
    ) -> None:
        self.is_embeddings = (
            train_alignment_transform.model.module.learnable_batch_embeddings
        )
        if self.is_embeddings:
            self.embeddings = train_alignment_transform.model.batch_embeddings
        else:
            logger.info("No batch embeddings found with the corresponding transform.")
            self.embeddings = None

        self.output_dir = output_dir

    def plot_embeddings_evolution(self):
        """Save evolution of the aligned embedding."""
        if self.embeddings is not None:
            pca_embeddings = [
                PCA(n_components=2).fit_transform(emb) for emb in self.embeddings
            ]
            # Create a figure
            plt.figure(figsize=(12, 8))

            # Define a color map with a fixed number of colors
            color_map = plt.cm.colors.ListedColormap(
                plt.cm.tab10.colors[: len(pca_embeddings)]
            )

            # Plot embeddings for each batch
            for epoch, emb in enumerate(pca_embeddings):
                if len(pca_embeddings) == 1:
                    alpha = 1.0
                else:
                    alpha = 0.5 * (
                        1 + epoch / (len(pca_embeddings) - 1)
                    )  # Calculate transparency based on batch number

                for batch, pca in enumerate(emb):
                    color = color_map(batch)  # Get color based on batch number
                    label = f"Batch {batch + 1}" if epoch == 0 else None
                    plt.scatter(pca[0], pca[1], label=label, alpha=alpha, color=color)

            # Add legend and labels
            plt.legend()
            plt.title("Evolution of Embeddings Over Batches")
            plt.xlabel("PCA Component 1")
            plt.ylabel("PCA Component 2")
            plt.savefig(self.output_dir / "batch_embeddings.png")
        pass
