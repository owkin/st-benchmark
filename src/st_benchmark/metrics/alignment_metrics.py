"""Evaluation funcions for the alignment."""

from pathlib import Path

import pandas as pd

from st_benchmark.constants import DATA_BATCH_KEY, DATA_LABEL_KEY
from st_benchmark.metrics.scib_metrics import scib_metrics_func


class AlignmentMetrics:
    """Basic alignment metrics.

    Parameters
    ----------
    x_test_unaligned : pd.DataFrame
        Unaligned test data.
    x_test : pd.DataFrame
        Aligned test data.
    labels_test : pd.DataFrame
        Test label dataframe.
    output_dir : Path
        Output directory for saving metrics.
    distance_metric : str
        Distance metric to use for calculations.
    x_train_unaligned : pd.DataFrame, optional
        Unaligned train data, by default None.
    x_train : pd.DataFrame, optional
        Aligned train data, by default None.
    labels_train : pd.DataFrame, optional
        Train label dataframe, by default None.
    compute_metrics : (bool | str), optional
        Flag for whether metrics are computed or not. Can be True, False or "train" for
        computing only on train data, by default True.
    experiment_name : str, optional
        Name of the experiment, by default None.
    """

    def __init__(
        self,
        x_test_unaligned: pd.DataFrame,
        x_test: pd.DataFrame,
        labels_test: pd.DataFrame,
        output_dir: Path,
        distance_metric: str,
        x_train_unaligned: pd.DataFrame = None,
        x_train: pd.DataFrame = None,
        labels_train: pd.DataFrame = None,
        compute_metrics: (bool | str) = True,
        experiment_name: str = None,
    ) -> None:
        self.X_train_unaligned = x_train_unaligned
        self.X_train = x_train
        self.labels_train = labels_train
        self.X_test_unaligned = x_test_unaligned
        self.X_test = x_test
        self.labels_test = labels_test
        self.output_dir = output_dir
        self.compute_metrics = compute_metrics
        self.distance_metric = distance_metric
        self.experiment_name = experiment_name

        self.metrics: dict[str, float] = {}

        if self.compute_metrics:
            self.compute_scib_metrics()
            self.save_metrics_json()

    def compute_scib_metrics(self) -> None:
        """Compute scib metrics."""
        # Compute train metrics only if train data is provided
        if self.X_train_unaligned is not None and self.X_train is not None and self.labels_train is not None:
            metrics_train = scib_metrics_func(
                self.X_train_unaligned,
                self.X_train,
                self.labels_train,
                prefix="train_scib_",
                metric=self.distance_metric,
                batch_key=DATA_BATCH_KEY,
                label_key=DATA_LABEL_KEY,
            )
            self.metrics.update(metrics_train["Aligned"].to_dict())

        # Compute test metrics if not train-only mode
        if self.compute_metrics != "train":
            metrics_test = scib_metrics_func(
                self.X_test_unaligned,
                self.X_test,
                self.labels_test,
                prefix="test_scib_",
                metric=self.distance_metric,
                batch_key=DATA_BATCH_KEY,
                label_key=DATA_LABEL_KEY,
            )
            self.metrics.update(metrics_test["Aligned"].to_dict())

    def save_metrics_json(self, filename=None):
        import json

        if filename is None:
            filename = self.output_dir / "alignment_metrics.json"
        metrics_to_save = {
            "experiment_name": self.experiment_name,
            "metrics": self.metrics,
        }
        with open(filename, "w") as f:
            json.dump(metrics_to_save, f, indent=2)
