"""Evaluation funcions for the classification."""

from pathlib import Path
from typing import Dict

import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from st_benchmark.constants import DATA_LABEL_KEY


class ClassificationMetrics:
    """Basic classification metrics.

    This class computes the classification metrics for the datasets.
    For now, only 3 metrics are computed:
        - balanced accuracy
        - f1 score 'macro'
        - f1 score 'weighted'
    the predictions dataframe must have the '0' column and the labels 'DATA_LABEL_KEY'
    IMPORTANT: the predictions here are not probabilities, they are the highest probability class outputed by the model
    (TO DO: change that to llows the computation of metric like top3 accuracy, pertinent?)

    Parameters
    ----------
    predictions_train : pd.DataFrame
        Aligned train data with O in predictions_train.columns
    labels_train : pd.DataFrame
        Train label dataframe with DATA_LABEL_KEY in labels_train.columns.
    predictions_test : pd.DataFrame
        Aligned test data.
    labels_test : pd.DataFrame
        Test label dataframe.
    compute_metrics : (bool | str)
        Flag for whether metrics are computed or not. Can be True, False or "train" for
        computing only on train data.

    Attributes
    ----------
    metrics : Dict[str, float]
        Dictionary with train and test metrics.
    """

    def __init__(
        self,
        predictions_train: pd.DataFrame,
        labels_train: pd.DataFrame,
        predictions_test: pd.DataFrame,
        labels_test: pd.DataFrame,
        output_dir: Path,
        compute_metrics: (bool | str),
    ) -> None:
        self.predictions_train = predictions_train
        self.labels_train = labels_train
        self.predictions_test = predictions_test
        self.labels_test = labels_test
        self.output_dir = output_dir
        self.compute_metrics = compute_metrics

        self.metrics: Dict[str, float] = {}
        if self.compute_metrics:
            self.compute_classification_metrics()

    def compute_classification_metrics(self) -> None:
        """Compute classification metrics."""
        metrics_train = supervised_metrics_func(
            self.predictions_train, self.labels_train, prefix="train_cla_"
        )
        self.metrics.update(metrics_train["Aligned"].to_dict())
        if self.compute_metrics != "train":
            metrics_test = supervised_metrics_func(
                self.predictions_test, self.labels_test, prefix="test_cla_"
            )
            self.metrics.update(metrics_test["Aligned"].to_dict())


def supervised_metrics_func(
    predictions: pd.DataFrame,
    labels_cla: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    """Compute sklearn metrics."""
    bal_acc = balanced_accuracy_score(labels_cla[DATA_LABEL_KEY], predictions[0])
    # top3 = top_k_accuracy_score(labels_cla, predictions, k=3)
    fscore_micro = f1_score(labels_cla[DATA_LABEL_KEY], predictions[0], average="micro")
    fscore_weight = f1_score(
        labels_cla[DATA_LABEL_KEY], predictions[0], average="weighted"
    )

    dict_metrics = {
        "bal_acc": [bal_acc],
        # "Top 3": top3,
        "f1_micro": [fscore_micro],
        "f1_weight": [fscore_weight],
    }

    results = pd.DataFrame.from_dict(dict_metrics)
    results.columns = pd.Index([prefix + col for col in results.columns])
    results = results.T.rename(columns={0: "Aligned"})

    return results


class ConfusionMatrix:
    """Basic confusion matric computation class.

    Parameters
    ----------
    predictions_train : pd.DataFrame
        Aligned train data with O in predictions_train.columns
    labels_train : pd.DataFrame
        Train label dataframe with DATA_LABEL_KEY in labels_train.columns.
    predictions_test : pd.DataFrame
        Aligned test data.
    labels_test : pd.DataFrame
        Test label dataframe.

    Attributes
    ----------
    conf_train : pd.DataFrame
        Dataframe with training confusion matrix.
    conf_test : pd.DataFrame
        Dataframe with testing confusion matrix.
    """

    def __init__(
        self,
        predictions_train: pd.DataFrame,
        labels_train: pd.DataFrame,
        predictions_test: pd.DataFrame,
        labels_test: pd.DataFrame,
        output_dir: (Path | None) = None,
    ):
        pred_train_serie = predictions_train[0]
        label_train_serie = labels_train[DATA_LABEL_KEY]
        pred_test_serie = predictions_test[0]
        label_test_serie = labels_test[DATA_LABEL_KEY]

        self.conf_train = pd.DataFrame(
            data=confusion_matrix(label_train_serie, pred_train_serie)
        )
        self.conf_test = pd.DataFrame(
            confusion_matrix(label_test_serie, pred_test_serie)
        )
        self.output_dir = output_dir

    def save_confusion_matrix(self):
        """Save confusion matrices."""
        self.conf_train.to_csv(self.output_dir / "conf_matrix_train.csv")
        self.conf_test.to_csv(self.output_dir / "conf_matrix_test.csv")
