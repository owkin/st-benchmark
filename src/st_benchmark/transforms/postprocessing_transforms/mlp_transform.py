"""Wrapper class for the SVM classifier model."""

import sklearn
import sklearn.pipeline
import sklearn.preprocessing
import xgboost as xgb
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from st_benchmark.core import BaseTransform
from sklearn.preprocessing import LabelEncoder


try:
    import cupy as cp

    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


class MLPPredictorTransform(BaseTransform):
    """Wrapper class for the prediction model: SVM.

    Parameters
    ----------
        model_kwargs : (dict | None), optional
            kwargs passed on to the declaration of the SVC model, see
            sklearn.SVM.SVC, by default None
        target : str, optional
            the target to predict for the different granularity levels,
            must be a column of train_dataset.labels_dataframes["celltype"] for now.
            if None, DATA_LABEL_KEY is used as target.
            by default None
        modality: str, optional
            the modality of the data, by default "rnaseq"

    Attributes
    ----------
        x_: pd.Dataframe,
            object where the aligned data is stored.
        origin_col_id: int,
            Index of the DATA_BATCH_KEY in the 'metadata' features dataframe.
        primary_site_col_id: int,
            Index of the DATA_LABEL_KEY in the 'metadata' features dataframe.
        batch_key: str,
            Key for the batch column in the metadata.
        label_key: str,
            Key for the label column in the metadata.
        anchor_batch: str,
            Batch to use as anchor for the alignment.
    """

    def __init__(
        self,
        model_kwargs: dict | None = None,
        target: str | None = None,
        modality: str = "rnaseq",
        DATA_LABEL_KEY: str = "celltype",
        do_classification: bool = True,
        do_deconvolution: bool = False,
    ):
        super().__init__()
        if model_kwargs is None:
            model_kwargs = {}
        self.model_kwargs = model_kwargs
        self.label_encoder = LabelEncoder()

        # Where the data will be stored at each training run
        # self.data_aligned = None
        # self.data_batch_col_id = None
        # self.label_col_id = None

        if isinstance(target, str):
            self.target = target
        else:
            self.target = DATA_LABEL_KEY

        self.modality = modality
        self.do_classification = do_classification
        self.do_deconvolution = do_deconvolution

    def _init_models(self):
        """Init method initialize the prediction model."""
        self.predictor_model = xgb.XGBClassifier(device="gpu", **self.model_kwargs)
        self.scaler = sklearn.preprocessing.StandardScaler()

        self.model = sklearn.pipeline.Pipeline(
            [("scaler", self.scaler), ("predictor", self.predictor_model)], verbose=True
        )

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the SVC model to the given aligned data outputted by the aligner.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            training data.

        Returns
        -------
        SVCPredictorTransform
            self with fitted.
        """
        self._init_models()
        train_dataset_aligned = train_dataset.get_x(f"{self.modality}_aligned", False)
        label_dataset_aligned = train_dataset.labels_dataframes["celltype"][self.target]
        encoded_labels = self.label_encoder.fit_transform(label_dataset_aligned)

        # Move data to GPU if possible
        if (
            HAS_CUPY
            and hasattr(self.model, "get_booster")
            and getattr(self.model, "device", None) == "gpu"
        ):
            train_dataset_aligned = cp.asarray(train_dataset_aligned)
            encoded_labels = cp.asarray(encoded_labels)
        # self.scaler.fit(train_dataset_aligned)
        self.model = self.model.fit(train_dataset_aligned, encoded_labels)
        return self.model

    def transform(self, batch: types.Batch):
        """Predict the label using the fitted SVC model.

        Parameters
        ----------
        batch : types.Batch
            training data.

        Returns
        -------
        np.ndarray
            predicted data (!not probabilities!).
        """
        X = batch["features"][f"{self.modality}_aligned"]
        # Move data to GPU if possible
        if (
            HAS_CUPY
            and hasattr(self.model, "get_booster")
            and getattr(self.model, "device", None) == "gpu"
        ):
            X = cp.asarray(X)
        svc_output = self.model.predict(X)
        # Move back to CPU if needed
        if HAS_CUPY and isinstance(svc_output, cp.ndarray):
            svc_output = cp.asnumpy(svc_output)
        batch["features"][f"{self.modality}_predicted"] = (
            self.label_encoder.inverse_transform(svc_output)
        )
        return batch
