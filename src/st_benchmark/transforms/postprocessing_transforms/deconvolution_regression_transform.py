
"""Wrapper class for the deconvolution regression model."""

import pandas as pd
from loguru import logger
from st_benchmark.core import types
from st_benchmark.core import MultiDatasetSplit
from st_benchmark.core import BaseTransform

from st_benchmark.models.deconvolution_regression import DeconvolutionRegression


class DeconvolutionRegressionTransform(BaseTransform):
    """Wrapper class for the deconvolution regression model.

    Parameters
    ----------
        model_kwargs : (dict | None), optional
            kwargs passed on to the declaration of the deconvolution regression model, see
            DeconvolutionRegression.train() method, by default None
        target: str, optional
            the target to predict for the different granularity levels,
            must be a column of train_dataset.labels_dataframes["deconvolution_fractions"]
            if None, DATA_LABEL_KEY is used as target.
            by default None
        modality: str, optional
            the modality of the data, by default "visium"
        aligned_modality: str | None, optional
            the aligned modality to use for prediction, by default None
        DATA_LABEL_KEY: str, optional
            the key for the deconvolution fractions in the dataset, by default "deconvolution_fractions"
        do_classification: bool, optional
            whether to perform classification, by default False
        do_deconvolution: bool, optional
            whether to perform deconvolution, by default True
        ood: bool, optional
            if True, treat all malignant cell types as the same label for out-of-distribution handling,
            by default False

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
    """

    def __init__(
        self,
        model_kwargs: dict | None = None,
        target: str | None = None,
        modality: str = "visium",
        aligned_modality: str | None = None,
        DATA_LABEL_KEY: str = "deconvolution_fractions",
        do_classification: bool = False,
        do_deconvolution: bool = True,
        ood: bool = False,
    ):
        super().__init__()
        if model_kwargs is None:
            model_kwargs = {}
        self.model_kwargs = model_kwargs

        if isinstance(target, str):
            self.target = target
        else:
            self.target = DATA_LABEL_KEY

        self.modality = modality
        # Use provided aligned_modality or fallback to default
        if aligned_modality is not None:
            self.aligned_modality = aligned_modality
        else:
            self.aligned_modality = f"{modality}_aligned"

        self.do_classification = do_classification
        self.do_deconvolution = do_deconvolution
        self.ood = ood

    def _init_models(self, train_dataset_aligned: MultiDatasetSplit, label_dataset: pd.DataFrame):
        """Init method initialize the prediction model."""
        # Get the aligned data and deconvolution fractions
        deconv_fractions = label_dataset.copy()

        # Handle OOD malignant cell types if requested
        if self.ood:
            # Group all malignant cell types into a single category
            malignant_cols = [col for col in deconv_fractions.columns if "Malignant" in col]
            if malignant_cols:
                # Create a combined malignant column
                deconv_fractions["Malignant_combined"] = deconv_fractions[malignant_cols].sum(axis=1)
                # Remove individual malignant columns
                deconv_fractions = deconv_fractions.drop(columns=malignant_cols)
                logger.info(f"OOD mode: Combined {len(malignant_cols)} malignant cell types into 'Malignant_combined'")

        # Initialize the model with dimensions
        self.model = DeconvolutionRegression(
            input_dim=train_dataset_aligned.shape[1],
            output_dim=deconv_fractions.shape[1],
        )

        # Store the processed deconvolution fractions for later use
        self.processed_deconv_fractions = deconv_fractions

    def fit(self, train_dataset: MultiDatasetSplit):
        """Fit the deconvolution regression model to the given aligned data outputted by the aligner.

        Parameters
        ----------
        train_dataset : MultiDatasetSplit
            training data.

        Returns
        -------
        DeconvolutionRegressionTransform
            self with fitted.
        """
        train_dataset_aligned = train_dataset.get_x(self.aligned_modality, False)
        label_dataset = train_dataset.features_dataframes["deconvolution_fractions"]
        self._init_models(train_dataset_aligned, label_dataset)
        self.model.train(train_dataset_aligned, self.processed_deconv_fractions, **self.model_kwargs)
        return self

    def transform(self, batch: types.Batch):
        """Predict the deconvolution fractions using the fitted model.

        Parameters
        ----------
        batch : types.Batch
            training data.

        Returns
        -------
        types.Batch
            batch with predicted deconvolution fractions.
        """
        X = batch["features"][self.aligned_modality]
        # Convert to numpy if needed
        if hasattr(X, 'toarray'):
            X = X.toarray()
        elif hasattr(X, 'numpy'):
            X = X.numpy()

        # Get predictions
        predictions = self.model.predict(X)

        # Handle OOD mode: convert back to original format if needed
        if self.ood and hasattr(self, 'processed_deconv_fractions'):
            # Convert predictions back to original format
            # This would need to be implemented based on how you want to distribute
            # the combined malignant prediction back to individual malignant types
            # For now, we'll store the OOD predictions as-is
            pass

        # Store predictions
        batch["features"][f"{self.modality}_predicted"] = predictions

        # Clean up temporary dense array to free memory
        del X

        return batch
