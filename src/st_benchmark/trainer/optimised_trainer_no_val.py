"""Base alignment trainer with metrics."""

# ruff: noqa: PLR0915

import gc
import os
import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scipy
from loguru import logger
from st_benchmark.core.data import dataset, multidataset
from st_benchmark.core.base import base_trainer

from st_benchmark.datasets.data_utils.alignment_split import stratified_cross_val_split
from st_benchmark.metrics.alignment_metrics import AlignmentMetrics
from st_benchmark.metrics.classification_metrics import (
    ClassificationMetrics,
    ConfusionMatrix,
)
from st_benchmark.metrics.deconvolution_metrics import DeconvolutionMetrics
from st_benchmark.metrics.scgraph_metric import scgraph_metric
from st_benchmark.metrics.spatial_metrics import SpatialMetrics
from st_benchmark.plots.alignment_plots import AlignmentPlots
from st_benchmark.plots.embeddings_plots import EmbeddingsPlots
from st_benchmark.plots.losses_plots import plot_losses


class OptimisedTrainerNoVal(base_trainer.BaseTrainer):
    """Base alignment trainer class with metrics functions for case of no validation set.

    Parameters
    ----------
    compute_metrics : (bool | str)
        Flag for whether metrics are computed or not. Can be True, False or "train" for
        computing only on train data.
    distance_metric : str
        The distance metric to be used in pyMDE knn computation and scib metrics, either
        'cosine' or 'euclidean', by default 'csosine'.
    save_aligned_space : bool
        Flag for wheter the aligned space is saved to disk or not, by default True.
    base_output_dir : (str | None)
        Base output directory for saving the results, by default None.
    base_experiment_name : (str | None)
        Base experiment name for saving the results, by default None.
    compute_metrics_total : bool
        Flag for whether alignment metrics are computed or not, This is used to only compute
        classification metrics, which are computationally efficient (in order to fasten the
        training process), by default True.
    run_ray : bool
        Flag for whether the trainer is run in a ray context or not, this parameter should
        be True whe using ray, otherwise the metrics and plotswill be saved at strange locations,
        by default False.
    plot_alignment : bool
        Flag for whether to plot alignment plots or not, by default False.
    modality : str
        The modality to process (e.g. 'rnaseq', 'visium'), by default 'visium'
    """

    def __init__(
        self,
        compute_metrics: bool | str = True,
        distance_metric: Literal["cosine", "euclidean"] = "cosine",
        save_aligned_space: bool = True,
        base_output_dir: str | None = None,
        base_experiment_name: str | None = None,
        compute_metrics_total: bool = True,
        run_ray: bool = False,
        plot_alignment: bool = False,
        modality: str = "visium",
        split_for_prediction_type: str = "iid",
        data_batch_key: str = "sample_id",
    ) -> None:
        super().__init__()
        self.metrics: dict[str, float] = {}
        self.compute_metrics = compute_metrics
        assert self.compute_metrics in {
            True,
            False,
            "train",
        }, "`compute_metrics` should be either True, False or 'train'."
        self.distance_metric = distance_metric
        assert self.distance_metric in {
            "cosine",
            "euclidean",
        }, "`distance_metric` should be either 'cosine' or 'euclidean'."
        self._save_aligned_space = save_aligned_space
        self.modality = modality

        if base_output_dir is None:
            base_output_dir = "bin"
        self.base_output_dir = base_output_dir

        if base_experiment_name is None:
            base_experiment_name = "basic_alignment"
        self.base_experiment_name = base_experiment_name

        self.run_ray = run_ray

        self.compute_metrics_total = compute_metrics_total
        self.plot_alignment = plot_alignment
        self.split_for_prediction_type = split_for_prediction_type
        self.data_batch_key = data_batch_key

    def fit(
        self,
        whole_dataset: multidataset.MultiDatasetSplit,
        _: multidataset.MultiDatasetSplit,
        fold_id: int | str,
    ) -> base_trainer.BaseTrainer:
        """Compute all metrics from AlignmentMetrics and ClassificationMetrics.
        This is used for case of no validation set.
        Train set is split for prediction task.

        Parameters
        ----------
        train dataset
        val dataset
        """
        ### Initialisation
        if not self.run_ray:
            path_plots = Path(
                self.base_output_dir
                + f"/{self.base_experiment_name}/fold_{str(fold_id)}/plots"
            )
        else:
            path_plots = Path(
                self.base_output_dir
                + f"/{self.base_experiment_name}_results/{self.base_experiment_name}_trial_{self.context_hash}/fold_{str(fold_id)}/plots"
            )

        os.makedirs(path_plots, exist_ok=True)

        self.set_output_dir(path_plots)


        ### Aligning the datasets

        ## Training
        transform = whole_dataset.transform

        whole_dataset.set_transform(transform.transformations["preprocessing"])
        whole_dataset._ds_features[self.modality] = dataset.Dataset(
            whole_dataset.get_x(self.modality, False)
        )

        whole_dataset.set_transform(transform.transformations["alignment"])
        whole_dataset._ds_features[f"{self.modality}_aligned"] = dataset.Dataset(
            whole_dataset.get_x(f"{self.modality}_aligned", True)
        )

        if self.split_for_prediction_type == "iid":
            train_and_validation_indices = stratified_cross_val_split(whole_dataset,
                                                                                n_splits=5,
                                                                                n_repeats=1,
                                                                                group_on=None,
                                                                                stratify_on=self.data_batch_key,
                                                                                seed=42)
        elif self.split_for_prediction_type == "ood":
            train_and_validation_indices = stratified_cross_val_split(whole_dataset,
                                                                                n_splits=5,
                                                                                n_repeats=1,
                                                                                group_on=self.data_batch_key,
                                                                                stratify_on=None,
                                                                                seed=42)
        all_train_indices = [aux[0] for aux in train_and_validation_indices]
        all_validation_indices = [aux[1] for aux in train_and_validation_indices]


        train_dataset = multidataset.MultiDatasetSplit(base_dataset=whole_dataset, indices=all_train_indices[0])
        validation_dataset = multidataset.MultiDatasetSplit(base_dataset=whole_dataset, indices=all_validation_indices[0])

        labels_train = train_dataset.labels_dataframes["celltype"]
        labels_val = validation_dataset.labels_dataframes["celltype"]

        ### Compute metrics & save plots & perform downstream tasks

        self.metrics = {}

        ## Save integration embeddings and training-related plots
        # Save aligned space
        if self._save_aligned_space:
            start_time = time.time()
            self.save_aligned_space(
                train_dataset._ds_features[self.modality].get_array(),
                validation_dataset._ds_features[self.modality].get_array(),
                train_dataset._ds_features[f"{self.modality}_aligned"].get_array(),
                validation_dataset._ds_features[f"{self.modality}_aligned"].get_array(),
                labels_train,
                labels_val,
            )
            logger.info(
                f"Saved aligned space and labels to {self._output_dir} in {time.time() - start_time:.2f} seconds"
            )

        # Save alignment plots
        if self.plot_alignment:
            start_time = time.time()
            plot_alignment = AlignmentPlots(
                x_train=train_dataset._ds_features[f"{self.modality}_aligned"].get_array(),
                labels_train=labels_train,
                x_test=validation_dataset._ds_features[f"{self.modality}_aligned"].get_array(),
                labels_test=labels_val,
                output_dir=self._output_dir,
                distance_metric=self.distance_metric,
            )
            plot_alignment.plot_aligned_embedding()
            logger.info(
                f"AlignmentPlots computation time: {time.time() - start_time:.2f} seconds"
            )

        # Save training losses if available
        if transform.transformations["alignment"].do_plot_losses:
            plot_losses(
                transform.transformations["alignment"].model.losses,
                self._output_dir,
                "train",
            )

        # Save embeddings evolution if learnable embeddings are used in scVI
        try:
            learnable_embeddings = transform.transformations[
                "alignment"
            ].model.module.learnable_batch_embeddings
        except AttributeError:
            learnable_embeddings = False
        if learnable_embeddings:
            start_time = time.time()
            plot_embeddings = EmbeddingsPlots(
                train_alignment_transform=transform.transformations["alignment"],
                output_dir=self._output_dir,
            )
            plot_embeddings.plot_embeddings_evolution()
            logger.info(
                f"EmbeddingsPlots computation time: {time.time() - start_time:.2f} seconds"
            )

        ## Integration metrics

        if isinstance(train_dataset._ds_features[self.modality].get_array(), scipy.sparse._csr.csr_array):
            whole_dataset_preprocessed = pd.DataFrame(whole_dataset._ds_features[self.modality].get_array().toarray(),
                                                    index=whole_dataset._ds_features[self.modality].index,
                                                    columns=whole_dataset._ds_features[self.modality].columns)
            whole_dataset_integrated = pd.DataFrame(whole_dataset._ds_features[f"{self.modality}_aligned"].data,
                                                    index=train_dataset._ds_features[f"{self.modality}_aligned"].index,
                                                    columns=train_dataset._ds_features[f"{self.modality}_aligned"].columns)

        # scgraph metric
        start_time = time.time()
        scg = scgraph_metric(
            x_train_unaligned=whole_dataset_preprocessed,
            x_train=whole_dataset_integrated,
            train_labels=whole_dataset.labels_dataframes["celltype"],
        )
        self.metrics.update(scg)
        del whole_dataset_preprocessed, whole_dataset_integrated
        gc.collect()
        logger.info(
            f"scgraph_metric computation time: {time.time() - start_time:.2f} seconds"
        )

        # Spatial metrics
        try:
            if "spatial" in whole_dataset.features_dataframes:
                start_time = time.time()
                spatial_metrics = SpatialMetrics(
                    coordinates_test=whole_dataset.features_dataframes["spatial"],
                    labels_test=whole_dataset.labels_dataframes["celltype"]["dominantcelltype"],
                    aligned_features_test=whole_dataset._ds_features[f"{self.modality}_aligned"].data,
                    output_dir=self._output_dir,
                    degree=4,
                    rep_time=1000,
                    seed=42,
                    compute_metrics=self.compute_metrics,
                )
                spatial_metrics.run()
                self.metrics.update(spatial_metrics.metrics)
                logger.info(
                    f"SpatialMetrics computation time: {time.time() - start_time:.2f} seconds"
                )
        except Exception as e:
            logger.info(f"Error computing spatial metrics: {e}")
            import traceback
            logger.info(f"Error computing spatial metrics: {traceback.format_exc()}")

        # scIB metrics
        if self.compute_metrics_total:
            start_time = time.time()
            metrics_alignment = AlignmentMetrics(
                x_test_unaligned=whole_dataset._ds_features[self.modality].data,
                x_test=whole_dataset._ds_features[f"{self.modality}_aligned"].data,
                labels_test=whole_dataset.labels_dataframes["celltype"],
                output_dir=self._output_dir,
                distance_metric=self.distance_metric,
                compute_metrics=self.compute_metrics,
                experiment_name=getattr(self, "base_experiment_name", None),
            )
            self.metrics.update(metrics_alignment.metrics)
            del metrics_alignment
            logger.info(
                f"AlignmentMetrics computation time: {time.time() - start_time:.2f} seconds"
            )

        ## Compute metrics for downstream tasks

        fold_metrics = []
        for fold_idx, (train_indices, val_indices) in enumerate(zip(all_train_indices, all_validation_indices)):
            fold_metric = {}
            train_dataset = multidataset.MultiDatasetSplit(base_dataset=whole_dataset, indices=train_indices)
            validation_dataset = multidataset.MultiDatasetSplit(base_dataset=whole_dataset, indices=val_indices)

            ## Prediction (only if do_prediction is enabled)
            if transform.do_prediction:
                train_dataset.set_transform(transform.transformations["prediction"])
                train_dataset._ds_features[f"{self.modality}_predicted"] = dataset.Dataset(
                    train_dataset.get_x(f"{self.modality}_predicted", True)
                )

                validation_dataset.set_transform(transform.transformations["prediction"])
                validation_dataset._ds_features[f"{self.modality}_predicted"] = dataset.Dataset(
                    validation_dataset.get_x(f"{self.modality}_predicted", True)
                )

                labels_train = train_dataset.labels_dataframes["celltype"]
                labels_val = validation_dataset.labels_dataframes["celltype"]

                # Classification metrics
                prediction_transform = transform.transformations["prediction"]
                if hasattr(prediction_transform, 'do_classification') and prediction_transform.do_classification:
                    predictions_train = train_dataset._ds_features[f"{self.modality}_predicted"].data
                    predictions_test = validation_dataset._ds_features[f"{self.modality}_predicted"].data
                if hasattr(prediction_transform, 'do_deconvolution') and prediction_transform.do_deconvolution:
                    predictions_train = train_dataset._ds_features[f"{self.modality}_predicted"].data.idxmax(axis=1).to_frame()
                    predictions_test = validation_dataset._ds_features[f"{self.modality}_predicted"].data.idxmax(axis=1).to_frame()
                start_time = time.time()
                metrics_classification = ClassificationMetrics(
                    predictions_train=predictions_train,
                    labels_train=labels_train,
                    predictions_test=predictions_test,
                    labels_test=labels_val,
                    output_dir=self._output_dir,
                    compute_metrics=self.compute_metrics,
                )
                fold_metric.update(metrics_classification.metrics)
                logger.info(
                    f"ClassificationMetrics computation time: {time.time() - start_time:.2f} seconds"
                )

                # Confusion matrix
                if self.compute_metrics_total:
                    start_time = time.time()
                    confusion_matrices = ConfusionMatrix(
                        predictions_train=predictions_train,
                        labels_train=labels_train,
                        predictions_test=predictions_test,
                        labels_test=labels_val,
                        output_dir=self._output_dir,
                    )
                    confusion_matrices.save_confusion_matrix()
                    logger.info(
                        f"ConfusionMatrix computation time: {time.time() - start_time:.2f} seconds"
                    )

                # Deconvolution metrics
                if hasattr(prediction_transform, 'do_deconvolution') and prediction_transform.do_deconvolution:
                    start_time = time.time()
                    metrics_deconvolution = DeconvolutionMetrics(
                        predictions_train=train_dataset._ds_features[
                        f"{self.modality}_predicted"
                        ].data,
                        labels_train=train_dataset.features_dataframes["deconvolution_fractions"],
                        predictions_test=validation_dataset._ds_features[
                            f"{self.modality}_predicted"
                        ].data,
                        labels_test=validation_dataset.features_dataframes["deconvolution_fractions"],
                        output_dir=self._output_dir,
                        compute_metrics=self.compute_metrics,
                    )
                    metrics_deconvolution.run()
                    fold_metric.update(metrics_deconvolution.metrics)
                    logger.info(
                        f"DeconvolutionMetrics computation time: {time.time() - start_time:.2f} seconds"
                    )

            # Store fold metrics
            fold_metrics.append(fold_metric)

        # Aggregate metrics across folds
        if fold_metrics:
            # Calculate mean and std for each metric across folds
            all_metric_names = set()
            for fold_metric in fold_metrics:
                all_metric_names.update(fold_metric.keys())

            for metric_name in all_metric_names:
                values = [fold_metric.get(metric_name, 0) for fold_metric in fold_metrics]
                mean_value = np.mean(values)
                std_value = np.std(values)

                self.metrics[f"{metric_name}_mean"] = mean_value
                self.metrics[f"{metric_name}_std"] = std_value


        del whole_dataset, train_dataset, validation_dataset
        gc.collect()

        return self

    def save_aligned_space(
        self,
        x_train_unaligned,
        x_val_unaligned,
        x_train_aligned,
        x_val_aligned,
        labels_train,
        labels_val,
    ) -> None:
        """Save aligned space in output folder."""
        import gc

        import scipy.sparse

        def save_array(arr, filename):
            """Save array to CSV in a memory-efficient way."""
            df = None
            if scipy.sparse.issparse(arr):
                # Convert sparse array to DataFrame and save
                logger.info(f"Converting sparse array to dense for saving to {filename}")
                if hasattr(arr, 'columns') and hasattr(arr, 'index'):
                    df = pd.DataFrame(arr.toarray(), index=arr.index, columns=arr.columns)
                else:
                    df = pd.DataFrame(arr.toarray())
                df.to_csv(filename, compression='gzip')
            # For dense arrays/DataFrames, save directly
            elif hasattr(arr, 'to_csv'):
                arr.to_csv(filename, compression='gzip')
            else:
                df = pd.DataFrame(arr)
                df.to_csv(filename, compression='gzip')
            del df
            gc.collect()

        # Save all arrays with cleanup
        save_array(x_train_unaligned, self._output_dir / "unaligned_space_train.csv.gz")
        save_array(x_val_unaligned, self._output_dir / "unaligned_space_val.csv.gz")
        save_array(x_train_aligned, self._output_dir / "aligned_space_train.csv.gz")
        save_array(x_val_aligned, self._output_dir / "aligned_space_val.csv.gz")

        # Labels are typically small, so convert directly
        labels_df_train = None
        labels_df_val = None
        if hasattr(labels_train, 'to_csv'):
            labels_train.to_csv(self._output_dir / "labels_train.csv.gz", compression='gzip')
        else:
            labels_df_train = pd.DataFrame(labels_train)
            labels_df_train.to_csv(self._output_dir / "labels_train.csv.gz", compression='gzip')

        if hasattr(labels_val, 'to_csv'):
            labels_val.to_csv(self._output_dir / "labels_val.csv.gz", compression='gzip')
        else:
            labels_df_val = pd.DataFrame(labels_val)
            labels_df_val.to_csv(self._output_dir / "labels_val.csv.gz", compression='gzip')
        del labels_df_train
        del labels_df_val
        gc.collect()

        logger.info(f"Saved aligned space and labels to {self._output_dir}")

    def evaluate(
        self,
        train_dataset: multidataset.MultiDatasetSplit | None = None,
        val_dataset: multidataset.MultiDatasetSplit | None = None,
        fold_id: int | str | None = None,
    ) -> dict[str, float]:
        """Evaluate the alignment based on the saved parameters of the trainer instance.

        Parameters
        ----------
        train_dataset : multidataset.MultiDatasetSplit | None , None
            Unused
        val_dataset : multidataset.MultiDatasetSplit | None , None
            Unused
        fold_id : (int|str|None), None
            Unused

        Returns
        -------
        Dict[str, float]
            All metrics computed in AlignmentMetrics Class.
        """
        return self.metrics

    # """
    #     vst_transform = VSTTransform(use_design=False, fit_type="mean")
    #     if self.use_vst_transform:
    #         vst_transform.fit_array(X_train_unaligned, labels_train)
    #         X_train_unaligned[:] = vst_transform.transform_array(
    #             X_train_unaligned, labels_train
    #         )
    #         X_train_aligned[:] = vst_transform.transform_array(
    #             X_train_aligned, labels_train
    #         )
    #         vst_transform.fit_array(X_val_unaligned, labels_val)
    #         X_val_unaligned[:] = vst_transform.transform_array(
    #             X_val_unaligned, labels_val
    #         )
    #         X_val_aligned[:] = vst_transform.transform_array(X_val_aligned, labels_val)
    #     elif (X_train_unaligned % 1 == 0).all().all():
    #         # If unaligned data contains raw counts, normalize with VST transform
    #         vst_transform.fit_array(X_train_unaligned, labels_train)
    #         X_train_unaligned[:] = vst_transform.transform_array(
    #             X_train_unaligned, labels_train
    #         )
    #         vst_transform.fit_array(X_val_unaligned, labels_val)
    #         X_val_unaligned[:] = vst_transform.transform_array(
    #             X_val_unaligned, labels_val
    #         ) """
