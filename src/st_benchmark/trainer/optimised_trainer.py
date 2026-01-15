"""Base alignment trainer with metrics."""

# ruff: noqa: PLR0915

import gc
import os
import time
from pathlib import Path
from typing import Literal

import pandas as pd
import scipy
from loguru import logger
from st_benchmark.core.data import dataset, multidataset
from st_benchmark.core.base import base_trainer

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


class OptimisedTrainer(base_trainer.BaseTrainer):
    """Base alignment trainer class with metrics functions.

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

    def fit(
        self,
        train_dataset: multidataset.MultiDatasetSplit,
        val_dataset: multidataset.MultiDatasetSplit,
        fold_id: int | str,
    ) -> base_trainer.BaseTrainer:
        """Compute all metrics from AlignmentMetrics and ClassificationMetrics.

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

        labels_train = train_dataset.labels_dataframes["celltype"]
        labels_val = val_dataset.labels_dataframes["celltype"]

        ### Aligning the datasets

        ## Training
        train_transform = train_dataset.transform

        train_dataset.set_transform(train_transform.transformations["preprocessing"])
        train_dataset._ds_features[self.modality] = dataset.Dataset(
            train_dataset.get_x(self.modality, False)
        )

        train_dataset.set_transform(train_transform.transformations["alignment"])
        train_dataset._ds_features[f"{self.modality}_aligned"] = dataset.Dataset(
            train_dataset.get_x(f"{self.modality}_aligned", True)
        )

        train_dataset.set_transform(train_transform.transformations["prediction"])
        train_dataset._ds_features[f"{self.modality}_predicted"] = dataset.Dataset(
            train_dataset.get_x(f"{self.modality}_predicted", True)
        )

        ## Validation
        val_transform = val_dataset.transform

        val_dataset.set_transform(val_transform.transformations["preprocessing"])
        val_dataset._ds_features[self.modality] = dataset.Dataset(
            val_dataset.get_x(self.modality, False)
        )

        val_dataset.set_transform(val_transform.transformations["alignment"])
        val_dataset._ds_features[f"{self.modality}_aligned"] = dataset.Dataset(
            val_dataset.get_x(f"{self.modality}_aligned", True)
        )

        val_dataset.set_transform(val_transform.transformations["prediction"])
        val_dataset._ds_features[f"{self.modality}_predicted"] = dataset.Dataset(
            val_dataset.get_x(f"{self.modality}_predicted", True)
        )

        ### Compute metrics & save plots & perform downstream tasks

        self.metrics = {}

        if self._save_aligned_space:
            start_time = time.time()
            self.save_aligned_space(
                train_dataset._ds_features[self.modality].get_array(),
                val_dataset._ds_features[self.modality].get_array(),
                train_dataset._ds_features[f"{self.modality}_aligned"].get_array(),
                val_dataset._ds_features[f"{self.modality}_aligned"].get_array(),
                labels_train,
                labels_val,
            )
            logger.info(
                f"Saved aligned space and labels to {self._output_dir} in {time.time() - start_time:.2f} seconds"
            )

        if train_transform.transformations["alignment"].do_plot_losses:
            plot_losses(
                train_transform.transformations["alignment"].model.losses,
                self._output_dir,
                "train",
            )
            plot_losses(
                val_transform.transformations["alignment"].model.losses,
                self._output_dir,
                "val",
            )

        if isinstance(train_dataset._ds_features[self.modality].get_array(), scipy.sparse._csr.csr_array):
            train_dataset_preprocessed = pd.DataFrame(train_dataset._ds_features[self.modality].get_array().toarray(),
                                                    index=train_dataset._ds_features[self.modality].index,
                                                    columns=train_dataset._ds_features[self.modality].columns)
            train_dataset_integrated = pd.DataFrame(train_dataset._ds_features[f"{self.modality}_aligned"].data,
                                                    index=train_dataset._ds_features[f"{self.modality}_aligned"].index,
                                                    columns=train_dataset._ds_features[f"{self.modality}_aligned"].columns)
            val_dataset_preprocessed = pd.DataFrame(val_dataset._ds_features[self.modality].get_array().toarray(),
                                                    index=val_dataset._ds_features[self.modality].index,
                                                    columns=val_dataset._ds_features[self.modality].columns)
            val_dataset_integrated = pd.DataFrame(val_dataset._ds_features[f"{self.modality}_aligned"].data,
                                                    index=val_dataset._ds_features[f"{self.modality}_aligned"].index,
                                                    columns=val_dataset._ds_features[f"{self.modality}_aligned"].columns)
        else:
            train_dataset_preprocessed = train_dataset._ds_features[self.modality].get_array()
            val_dataset_preprocessed = val_dataset._ds_features[self.modality].get_array()
            train_dataset_integrated = train_dataset._ds_features[f"{self.modality}_aligned"].get_array()
            val_dataset_integrated = val_dataset._ds_features[f"{self.modality}_aligned"].get_array()

        start_time = time.time()
        scg = scgraph_metric(
            x_train_unaligned=train_dataset_preprocessed,
            x_train=train_dataset_integrated,
            train_labels=labels_train,
            x_val_unaligned=val_dataset_preprocessed,
            x_val=val_dataset_integrated,
            val_labels=labels_val,
        )
        self.metrics.update(scg)
        del train_dataset_preprocessed, val_dataset_preprocessed, train_dataset_integrated, val_dataset_integrated
        gc.collect()
        logger.info(
            f"scgraph_metric computation time: {time.time() - start_time:.2f} seconds"
        )

        # Check if prediction is classification
        prediction_transform = val_transform.transformations["prediction"]
        if hasattr(prediction_transform, 'do_classification') and prediction_transform.do_classification:
            predictions_train = train_dataset._ds_features[f"{self.modality}_predicted"].data
            predictions_test = val_dataset._ds_features[f"{self.modality}_predicted"].data
        if hasattr(prediction_transform, 'do_deconvolution') and prediction_transform.do_deconvolution:
            predictions_train = train_dataset._ds_features[f"{self.modality}_predicted"].data.idxmax(axis=1).to_frame()
            predictions_test = val_dataset._ds_features[f"{self.modality}_predicted"].data.idxmax(axis=1).to_frame()

        start_time = time.time()
        metrics_classification = ClassificationMetrics(
            predictions_train=predictions_train,
            labels_train=labels_train,
            predictions_test=predictions_test,
            labels_test=labels_val,
            output_dir=self._output_dir,
            compute_metrics=self.compute_metrics,
        )
        self.metrics.update(metrics_classification.metrics)
        logger.info(
            f"ClassificationMetrics computation time: {time.time() - start_time:.2f} seconds"
        )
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

        # Compute spatial metrics if spatial coordinates are available
        if "spatial" in train_dataset.features_dataframes and "spatial" in val_dataset.features_dataframes:
            start_time = time.time()
            spatial_metrics = SpatialMetrics(
                coordinates_test=val_dataset.features_dataframes["spatial"],
                labels_test=val_dataset.labels_dataframes["celltype"]["dominantcelltype"],
                aligned_features_test=val_dataset._ds_features[f"{self.modality}_aligned"].data,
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


        # Check if prediction is deconvolution
        if hasattr(prediction_transform, 'do_deconvolution') and prediction_transform.do_deconvolution:
            start_time = time.time()
            metrics_deconvolution = DeconvolutionMetrics(
                predictions_train=train_dataset._ds_features[
                    f"{self.modality}_predicted"
                ].data,
                labels_train=train_dataset.features_dataframes["deconvolution_fractions"],
                predictions_test=val_dataset._ds_features[
                    f"{self.modality}_predicted"
                ].data,
                labels_test=val_dataset.features_dataframes["deconvolution_fractions"],
                output_dir=self._output_dir,
                compute_metrics=self.compute_metrics,
            )
            metrics_deconvolution.run()
            self.metrics.update(metrics_deconvolution.metrics)
            logger.info(
                f"DeconvolutionMetrics computation time: {time.time() - start_time:.2f} seconds"
            )

        try:
            learnable_embeddings = train_transform.transformations[
                "alignment"
            ].model.module.learnable_batch_embeddings
        except AttributeError:
            learnable_embeddings = False

        if learnable_embeddings:
            start_time = time.time()
            plot_embeddings = EmbeddingsPlots(
                train_alignment_transform=train_transform.transformations["alignment"],
                output_dir=self._output_dir,
            )
            plot_embeddings.plot_embeddings_evolution()
            logger.info(
                f"EmbeddingsPlots computation time: {time.time() - start_time:.2f} seconds"
            )

        if self.plot_alignment:
            start_time = time.time()
            plot_alignment = AlignmentPlots(
                x_train=train_dataset._ds_features[f"{self.modality}_aligned"].get_array(),
                labels_train=labels_train,
                x_test=val_dataset._ds_features[f"{self.modality}_aligned"].get_array(),
                labels_test=labels_val,
                output_dir=self._output_dir,
                distance_metric=self.distance_metric,
            )
            plot_alignment.plot_aligned_embedding()
            logger.info(
                f"AlignmentPlots computation time: {time.time() - start_time:.2f} seconds"
            )

        if self.compute_metrics_total:
            start_time = time.time()
            metrics_alignment = AlignmentMetrics(
                x_test_unaligned=val_dataset._ds_features[self.modality].data,
                x_test=val_dataset._ds_features[f"{self.modality}_aligned"].data,
                labels_test=labels_val,
                output_dir=self._output_dir,
                distance_metric=self.distance_metric,
                x_train_unaligned=train_dataset._ds_features[self.modality].data,
                x_train=train_dataset._ds_features[f"{self.modality}_aligned"].data,
                labels_train=labels_train,
                compute_metrics=self.compute_metrics,
                experiment_name=getattr(self, "base_experiment_name", None),
            )
            self.metrics.update(metrics_alignment.metrics)
            logger.info(
                f"AlignmentMetrics computation time: {time.time() - start_time:.2f} seconds"
            )

            del metrics_alignment
            gc.collect()

        del train_dataset, val_dataset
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
            """Save array in a memory-efficient way, preserving sparsity."""
            if scipy.sparse.issparse(arr):
                # Save sparse matrix directly using scipy's efficient formats
                logger.info(f"Saving sparse array directly to {filename}")
                if filename.suffix == '.npz':
                    # Use scipy's native sparse format (most efficient)
                    scipy.sparse.save_npz(filename, arr)
                else:
                    # Convert to COO format and save as CSV with coordinates
                    coo = arr.tocoo()
                    df = pd.DataFrame({
                        'row': coo.row,
                        'col': coo.col,
                        'data': coo.data
                    })
                    df.to_csv(filename, compression='gzip', index=False)
            # For dense arrays/DataFrames, save directly
            elif hasattr(arr, 'to_csv'):
                arr.to_csv(filename, compression='gzip')
            else:
                df = pd.DataFrame(arr)
                df.to_csv(filename, compression='gzip')
            gc.collect()

        # Save all arrays with cleanup
        save_array(x_train_unaligned, self._output_dir / "unaligned_space_train.npz")
        save_array(x_val_unaligned, self._output_dir / "unaligned_space_val.npz")
        save_array(x_train_aligned, self._output_dir / "aligned_space_train.npz")
        save_array(x_val_aligned, self._output_dir / "aligned_space_val.npz")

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
