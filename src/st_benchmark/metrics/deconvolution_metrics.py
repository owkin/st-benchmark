from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats


class DeconvolutionMetrics:
    def __init__(self,
                 predictions_train: pd.DataFrame,
                 labels_train: pd.DataFrame,
                 predictions_test: pd.DataFrame,
                 labels_test: pd.DataFrame,
                 output_dir: Path,
                 compute_metrics: (bool | str),
                 ):
        self.predictions_train = predictions_train
        self.labels_train = labels_train
        self.predictions_test = predictions_test
        self.labels_test = labels_test
        self.output_dir = output_dir
        self.compute_metrics = compute_metrics
        self.metrics = {}

    def compute_per_sample_metrics(self):
        """Compute RMSE and Pearson correlation for each sample"""
        # Per-sample RMSE
        train_rmse_per_sample = np.sqrt(np.mean((self.predictions_train.values - self.labels_train.values) ** 2, axis=1))
        test_rmse_per_sample = np.sqrt(np.mean((self.predictions_test.values - self.labels_test.values) ** 2, axis=1))

        # Per-sample pearson correlation (compute correlation between prediction and label vectors for each sample)
        train_pearson_per_sample = []
        test_pearson_per_sample = []

        for i in range(len(self.predictions_train)):
            try:
                corr = scipy.stats.pearsonr(self.predictions_train.iloc[i], self.labels_train.iloc[i])[0]
                train_pearson_per_sample.append(corr)
            except:
                train_pearson_per_sample.append(np.nan)

        for i in range(len(self.predictions_test)):
            try:
                corr = scipy.stats.pearsonr(self.predictions_test.iloc[i], self.labels_test.iloc[i])[0]
                test_pearson_per_sample.append(corr)
            except:
                test_pearson_per_sample.append(np.nan)

        return {
            'train_rmse_per_sample': train_rmse_per_sample,
            'test_rmse_per_sample': test_rmse_per_sample,
            'train_pearson_per_sample': train_pearson_per_sample,
            'test_pearson_per_sample': test_pearson_per_sample
        }

    def compute_percentiles(self, per_sample_metrics):
        """Compute boxplot statistics for all metrics using matplotlib's boxplot_stats"""
        from matplotlib.cbook import boxplot_stats

        metrics_boxplot_stats = {}

        for metric_name, values in per_sample_metrics.items():
            # Remove NaN values
            clean_values = [v for v in values if not np.isnan(v)]
            if clean_values:
                # Get comprehensive boxplot statistics
                stats = boxplot_stats(clean_values)[0]

                # Store all boxplot statistics
                metrics_boxplot_stats[f"{metric_name}_whislo"] = stats['whislo']  # Lower whisker
                metrics_boxplot_stats[f"{metric_name}_q1"] = stats['q1']         # 25th percentile
                metrics_boxplot_stats[f"{metric_name}_med"] = stats['med']       # Median (50th percentile)
                metrics_boxplot_stats[f"{metric_name}_q3"] = stats['q3']         # 75th percentile
                metrics_boxplot_stats[f"{metric_name}_whishi"] = stats['whishi'] # Upper whisker
                metrics_boxplot_stats[f"{metric_name}_mean"] = stats['mean']     # Mean



            else:
                # If all values are NaN, set all statistics to NaN
                for stat_name in ['whislo', 'q1', 'med', 'q3', 'whishi', 'mean']:
                    metrics_boxplot_stats[f"{metric_name}_{stat_name}"] = np.nan

        return metrics_boxplot_stats

    def run(self):
        """Run deconvolution metrics computation"""
        if self.compute_metrics:
            # Compute per-sample metrics
            per_sample_metrics = self.compute_per_sample_metrics()

            # Compute percentiles
            self.metrics = self.compute_percentiles(per_sample_metrics)

            # Save per-sample data for potential analysis

            # Save percentiles to file
            percentiles_df = pd.DataFrame([self.metrics]).T
            percentiles_df.to_csv(self.output_dir / 'deconvolution_metrics_percentiles.csv')

        return self.metrics

