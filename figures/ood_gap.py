#!/usr/bin/env python3
"""
OOD Gap Analysis Script

This script compares the performance of integration methods between OOD (in-distribution) 
and no-validation (out-of-distribution) scenarios to evaluate method robustness.

Usage:
    python ood_gap.py --ood_folder /path/to/ood/results --no_val_folder /path/to/no_validation/results --output_dir /path/to/output

The script will:
1. Load metrics from both folders
2. Compare corresponding methods (scgraph, spatial, scib metrics)
3. Calculate the "OOD gap" - performance drop from OOD to no-validation
4. Generate comprehensive comparison plots and tables

Important Notes:
- For regression metrics (Pearson correlation, RMSE), this script uses MEDIAN instead of MEAN
  for robustness. The median is less sensitive to outliers and provides a better measure of
  typical performance across samples, especially when distributions are skewed or contain
  extreme values (as evidenced by wide boxplot distributions).
"""

import argparse
import json
import warnings
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from matplotlib.container import BarContainer
from scipy import sparse
from scipy.stats import wilcoxon


# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")


class OODGapAnalyzer:
    """Analyzer for comparing OOD vs no-validation performance."""

    def __init__(self, ood_folder: Path, no_val_folder: Path, output_dir: Path):
        self.ood_folder = Path(ood_folder)
        self.no_val_folder = Path(no_val_folder)
        self.output_dir = Path(output_dir)

        # Create output directories (same structure as compare_metrics.py)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        Path(f"{self.output_dir}/images").mkdir(parents=True, exist_ok=True)
        Path(f"{self.output_dir}/images/headline").mkdir(parents=True, exist_ok=True)
        Path(f"{self.output_dir}/images/category").mkdir(parents=True, exist_ok=True)
        Path(f"{self.output_dir}/latex").mkdir(parents=True, exist_ok=True)

        # Define metric categories (only metrics computed directly on latent embeddings)
        # Same ordering as compare_metrics.py and run_comparison.py
        self.metric_categories = {
            'headline_figures': [
                # Aggregated metrics (same as run_comparison.py)
                'test_scib_Batch correction',
                'test_scib_Bio conservation',
                'Spatial Conservation'
            ],
            'scib_metrics': [
                # Individual scIB metrics for detailed analysis
                'test_scib_Batch correction',
                'test_scib_Bio conservation',
                'test_scib_Graph connectivity',
                'test_scib_iLISI',
                'test_scib_cLISI',
                'test_scib_KBET',
                'test_scib_Silhouette batch',
                'test_scib_Silhouette label',
                'test_scib_Isolated labels',
                'test_scib_KMeans NMI',
                'test_scib_PCR comparison'
            ],
            'spatial_metrics': [
                'asw_score',
                'chaos_score',
                'morans_i',
                'pas_score',
                # 'spatial_coherence_score'
            ],
            'classification_metrics': [
                'test_cla_bal_acc',  # Only balanced accuracy for dominant cell type (mean calculated across folds)
                'test_cla_f1_weight'
            ],
            'regression_metrics': [
                'test_pearson_per_sample_med',  # Use median instead of mean for robustness (mean calculated across folds)
                'test_rmse_per_sample_med'       # Use median instead of mean for robustness
            ]
        }

        # Method ordering (same as compare_metrics.py)
        self.preferred_method_order = ['PCA', 'FASTMNN', 'HARMONY', 'COMBAT', 'STAGATE', 'SPIRAL', 'SEDR', 'SYSVI', 'SCVI', 'SCVIVA', 'PRECAST']
        
        # Method categories for aggregated analysis
        self.method_categories = {
            'Linear': ['COMBAT', 'HARMONY', 'FASTMNN', 'PCA'],
            'Graph': ['SEDR', 'STAGATE', 'SPIRAL'],
            'Probabilistic': ['SCVI', 'SCVIVA', 'SYSVI', 'PRECAST']
        }

        # Results storage
        self.ood_results = {}
        self.no_val_results = {}
        self.comparison_results = {}

    def load_metrics_from_folder(self, folder: Path) -> Dict[str, Dict[str, float]]:
        """Load metrics from a results folder."""
        results = {}

        if not folder.exists():
            logger.error(f"Folder {folder} does not exist")
            return results

        # Look for method subdirectories (exclude mlflow and other non-method directories)
        for method_dir in folder.iterdir():
            if not method_dir.is_dir():
                continue

            # Skip non-method directories
            if method_dir.name in ['mlflow', 'logs', 'cache', '__pycache__']:
                continue

            method_name = method_dir.name
            results[method_name] = {}

            # Look for metrics files (JSON and CSV)
            metrics_files = (list(method_dir.glob("*metrics*.json")) +
                           list(method_dir.glob("*results*.json")) +
                           list(method_dir.glob("*metrics*.csv")))

            if not metrics_files:
                logger.warning(f"No metrics files found in {method_dir}")
                continue

            # Load metrics from the first found file
            metrics_file = metrics_files[0]
            try:
                if metrics_file.suffix == '.csv':
                    # Load CSV metrics file
                    df = pd.read_csv(metrics_file, index_col=0)
                    metrics_data = self._process_csv_metrics(df)
                else:
                    # Load JSON metrics file
                    with open(metrics_file, 'r') as f:
                        metrics_data = json.load(f)

                # Extract metrics based on our categories
                for category, metric_names in self.metric_categories.items():
                    for metric in metric_names:
                        if metric in metrics_data:
                            # Handle both dict (from CSV with mean/std) and float (from JSON)
                            value = metrics_data[metric]
                            if isinstance(value, dict):
                                results[method_name][metric] = value['mean']
                                results[method_name][f"{metric}_std"] = value.get('std', 0.0)
                            else:
                                results[method_name][metric] = float(value)
                                results[method_name][f"{metric}_std"] = 0.0
                        else:
                            # Try alternative naming
                            alt_names = [
                                f"{category}_{metric}",
                                f"{metric}_{category}",
                                metric.replace('/', '_'),
                                metric.replace('_', '-')
                            ]
                            found = False
                            for alt_name in alt_names:
                                if alt_name in metrics_data:
                                    value = metrics_data[alt_name]
                                    if isinstance(value, dict):
                                        results[method_name][metric] = value['mean']
                                        results[method_name][f"{metric}_std"] = value.get('std', 0.0)
                                    else:
                                        results[method_name][metric] = float(value)
                                        results[method_name][f"{metric}_std"] = 0.0
                                    found = True
                                    break
                            if not found:
                                results[method_name][metric] = np.nan
                                results[method_name][f"{metric}_std"] = np.nan

            except Exception as e:
                logger.error(f"Error loading metrics from {metrics_file}: {e}")
                continue

        return results

    def _process_csv_metrics(self, df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Process CSV metrics file to extract mean and std values for each metric."""
        metrics_data = {}

        # Group by metric and calculate mean and std across folds
        for metric in df['metric'].unique():
            metric_data = df[df['metric'] == metric]['value']
            # Handle NaN values
            metric_data = metric_data.dropna()
            if len(metric_data) > 0:
                metrics_data[metric] = {
                    'mean': float(metric_data.mean()),
                    'std': float(metric_data.std()) if len(metric_data) > 1 else 0.0
                }
            else:
                metrics_data[metric] = {'mean': float('nan'), 'std': float('nan')}

        # Calculate aggregated metrics from individual metrics
        metrics_data = self._calculate_spatial_conservation(metrics_data)
        metrics_data = self._calculate_batch_correction(metrics_data)
        metrics_data = self._calculate_bio_conservation(metrics_data)
        metrics_data = self._calculate_scib_total(metrics_data)
        
        return metrics_data
    
    def _calculate_spatial_conservation(self, metrics_data: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """
        Calculate Spatial Conservation score by aggregating spatial metrics.
        Uses the same logic as compare_metrics.py with fixed domain ranges.
        """
        # Define spatial metrics and their optimization direction
        spatial_metrics = {
            'asw_score': 'higher',           # Higher is better
            'morans_i': 'higher',            # Higher is better
            'pas_score': 'lower',            # Lower is better
        }
        
        # Fixed domain ranges (same as compare_metrics.py)
        fixed_ranges = {
            'asw_score': {'min': -1.0, 'max': 1.0},
            'morans_i': {'min': -1.0, 'max': 1.0},
            'pas_score': {'min': 0.0, 'max': 1.0},
        }
        
        scaled_scores = []
        scaled_stds = []
        
        for metric, direction in spatial_metrics.items():
            if metric in metrics_data and not pd.isna(metrics_data[metric]['mean']):
                value = metrics_data[metric]['mean']
                std = metrics_data[metric].get('std', 0.0)
                
                # Min-max scale to [0, 1] using fixed range
                if metric in fixed_ranges:
                    min_val = fixed_ranges[metric]['min']
                    max_val = fixed_ranges[metric]['max']
                    
                    if max_val != min_val:
                        scaled_value = (value - min_val) / (max_val - min_val)
                        # Scale the std proportionally
                        scaled_std = std / (max_val - min_val)
                    else:
                        scaled_value = 0.5
                        scaled_std = 0.0
                    
                    # Invert for metrics where lower is better (std remains the same)
                    if direction == 'lower':
                        scaled_value = 1 - scaled_value
                    
                    scaled_scores.append(scaled_value)
                    scaled_stds.append(scaled_std)
        
        # Calculate average of scaled scores with proper error propagation
        if scaled_scores:
            spatial_conservation_mean = np.mean(scaled_scores)
            # Error propagation: std(mean) = sqrt(sum(std_i^2)) / n
            if scaled_stds:
                variance_sum = sum(s**2 for s in scaled_stds)
                spatial_conservation_std = np.sqrt(variance_sum) / len(scaled_scores)
            else:
                spatial_conservation_std = 0.0
            metrics_data['Spatial Conservation'] = {
                'mean': spatial_conservation_mean,
                'std': spatial_conservation_std
            }
        
        return metrics_data
    
    def _calculate_batch_correction(self, metrics_data: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """
        Calculate Batch Correction score by aggregating batch correction metrics.
        Uses the same logic as compare_metrics.py with fixed domain ranges.
        """
        # Define batch correction metrics (same as compare_metrics.py)
        batch_metrics = {
            'test_scib_Graph connectivity': 'higher',
            'test_scib_iLISI': 'higher',
            'test_scib_KBET': 'higher',
            'test_scib_PCR comparison': 'higher',
            'test_scib_Silhouette batch': 'higher'
        }
        
        # All scIB metrics are normalized to [0, 1]
        fixed_ranges = {metric: {'min': 0.0, 'max': 1.0} for metric in batch_metrics.keys()}
        
        scaled_scores = []
        scaled_stds = []
        
        for metric, direction in batch_metrics.items():
            if metric in metrics_data and not pd.isna(metrics_data[metric]['mean']):
                value = metrics_data[metric]['mean']
                std = metrics_data[metric].get('std', 0.0)
                
                # Min-max scale to [0, 1]
                if metric in fixed_ranges:
                    min_val = fixed_ranges[metric]['min']
                    max_val = fixed_ranges[metric]['max']
                    
                    if max_val != min_val:
                        scaled_value = (value - min_val) / (max_val - min_val)
                        scaled_std = std / (max_val - min_val)
                    else:
                        scaled_value = 0.5
                        scaled_std = 0.0
                    
                    # Invert for metrics where lower is better (none for batch correction)
                    if direction == 'lower':
                        scaled_value = 1 - scaled_value
                    
                    scaled_scores.append(scaled_value)
                    scaled_stds.append(scaled_std)
        
        # Calculate average of scaled scores with proper error propagation
        if scaled_scores:
            batch_correction_mean = np.mean(scaled_scores)
            if scaled_stds:
                variance_sum = sum(s**2 for s in scaled_stds)
                batch_correction_std = np.sqrt(variance_sum) / len(scaled_scores)
            else:
                batch_correction_std = 0.0
            metrics_data['test_scib_Batch correction'] = {
                'mean': batch_correction_mean,
                'std': batch_correction_std
            }
        
        return metrics_data
    
    def _calculate_bio_conservation(self, metrics_data: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """
        Calculate Bio Conservation score by aggregating bio conservation metrics.
        Uses the same logic as compare_metrics.py with fixed domain ranges.
        """
        # Define bio conservation metrics (same as compare_metrics.py)
        bio_metrics = {
            'test_scib_cLISI': 'higher',
            'test_scib_Isolated labels': 'higher',
            'test_scib_KMeans NMI': 'higher',
            'test_scib_Silhouette label': 'higher'
        }
        
        # All scIB metrics are normalized to [0, 1]
        fixed_ranges = {metric: {'min': 0.0, 'max': 1.0} for metric in bio_metrics.keys()}
        
        scaled_scores = []
        scaled_stds = []
        
        for metric, direction in bio_metrics.items():
            if metric in metrics_data and not pd.isna(metrics_data[metric]['mean']):
                value = metrics_data[metric]['mean']
                std = metrics_data[metric].get('std', 0.0)
                
                # Min-max scale to [0, 1]
                if metric in fixed_ranges:
                    min_val = fixed_ranges[metric]['min']
                    max_val = fixed_ranges[metric]['max']
                    
                    if max_val != min_val:
                        scaled_value = (value - min_val) / (max_val - min_val)
                        scaled_std = std / (max_val - min_val)
                    else:
                        scaled_value = 0.5
                        scaled_std = 0.0
                    
                    # Invert for metrics where lower is better (none for bio conservation)
                    if direction == 'lower':
                        scaled_value = 1 - scaled_value
                    
                    scaled_scores.append(scaled_value)
                    scaled_stds.append(scaled_std)
        
        # Calculate average of scaled scores with proper error propagation
        if scaled_scores:
            bio_conservation_mean = np.mean(scaled_scores)
            if scaled_stds:
                variance_sum = sum(s**2 for s in scaled_stds)
                bio_conservation_std = np.sqrt(variance_sum) / len(scaled_scores)
            else:
                bio_conservation_std = 0.0
            metrics_data['test_scib_Bio conservation'] = {
                'mean': bio_conservation_mean,
                'std': bio_conservation_std
            }
        
        return metrics_data
    
    def _calculate_scib_total(self, metrics_data: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
        """
        Calculate total scIB score as the average of batch correction and bio conservation.
        """
        batch_correction = metrics_data.get('test_scib_Batch correction')
        bio_conservation = metrics_data.get('test_scib_Bio conservation')
        
        scores = []
        stds = []
        if batch_correction is not None and not pd.isna(batch_correction['mean']):
            scores.append(batch_correction['mean'])
            stds.append(batch_correction.get('std', 0.0))
        if bio_conservation is not None and not pd.isna(bio_conservation['mean']):
            scores.append(bio_conservation['mean'])
            stds.append(bio_conservation.get('std', 0.0))
        
        if scores:
            scib_total_mean = np.mean(scores)
            if stds:
                variance_sum = sum(s**2 for s in stds)
                scib_total_std = np.sqrt(variance_sum) / len(scores)
            else:
                scib_total_std = 0.0
            metrics_data['test_scib_Total'] = {
                'mean': scib_total_mean,
                'std': scib_total_std
            }
        
        return metrics_data

    def load_data_metrics(self, folder: Path) -> Dict[str, Dict[str, float]]:
        """Load metrics from data files (CSV/NPZ) if JSON not available."""
        results = {}

        for method_dir in folder.iterdir():
            if not method_dir.is_dir():
                continue

            # Skip non-method directories
            if method_dir.name in ['mlflow', 'logs', 'cache', '__pycache__']:
                continue

            method_name = method_dir.name
            results[method_name] = {}

            # Look for aligned space files
            aligned_files = list(method_dir.glob("*aligned*.npz")) + list(method_dir.glob("*aligned*.csv*"))
            unaligned_files = list(method_dir.glob("*unaligned*.npz")) + list(method_dir.glob("*unaligned*.csv*"))
            label_files = list(method_dir.glob("*labels*.csv*"))

            if not (aligned_files and unaligned_files and label_files):
                logger.warning(f"Incomplete data files in {method_dir}")
                continue

            try:
                # Load data
                aligned_data = self._load_array_file(aligned_files[0])
                unaligned_data = self._load_array_file(unaligned_files[0])
                labels = pd.read_csv(label_files[0], index_col=0)

                # Compute basic metrics
                results[method_name] = self._compute_basic_metrics(
                    aligned_data, unaligned_data, labels
                )

            except Exception as e:
                logger.error(f"Error loading data from {method_dir}: {e}")
                continue

        return results

    def _load_array_file(self, file_path: Path):
        """Load array from various file formats."""
        if file_path.suffix == '.npz':
            return sparse.load_npz(file_path)
        elif file_path.suffix in ['.csv', '.gz']:
            return pd.read_csv(file_path, index_col=0)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

    def _compute_basic_metrics(self, aligned_data, unaligned_data, labels) -> Dict[str, float]:
        """Compute basic metrics from data."""
        metrics = {}

        try:
            # Convert to dense if sparse
            if sparse.issparse(aligned_data):
                aligned_dense = aligned_data.toarray()
            else:
                aligned_dense = aligned_data.values if hasattr(aligned_data, 'values') else aligned_data

            if sparse.issparse(unaligned_data):
                unaligned_dense = unaligned_data.toarray()
            else:
                unaligned_dense = unaligned_data.values if hasattr(unaligned_data, 'values') else unaligned_data

            # Basic statistics
            metrics['aligned_mean'] = np.mean(aligned_dense)
            metrics['aligned_std'] = np.std(aligned_dense)
            metrics['unaligned_mean'] = np.mean(unaligned_dense)
            metrics['unaligned_std'] = np.std(unaligned_dense)

            # Sparsity
            if sparse.issparse(aligned_data):
                metrics['aligned_sparsity'] = 1 - aligned_data.nnz / (aligned_data.shape[0] * aligned_data.shape[1])
            if sparse.issparse(unaligned_data):
                metrics['unaligned_sparsity'] = 1 - unaligned_data.nnz / (unaligned_data.shape[0] * unaligned_data.shape[1])

            # Dimensionality
            metrics['aligned_dim'] = aligned_dense.shape[1]
            metrics['unaligned_dim'] = unaligned_dense.shape[1]

        except Exception as e:
            logger.warning(f"Error computing basic metrics: {e}")

        return metrics

    def compare_methods(self) -> pd.DataFrame:
        """Compare methods between OOD and no-validation scenarios."""
        # Load results
        logger.info("Loading OOD results...")
        self.ood_results = self.load_metrics_from_folder(self.ood_folder)
        if not self.ood_results:
            logger.info("No JSON metrics found, trying to load from data files...")
            self.ood_results = self.load_data_metrics(self.ood_folder)

        logger.info("Loading no-validation results...")
        self.no_val_results = self.load_metrics_from_folder(self.no_val_folder)
        if not self.no_val_results:
            logger.info("No JSON metrics found, trying to load from data files...")
            self.no_val_results = self.load_data_metrics(self.no_val_folder)

        # Find common methods with normalized names
        # Normalize method names by removing _ood suffix and other variations
        def normalize_method_name(name):
            # Remove _ood suffix if present
            if name.endswith('_ood_Glioblastoma'):
                return name.replace('_ood_Glioblastoma', '_Glioblastoma')
            return name

        # Create normalized mapping
        ood_normalized = {normalize_method_name(k): k for k in self.ood_results.keys()}
        no_val_normalized = {normalize_method_name(k): k for k in self.no_val_results.keys()}

        # Find common normalized methods
        common_normalized = set(ood_normalized.keys()) & set(no_val_normalized.keys())
        logger.info(f"Found {len(common_normalized)} common methods: {list(common_normalized)}")

        if not common_normalized:
            logger.error("No common methods found between OOD and no-validation folders")
            return pd.DataFrame()

        # Compare metrics
        comparison_data = []

        for norm_method in common_normalized:
            ood_original = ood_normalized[norm_method]
            no_val_original = no_val_normalized[norm_method]

            ood_metrics = self.ood_results[ood_original]
            no_val_metrics = self.no_val_results[no_val_original]

            # Find common metrics
            common_metrics = set(ood_metrics.keys()) & set(no_val_metrics.keys())

            for metric in common_metrics:
                # Skip std metrics (they will be processed with their corresponding mean metrics)
                if metric.endswith('_std'):
                    continue
                    
                ood_val = ood_metrics[metric]
                no_val_val = no_val_metrics[metric]

                # Skip if either value is NaN
                if pd.isna(ood_val) or pd.isna(no_val_val):
                    continue

                # Get standard deviations (default to 0 if not available)
                ood_std = ood_metrics.get(f"{metric}_std", 0.0)
                no_val_std = no_val_metrics.get(f"{metric}_std", 0.0)
                
                # Replace NaN std with 0
                if pd.isna(ood_std):
                    ood_std = 0.0
                if pd.isna(no_val_std):
                    no_val_std = 0.0

                # Calculate OOD gap (performance drop)
                if metric in ['NMI_cluster/label', 'ARI_cluster/label', 'ASW_label', 'ASW_label/batch',
                             'iLISI', 'cLISI', 'graph_conn', 'kBET', 'test_cla_bal_acc', 
                             'test_cla_f1_weight', 'test_pearson_per_sample_mean', 
                             'test_pearson_per_sample_med', 'test_scib_Total',
                             'test_scib_Batch correction', 'test_scib_Bio conservation',
                             'test_scib_Graph connectivity', 'test_scib_iLISI', 'test_scib_cLISI',
                             'test_scib_KBET', 'test_scib_Silhouette batch', 'test_scib_Silhouette label',
                             'test_scib_Isolated labels', 'test_scib_KMeans NMI', 'test_scib_PCR comparison',
                             'Spatial Conservation', 'asw_score', 'morans_i', 'scGraph']:
                    # Higher is better - gap is negative if performance drops
                    gap = no_val_val - ood_val
                elif metric in ['test_rmse_per_sample_mean', 'test_rmse_per_sample_med']:
                    # Lower is better for RMSE - gap is positive if performance drops
                    gap = no_val_val - ood_val
                else:
                    # For other metrics, assume lower is better
                    gap = ood_val - no_val_val

                # Error propagation for gap: std(A-B) = sqrt(std_A^2 + std_B^2)
                gap_std = np.sqrt(ood_std**2 + no_val_std**2)

                comparison_data.append({
                    'method': norm_method,  # Use normalized method name
                    'metric': metric,
                    'ood_value': ood_val,
                    'ood_std': ood_std,
                    'no_val_value': no_val_val,
                    'no_val_std': no_val_std,
                    'ood_gap': gap,
                    'ood_gap_std': gap_std,
                    'relative_gap': gap / abs(ood_val) if ood_val != 0 else np.nan
                })

        self.comparison_results = pd.DataFrame(comparison_data)
        return self.comparison_results

    def generate_summary_table(self) -> pd.DataFrame:
        """Generate summary table of OOD gaps by method."""
        if self.comparison_results.empty:
            return pd.DataFrame()

        summary = self.comparison_results.groupby('method').agg({
            'ood_gap': ['mean', 'std', 'count'],
            'relative_gap': ['mean', 'std']
        }).round(4)

        # Flatten column names
        summary.columns = ['_'.join(col).strip() for col in summary.columns]
        summary = summary.reset_index()

        # Sort by preferred method order, then by mean OOD gap (worst to best)
        method_order = self._order_methods(list(summary['method'].unique()))
        summary['method_order'] = summary['method'].map({method: i for i, method in enumerate(method_order)})
        summary = summary.sort_values(['method_order', 'ood_gap_mean'], ascending=[True, False])
        summary = summary.drop('method_order', axis=1)

        return summary


    def plot_method_comparison(self):
        """Create bar plots comparing methods by metric category (same style as compare_metrics.py)."""
        if self.comparison_results.empty:
            logger.warning("No comparison results to plot")
            return

        # Get method names and create method name mapping (same as compare_metrics.py)
        method_names = self._order_methods(list(self.comparison_results['method'].unique()))
        method_name_mapping = self._get_method_name_mapping()

        # Create plots for each metric category
        for category, metrics in self.metric_categories.items():
            category_data = self.comparison_results[
                self.comparison_results['metric'].isin(metrics)
            ]

            if category_data.empty:
                logger.warning(f"No {category} metrics found for plotting")
                continue

            # Prepare data for plotting
            plot_data = []
            for _, row in category_data.iterrows():
                method_name = row['method']
                # Extract the method name from the integration_ prefix
                if method_name.startswith('integration_'):
                    method_key = method_name.replace('integration_', '').split('_')[0].upper()
                else:
                    method_key = method_name.upper()

                display_name = method_name_mapping.get(method_key, method_key)
                
                if category in ['classification_metrics', 'regression_metrics']:
                    # For downstream tasks, include both OOD and IID values
                    plot_data.append({
                        'metric': row['metric'],
                        'method': display_name,
                        'method_key': method_key,  # Preserve for ordering
                        'ood_value': row['ood_value'],
                        'ood_std': row.get('ood_std', 0.0),
                        'no_val_value': row['no_val_value'],
                        'no_val_std': row.get('no_val_std', 0.0),
                        'ood_gap': row['ood_gap'],
                        'ood_gap_std': row.get('ood_gap_std', 0.0)
                    })
                else:
                    # For other metrics, use gap values
                    plot_data.append({
                        'metric': row['metric'],
                        'method': display_name,
                        'method_key': method_key,  # Preserve for ordering
                        'value': row['ood_gap'],
                        'std': row.get('ood_gap_std', 0.0)
                    })

            if not plot_data:
                logger.warning(f"No valid data for {category}")
                continue

            plot_df = pd.DataFrame(plot_data)

            # Clean metric names for better readability (same as compare_metrics.py)
            plot_df['metric_clean'] = plot_df['metric'].apply(self._clean_metric_name)

            # Create appropriate plot based on category
            if category == 'spatial_metrics':
                # Create spatial metrics plot with separate subplot for spatial coherence score
                self._create_spatial_metrics_plot(plot_df, category.replace("_", " ").title(), "OOD Gap")
            elif category in ['classification_metrics', 'regression_metrics']:
                # Create side-by-side OOD vs IID comparison for downstream tasks
                self._create_downstream_task_comparison(plot_df, category.replace("_", " ").title())
            else:
                # Create regular bar plot (same style as compare_metrics.py)
                self._create_bar_plot(plot_df, category.replace("_", " ").title(), "OOD Gap")

            logger.info(f"{category} comparison plot saved")

    def statistical_analysis(self) -> pd.DataFrame:
        """Perform statistical analysis of OOD gaps."""
        if self.comparison_results.empty:
            return pd.DataFrame()

        stats_results = []

        for method in self.comparison_results['method'].unique():
            method_data = self.comparison_results[
                self.comparison_results['method'] == method
            ]['ood_gap'].dropna()

            if len(method_data) < 2:
                continue

            # Wilcoxon signed-rank test (testing if gap is significantly different from 0)
            try:
                statistic, p_value = wilcoxon(method_data, alternative='two-sided')
                stats_results.append({
                    'method': method,
                    'n_metrics': len(method_data),
                    'mean_gap': method_data.mean(),
                    'std_gap': method_data.std(),
                    'median_gap': method_data.median(),
                    'wilcoxon_statistic': statistic,
                    'wilcoxon_p_value': p_value,
                    'significant': p_value < 0.05
                })
            except Exception as e:
                logger.warning(f"Statistical test failed for {method}: {e}")
                continue

        stats_df = pd.DataFrame(stats_results)

        # Sort by preferred method order
        if not stats_df.empty:
            method_order = self._order_methods(list(stats_df['method'].unique()))
            stats_df['method_order'] = stats_df['method'].map({method: i for i, method in enumerate(method_order)})
            stats_df = stats_df.sort_values('method_order')
            stats_df = stats_df.drop('method_order', axis=1)

        return stats_df

    def save_results(self):
        """Save all results to files."""
        # Save comparison results
        if not self.comparison_results.empty:
            self.comparison_results.to_csv(
                f"{self.output_dir}/ood_gap_comparison.csv",
                index=False
            )
            logger.info(f"Comparison results saved to {self.output_dir}/ood_gap_comparison.csv")

        # Save summary table
        summary = self.generate_summary_table()
        if not summary.empty:
            summary.to_csv(
                f"{self.output_dir}/ood_gap_summary.csv",
                index=False
            )
            logger.info(f"Summary table saved to {self.output_dir}/ood_gap_summary.csv")

        # Save statistical analysis
        stats = self.statistical_analysis()
        if not stats.empty:
            stats.to_csv(
                f"{self.output_dir}/ood_gap_statistics.csv",
                index=False
            )
            logger.info(f"Statistical analysis saved to {self.output_dir}/ood_gap_statistics.csv")

        # Save raw results
        if self.ood_results:
            with open(f"{self.output_dir}/ood_results.json", 'w') as f:
                json.dump(self.ood_results, f, indent=2, default=str)

        if self.no_val_results:
            with open(f"{self.output_dir}/no_val_results.json", 'w') as f:
                json.dump(self.no_val_results, f, indent=2, default=str)

    def create_latex_tables(self):
        """Create LaTeX tables for each metric category (same style as compare_metrics.py)."""
        if self.comparison_results.empty:
            logger.warning("No comparison results to create LaTeX tables")
            return

        # Get method names and mapping (same as compare_metrics.py)
        method_names = self._order_methods(list(self.comparison_results['method'].unique()))
        method_name_mapping = self._get_method_name_mapping()

        for category, metrics in self.metric_categories.items():
            # Filter available metrics for this category
            available_metrics = [m for m in metrics if m in self.comparison_results['metric'].values]

            if not available_metrics:
                logger.warning(f"No available metrics for {category} LaTeX table")
                continue

            # Create LaTeX table
            latex_content = []
            latex_content.append(f"% {category.replace('_', ' ').title()} OOD Gap Table")
            latex_content.append("\\begin{table}[htbp]")
            latex_content.append("\\centering")
            latex_content.append("\\begin{tabular}{l" + "c" * len(available_metrics) + "}")
            latex_content.append("\\hline")

            # Header row with metric names (using clean names)
            header = "Method"
            for metric in available_metrics:
                clean_name = self._clean_metric_name(metric)
                header += f" & {clean_name}"
            header += " \\\\"
            latex_content.append(header)
            latex_content.append("\\hline")

            # Data rows for each method (using display names)
            for method in method_names:
                # Extract the method name from the integration_ prefix
                if method.startswith('integration_'):
                    method_key = method.replace('integration_', '').replace('_Glioblastoma', '').upper()
                else:
                    method_key = method.upper()

                display_name = method_name_mapping.get(method_key, method_key)
                row = display_name
                for metric in available_metrics:
                    metric_data = self.comparison_results[
                        (self.comparison_results['method'] == method) &
                        (self.comparison_results['metric'] == metric)
                    ]
                    if not metric_data.empty:
                        gap_val = metric_data['ood_gap'].iloc[0]
                        if pd.isna(gap_val):
                            row += " & N/A"
                        else:
                            formatted_val = f"{gap_val:.4f}"
                            row += f" & {formatted_val}"
                    else:
                        row += " & N/A"
                row += " \\\\"
                latex_content.append(row)

            # End table
            latex_content.append("\\hline")
            latex_content.append("\\end{tabular}")
            # Add note about median for regression metrics
            caption_note = " Regression metrics use median values for robustness." if category == 'regression_metrics' else ""
            latex_content.append(f"\\caption{{{category.replace('_', ' ').title()} OOD gap comparison across integration methods. Negative values indicate performance drop on unseen samples.{caption_note}}}")
            latex_content.append(f"\\label{{tab:{category}_ood_gap}}")
            latex_content.append("\\end{table}")

            # Save table
            filename = f"{self.output_dir}/latex/{category}_ood_gap_table.tex"
            with open(filename, 'w') as f:
                f.write('\n'.join(latex_content))

            logger.info(f"{category} LaTeX table saved to {filename}")

    def _get_method_name_mapping(self):
        """Get the global method name mapping for consistent labeling (same as compare_metrics.py)."""
        return {
            'PCA': 'PCA',
            'SCVIVA': 'scVIVA',
            'SYSVI': 'sysVI',
            'SCVI': 'scVI',
            'COMBAT': 'ComBat',
            'FASTMNN': 'fastMNN',
            'HARMONY': 'Harmony',
            'SEDR': 'SEDR',
            'STAGATE': 'STAGATE',
            'SPIRAL': 'SPIRAL',
            'PRECAST': 'PRECAST'
        }

    def _order_methods(self, method_names: List[str]) -> List[str]:
        """Order methods according to preferred order (same as compare_metrics.py)."""
        ordered_methods = []

        # Add methods in preferred order (if they exist)
        for preferred_method in self.preferred_method_order:
            # Case-insensitive matching
            matching_method = None
            for found_method in method_names:
                if found_method.upper() == preferred_method.upper():
                    matching_method = found_method
                    break

            if matching_method:
                ordered_methods.append(matching_method)

        # Add any remaining methods alphabetically
        remaining_methods = [method for method in method_names if method not in ordered_methods]
        remaining_methods.sort()
        ordered_methods.extend(remaining_methods)

        return ordered_methods

    def _clean_metric_name(self, metric_name):
        """Clean metric names for better readability (same as compare_metrics.py)."""
        # Remove 'test_' prefix
        clean_name = metric_name.replace('test_', '')

        # Replace underscores with spaces
        clean_name = clean_name.replace('_', ' ')

        # Capitalize words appropriately
        if 'scib' in clean_name.lower():
            # Handle scib metrics
            clean_name = clean_name.replace('scib ', '')
            clean_name = clean_name.replace('scib', '')
            clean_name = clean_name.strip()

            # Special cases
            if 'batch correction' in clean_name.lower():
                return 'scIB - Batch Correction'
            elif 'bio conservation' in clean_name.lower():
                return 'scIB - Bio Conservation'
            elif 'graph connectivity' in clean_name.lower():
                return 'Graph Connectivity'
            elif 'silhouette batch' in clean_name.lower():
                return 'Silhouette Batch'
            elif 'silhouette label' in clean_name.lower():
                return 'Silhouette Label'
            elif 'isolated labels' in clean_name.lower():
                return 'Isolated Labels'
            elif 'kmeans ari' in clean_name.lower():
                return 'KMeans ARI'
            elif 'kmeans nmi' in clean_name.lower():
                return 'KMeans NMI'
            elif 'pcr comparison' in clean_name.lower():
                return 'PCR Comparison'
            elif 'total' in clean_name.lower():
                return 'scIB'
            elif 'ilisi' in clean_name.lower():
                return 'iLISI'
            elif 'clisi' in clean_name.lower():
                return 'cLISI'
            elif 'kbet' in clean_name.lower():
                return 'KBET'

        # Handle spatial metrics
        if 'spatial conservation' in clean_name.lower():
            return 'Spatial Conservation'
        elif 'asw score' in clean_name.lower():
            return 'ASW'
        elif 'chaos score' in clean_name.lower():
            return 'CHAOS'
        elif 'morans i' in clean_name.lower():
            return "Moran's I"
        elif 'pas score' in clean_name.lower():
            return 'PAS'
        elif 'spatial coherence score' in clean_name.lower():
            return 'Spatial Coherence Score'
        elif 'scgraph' in clean_name.lower():
            return 'scGraph'
        
        # Handle classification metrics
        elif 'cla bal acc' in clean_name.lower():
            return 'Balanced Accuracy'
        elif 'cla f1 weight' in clean_name.lower():
            return 'F1 Weighted'
        
        # Handle regression metrics (median-based for robustness)
        elif 'pearson per sample med' in clean_name.lower():
            return 'Pearson Correlation (Median)'
        elif 'rmse per sample med' in clean_name.lower():
            return 'RMSE (Median)'
        # Also handle mean-based metrics
        elif 'pearson per sample mean' in clean_name.lower():
            return 'Pearson Correlation (Mean)'
        elif 'rmse per sample mean' in clean_name.lower():
            return 'RMSE (Mean)'

        # Default: capitalize first letter of each word
        return ' '.join(word.capitalize() for word in clean_name.split())

    def _create_bar_plot(self, plot_df: pd.DataFrame, category_name: str, ylabel: str):
        """Create a bar plot for the given category (same style as compare_metrics.py)."""
        plt.figure(figsize=(12, 8))

        # Set up plotting style - use the same color palette as compare_metrics.py
        method_names = plot_df['method'].unique()
        consistent_colors = sns.color_palette("husl", len(method_names))
        sns.set_palette(consistent_colors)

        # Define metric order for different categories
        if category_name.lower() == 'headline figures':
            metric_order = ['scIB - Batch Correction', 'scIB - Bio Conservation', 'Spatial Conservation']
            # Filter plot_df to only include metrics in the desired order
            plot_df = plot_df[plot_df['metric_clean'].isin(metric_order)]
            # Set categorical order
            plot_df['metric_clean'] = pd.Categorical(plot_df['metric_clean'], categories=metric_order, ordered=True)
        elif category_name.lower() == 'scib metrics':
            # Order scIB metrics logically: aggregates first, then individual metrics
            metric_order = [
                'scIB - Batch Correction', 'scIB - Bio Conservation',
                'Graph Connectivity', 'iLISI', 'cLISI', 'KBET',
                'Silhouette Batch', 'Silhouette Label', 'Isolated Labels',
                'KMeans NMI', 'PCR Comparison'
            ]
            plot_df = plot_df[plot_df['metric_clean'].isin(metric_order)]
            plot_df['metric_clean'] = pd.Categorical(plot_df['metric_clean'], categories=metric_order, ordered=True)
        elif category_name.lower() == 'classification metrics':
            metric_order = ['Balanced Accuracy', 'F1 Weighted']
            plot_df = plot_df[plot_df['metric_clean'].isin(metric_order)]
            plot_df['metric_clean'] = pd.Categorical(plot_df['metric_clean'], categories=metric_order, ordered=True)
        elif category_name.lower() == 'regression metrics':
            metric_order = ['Pearson Correlation (Median)', 'RMSE (Median)']
            plot_df = plot_df[plot_df['metric_clean'].isin(metric_order)]
            plot_df['metric_clean'] = pd.Categorical(plot_df['metric_clean'], categories=metric_order, ordered=True)

        # Create grouped bar plot with ordered methods
        ax = sns.barplot(data=plot_df, x='metric_clean', y='value', hue='method',
                   hue_order=self._order_methods(list(method_names)))
        
        # Add error bars manually
        # Get the x-axis positions for each bar
        ordered_methods = self._order_methods(list(method_names))
        n_methods = len(ordered_methods)
        n_metrics = len(plot_df['metric_clean'].unique())
        
        # Calculate bar positions and add error bars
        bar_width = 0.8 / n_methods  # seaborn default grouped bar width
        metric_positions = range(n_metrics)
        
        for i, method in enumerate(ordered_methods):
            method_data = plot_df[plot_df['method'] == method].sort_values('metric_clean')
            
            # Calculate x positions for this method's bars
            x_offset = (i - n_methods / 2 + 0.5) * bar_width
            x_positions = [pos + x_offset for pos in metric_positions[:len(method_data)]]
            
            # Add error bars
            ax.errorbar(x_positions, method_data['value'].values, 
                       yerr=method_data['std'].values,
                       fmt='none', ecolor='black', elinewidth=1, capsize=3, alpha=0.7)
        
        plt.title(f'{category_name} OOD Gap Comparison\n(Negative = Performance Drop)', fontsize=16, fontweight='bold')
        plt.xlabel('Metric', fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='No Gap')
        plt.legend(title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()

        # Save the plot to headline folder
        filename = f"{self.output_dir}/images/headline/{category_name.lower().replace(' ', '_')}_ood_gap_comparison.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"{category_name} OOD gap comparison saved to {filename}")
        plt.close()

    def _create_spatial_metrics_plot(self, plot_df: pd.DataFrame, category_name: str, ylabel: str):
        """Create a spatial metrics plot with separate subplot for spatial coherence score (same style as run_comparison.py)."""
        # Separate spatial coherence score from other spatial metrics
        coherence_data = plot_df[plot_df['metric_clean'] == 'Spatial Coherence Score']
        other_data = plot_df[plot_df['metric_clean'] != 'Spatial Coherence Score']

        if other_data.empty and coherence_data.empty:
            print(f"No valid data for {category_name}")
            return

        # Create subplot layout: 1 row, 2 columns (horizontal)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), width_ratios=[3, 1])

        # Set up plotting style - use the same color palette as compare_metrics.py
        method_names = plot_df['method'].unique()
        consistent_colors = sns.color_palette("husl", len(method_names))
        sns.set_palette(consistent_colors)

        # Plot other spatial metrics on the left subplot
        if not other_data.empty:
            sns.barplot(data=other_data, x='metric_clean', y='value', hue='method',
                       hue_order=self._order_methods(list(method_names)), ax=ax1)
            
            # Add error bars for left subplot
            ordered_methods = self._order_methods(list(method_names))
            n_methods = len(ordered_methods)
            n_metrics = len(other_data['metric_clean'].unique())
            bar_width = 0.8 / n_methods
            
            for i, method in enumerate(ordered_methods):
                method_data = other_data[other_data['method'] == method].sort_values('metric_clean')
                x_offset = (i - n_methods / 2 + 0.5) * bar_width
                x_positions = [pos + x_offset for pos in range(len(method_data))]
                
                ax1.errorbar(x_positions, method_data['value'].values,
                           yerr=method_data['std'].values,
                           fmt='none', ecolor='black', elinewidth=1, capsize=3, alpha=0.7)
            
            ax1.set_ylabel(ylabel, fontsize=12)
            ax1.set_xlabel('Metric', fontsize=12)
            ax1.set_title('Spatial Metrics', fontsize=14, fontweight='bold')
            ax1.tick_params(axis='x', rotation=45)
            ax1.legend(title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')
            ax1.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='No Gap')

        # Plot spatial coherence score on the right subplot
        if not coherence_data.empty:
            sns.barplot(data=coherence_data, x='metric_clean', y='value', hue='method',
                       hue_order=self._order_methods(list(method_names)), ax=ax2)
            
            # Add error bars for right subplot
            ordered_methods = self._order_methods(list(method_names))
            n_methods = len(ordered_methods)
            n_metrics = len(coherence_data['metric_clean'].unique())
            bar_width = 0.8 / n_methods
            
            for i, method in enumerate(ordered_methods):
                method_data = coherence_data[coherence_data['method'] == method].sort_values('metric_clean')
                x_offset = (i - n_methods / 2 + 0.5) * bar_width
                x_positions = [pos + x_offset for pos in range(len(method_data))]
                
                ax2.errorbar(x_positions, method_data['value'].values,
                           yerr=method_data['std'].values,
                           fmt='none', ecolor='black', elinewidth=1, capsize=3, alpha=0.7)
            
            ax2.set_ylabel('Spatial Coherence Score', fontsize=12)
            ax2.set_xlabel('Metric', fontsize=12)
            ax2.set_title('Spatial Coherence Score', fontsize=14, fontweight='bold')
            ax2.tick_params(axis='x', rotation=45)
            ax2.legend(title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')
            ax2.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='No Gap')

        # Set overall title
        fig.suptitle(f'{category_name} OOD Gap Comparison', fontsize=16, fontweight='bold')

        # Adjust layout
        plt.tight_layout()

        # Save the plot to headline folder
        filename = f"{self.output_dir}/images/headline/{category_name.lower().replace(' ', '_')}_ood_gap_comparison.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"{category_name} OOD gap comparison saved to {filename}")
        plt.close()

    def _create_downstream_task_comparison(self, plot_df: pd.DataFrame, category_name: str):
        """Create side-by-side OOD vs IID comparison for downstream tasks with shift sensitivity."""
        fig = plt.figure(figsize=(24, 10))

        # Prepare data for grouped bar plot
        plot_data = []
        
        for _, row in plot_df.iterrows():
            # Add OOD data
            plot_data.append({
                'method': row['method'],
                'method_key': row['method_key'],
                'metric': row['metric'],
                'metric_clean': self._clean_metric_name(row['metric']),
                'condition': 'OOD',
                'value': row['ood_value'],
                'std': row.get('ood_std', 0.0)
            })
            # Add IID data
            plot_data.append({
                'method': row['method'],
                'method_key': row['method_key'],
                'metric': row['metric'],
                'metric_clean': self._clean_metric_name(row['metric']),
                'condition': 'IID',
                'value': row['no_val_value'],
                'std': row.get('no_val_std', 0.0)
            })

        plot_df_long = pd.DataFrame(plot_data)

        # Create a mapping from method_key to display name
        method_to_display = dict(zip(plot_df['method_key'], plot_df['method']))
        
        # Get unique method keys and order them according to preferred method order
        unique_method_keys = plot_df['method_key'].unique()
        ordered_method_keys = []
        
        for preferred in self.preferred_method_order:
            if preferred.upper() in unique_method_keys:
                ordered_method_keys.append(preferred.upper())
        
        # Add any remaining methods not in preferred order
        for method_key in unique_method_keys:
            if method_key not in ordered_method_keys:
                ordered_method_keys.append(method_key)
        
        # Map to display names in the correct order
        ordered_display_names = [method_to_display[key] for key in ordered_method_keys]
        
        # Debug: Log the ordering
        logger.info(f"\n=== Method Ordering for {category_name} ===")
        for i, (key, display) in enumerate(zip(ordered_method_keys, ordered_display_names)):
            logger.info(f"  {i+1}. {key} -> {display}")
        logger.info("="*50)

        # Create subplots: OOD vs IID + Shift Sensitivity
        metrics = plot_df_long['metric_clean'].unique()
        n_metrics = len(metrics)
        
        # Create 1 row with n_metrics + 1 columns (last column for shift sensitivity)
        axes = fig.subplots(1, n_metrics + 1)

        # Set up pastel color palette for OOD vs IID
        condition_colors = {'OOD': '#FFB3BA', 'IID': '#BAFFC9'}
        
        for i, metric in enumerate(metrics):
            metric_data = plot_df_long[plot_df_long['metric_clean'] == metric]
            
            # Create grouped bar plot for this metric with method order
            ax = sns.barplot(data=metric_data, x='method', y='value', hue='condition',
                       hue_order=['OOD', 'IID'], palette=condition_colors, ax=axes[i],
                       order=ordered_display_names)
            
            # Add error bars manually
            n_methods = len(ordered_display_names)
            n_conditions = 2  # OOD and IID
            bar_width = 0.8 / n_conditions
            
            for j, condition in enumerate(['OOD', 'IID']):
                condition_data = metric_data[metric_data['condition'] == condition]
                # Merge with ordered methods to maintain order
                condition_data = condition_data.set_index('method').reindex(ordered_display_names).reset_index()
                
                # Calculate x positions for this condition's bars
                x_offset = (j - n_conditions / 2 + 0.5) * bar_width
                x_positions = [pos + x_offset for pos in range(n_methods)]
                
                # Add error bars
                ax.errorbar(x_positions, condition_data['value'].values,
                           yerr=condition_data['std'].values,
                           fmt='none', ecolor='black', elinewidth=1, capsize=3, alpha=0.7)
            
            # Add value annotations on top of bars (skip errorbar containers)
            for container in ax.containers:
                if isinstance(container, BarContainer):
                    ax.bar_label(container, fmt='%.3f', fontsize=10, padding=3)
            
            axes[i].set_title(f'{metric}', fontsize=16, fontweight='bold')
            axes[i].set_xlabel('Method', fontsize=14)
            axes[i].set_ylabel('Performance Score', fontsize=14)
            axes[i].tick_params(axis='x', rotation=45, labelsize=12)
            axes[i].tick_params(axis='y', labelsize=12)
            axes[i].legend(title='Condition', loc='upper right', fontsize=12)
            axes[i].grid(True, alpha=0.3, axis='y')

        # Last subplot: Shift Sensitivity (absolute difference: IID - OOD)
        shift_sensitivity_data = []
        for _, row in plot_df.iterrows():
            shift_sensitivity_data.append({
                'method': row['method'],
                'method_key': row['method_key'],
                'metric': row['metric'],
                'metric_clean': self._clean_metric_name(row['metric']),
                'shift_sensitivity': abs(row['ood_gap']),  # Absolute value of the gap
                'shift_sensitivity_std': row.get('ood_gap_std', 0.0)  # Std of the gap
            })
        
        shift_df = pd.DataFrame(shift_sensitivity_data)
        
        # Aggregate by method (in case there are multiple metrics per method)
        shift_df_agg = shift_df.groupby('method').agg({
            'shift_sensitivity': 'mean',
            'shift_sensitivity_std': lambda x: np.sqrt(np.sum(x**2)) / len(x)  # Error propagation
        }).reset_index()
        
        # Create grouped bar plot for shift sensitivity with method order
        ax_shift = sns.barplot(data=shift_df_agg, x='method', y='shift_sensitivity', 
                   palette='rocket', ax=axes[-1], order=ordered_display_names)
        
        # Add error bars for shift sensitivity
        shift_df_ordered = shift_df_agg.set_index('method').reindex(ordered_display_names).reset_index()
        x_positions = range(len(ordered_display_names))
        ax_shift.errorbar(x_positions, shift_df_ordered['shift_sensitivity'].values,
                         yerr=shift_df_ordered['shift_sensitivity_std'].values,
                         fmt='none', ecolor='black', elinewidth=1, capsize=3, alpha=0.7)
        
        # Add value annotations on top of bars (skip errorbar containers)
        for container in ax_shift.containers:
            if isinstance(container, BarContainer):
                ax_shift.bar_label(container, fmt='%.3f', fontsize=10, padding=3)
        
        axes[-1].set_title('Shift Sensitivity\n(|OOD Gap|)', fontsize=16, fontweight='bold')
        axes[-1].set_xlabel('Method', fontsize=14)
        axes[-1].set_ylabel('Absolute Performance Drop', fontsize=14)
        axes[-1].tick_params(axis='x', rotation=45, labelsize=12)
        axes[-1].tick_params(axis='y', labelsize=12)
        axes[-1].grid(True, alpha=0.3, axis='y')
        
        # Set overall title
        fig.suptitle(f'{category_name} Performance: OOD vs IID with Shift Sensitivity\n(Higher shift sensitivity = less robust to distribution shifts)', 
                    fontsize=18, fontweight='bold')
        
        plt.tight_layout()

        # Save the plot to headline folder
        filename = f"{self.output_dir}/images/headline/{category_name.lower().replace(' ', '_')}_ood_vs_iid_comparison.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"{category_name} OOD vs IID comparison saved to {filename}")
        plt.close()

    def _get_method_category(self, method: str) -> str:
        """Get the category for a given method."""
        # Extract the actual method name from integration_{method}_{cancer} format
        method_clean = method.upper()
        
        # Remove integration_ prefix if present
        if 'INTEGRATION_' in method_clean:
            method_clean = method_clean.replace('INTEGRATION_', '')
        
        # Extract just the method name (before the cancer type)
        # E.g., "COMBAT_MESOTHELIOMA" -> "COMBAT"
        for category, methods in self.method_categories.items():
            for m in methods:
                # Check if the method name starts with this category method
                if method_clean.startswith(m + '_') or method_clean == m:
                    return category
        
        return 'Other'
    
    def plot_category_aggregated_comparison(self):
        """Create aggregated plots by method category."""
        if self.comparison_results.empty:
            logger.warning("No comparison results to plot")
            return
        
        # Add category column to comparison results
        self.comparison_results['category'] = self.comparison_results['method'].apply(
            lambda m: self._get_method_category(m)
        )
        
        # Debug: Print method-to-category mapping
        logger.info("\n=== Method Category Assignment ===")
        unique_methods = self.comparison_results[['method', 'category']].drop_duplicates()
        for _, row in unique_methods.iterrows():
            logger.info(f"  {row['method']} -> {row['category']}")
        logger.info("="*40)
        
        # Create plots for each metric category
        for metric_category, metrics in self.metric_categories.items():
            category_data = self.comparison_results[
                self.comparison_results['metric'].isin(metrics)
            ]
            
            if category_data.empty:
                logger.warning(f"No {metric_category} metrics found for category aggregation")
                continue
            
            # Filter out 'Other' category methods
            category_data = category_data[category_data['category'] != 'Other']
            
            if category_data.empty:
                logger.warning(f"No categorized methods found for {metric_category}")
                continue
            
            # Aggregate by method category (mean and std)
            aggregated_data = category_data.groupby(['category', 'metric']).agg({
                'ood_value': ['mean', 'std'],
                'ood_std': 'mean',  # Average the std values
                'no_val_value': ['mean', 'std'],
                'no_val_std': 'mean',  # Average the std values
                'ood_gap': ['mean', 'std'],
                'ood_gap_std': 'mean',  # Average the std values
                'relative_gap': 'mean'
            }).reset_index()
            
            # Flatten column names
            aggregated_data.columns = ['_'.join(col).strip('_') if col[1] else col[0] 
                                       for col in aggregated_data.columns.values]
            
            if metric_category in ['classification_metrics', 'regression_metrics']:
                # Create special plot with OOD/IID comparison and shift sensitivity
                self._create_category_classification_comparison(aggregated_data, metric_category)
            else:
                # Create standard bar plot
                self._create_category_bar_plot(aggregated_data, metric_category)
            
            logger.info(f"{metric_category} category aggregated plot saved")
    
    def _create_category_classification_comparison(self, agg_df: pd.DataFrame, category_name: str):
        """Create category-aggregated OOD vs IID comparison for classification and regression."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # Get unique categories and define preferred order
        category_order = ['Linear', 'Graph', 'Probabilistic']
        categories = [cat for cat in category_order if cat in agg_df['category'].unique()]
        
        # Determine metric type for labels
        is_classification = 'classification' in category_name.lower()
        is_regression = 'regression' in category_name.lower()
        
        # Set appropriate labels based on metric type
        if is_classification:
            metric_label = 'Balanced Accuracy'
            title_prefix = 'Classification Performance'
        elif is_regression:
            metric_label = 'Pearson Correlation (Median)'
            title_prefix = 'Regression Performance'
        else:
            metric_label = 'Performance'
            title_prefix = 'Performance'
        
        # Prepare data for OOD vs IID comparison
        plot_data = []
        for _, row in agg_df.iterrows():
            # Handle both old (without _mean suffix) and new (with _mean suffix) column names
            ood_mean = row.get('ood_value_mean', row.get('ood_value', 0))
            ood_std_within = row.get('ood_value_std', 0)  # Std within category
            ood_std_across = row.get('ood_std_mean', 0)  # Average std across folds
            # Combine both sources of uncertainty
            ood_total_std = np.sqrt(ood_std_within**2 + ood_std_across**2) if not pd.isna(ood_std_within) else ood_std_across
            
            no_val_mean = row.get('no_val_value_mean', row.get('no_val_value', 0))
            no_val_std_within = row.get('no_val_value_std', 0)
            no_val_std_across = row.get('no_val_std_mean', 0)
            no_val_total_std = np.sqrt(no_val_std_within**2 + no_val_std_across**2) if not pd.isna(no_val_std_within) else no_val_std_across
            
            plot_data.append({
                'category': row['category'],
                'metric': row['metric'],
                'condition': 'OOD',
                'value': ood_mean,
                'std': ood_total_std
            })
            plot_data.append({
                'category': row['category'],
                'metric': row['metric'],
                'condition': 'IID',
                'value': no_val_mean,
                'std': no_val_total_std
            })
        
        plot_df = pd.DataFrame(plot_data)
        
        # Left subplot: OOD vs IID comparison
        condition_colors = {'OOD': '#FFB3BA', 'IID': '#BAFFC9'}
        ax1_plot = sns.barplot(data=plot_df, x='category', y='value', hue='condition',
                   hue_order=['OOD', 'IID'], palette=condition_colors, ax=ax1,
                   order=categories)
        
        # Add error bars
        n_categories = len(categories)
        n_conditions = 2
        bar_width = 0.8 / n_conditions
        
        for j, condition in enumerate(['OOD', 'IID']):
            condition_data = plot_df[plot_df['condition'] == condition]
            # Aggregate by category in case there are multiple metrics per category
            condition_agg = condition_data.groupby('category').agg({
                'value': 'mean',
                'std': lambda x: np.sqrt(np.sum(x**2)) / len(x)  # Error propagation
            }).reset_index()
            condition_agg = condition_agg.set_index('category').reindex(categories).reset_index()
            
            x_offset = (j - n_conditions / 2 + 0.5) * bar_width
            x_positions = [pos + x_offset for pos in range(n_categories)]
            
            ax1.errorbar(x_positions, condition_agg['value'].values,
                        yerr=condition_agg['std'].values,
                        fmt='none', ecolor='black', elinewidth=1, capsize=3, alpha=0.7)
        
        # Add value annotations on top of bars (skip errorbar containers)
        for container in ax1_plot.containers:
            if isinstance(container, BarContainer):
                ax1_plot.bar_label(container, fmt='%.3f', fontsize=11, padding=3, fontweight='bold')
        
        ax1.set_title('OOD vs IID Performance by Method Category', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Method Category', fontsize=14)
        ax1.set_ylabel(metric_label, fontsize=14)
        ax1.tick_params(axis='x', labelsize=12)
        ax1.tick_params(axis='y', labelsize=12)
        ax1.legend(title='Condition', fontsize=12)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Right subplot: Shift Sensitivity
        shift_data = []
        for _, row in agg_df.iterrows():
            # Handle both column name formats
            gap_mean = row.get('ood_gap_mean', row.get('ood_gap', 0))
            gap_std_within = row.get('ood_gap_std', 0)
            gap_std_across = row.get('ood_gap_std_mean', 0)
            # Combine both sources of uncertainty
            gap_total_std = np.sqrt(gap_std_within**2 + gap_std_across**2) if not pd.isna(gap_std_within) else gap_std_across
            
            shift_data.append({
                'category': row['category'],
                'shift_sensitivity': abs(gap_mean),
                'shift_sensitivity_std': gap_total_std
            })
        
        shift_df = pd.DataFrame(shift_data)
        
        # Aggregate by category in case there are multiple metrics per category
        shift_df_agg = shift_df.groupby('category').agg({
            'shift_sensitivity': 'mean',
            'shift_sensitivity_std': lambda x: np.sqrt(np.sum(x**2)) / len(x)  # Error propagation
        }).reset_index()
        
        ax2_plot = sns.barplot(data=shift_df_agg, x='category', y='shift_sensitivity',
                   palette='rocket', ax=ax2, order=categories)
        
        # Add error bars
        shift_df_ordered = shift_df_agg.set_index('category').reindex(categories).reset_index()
        x_positions = range(len(categories))
        ax2.errorbar(x_positions, shift_df_ordered['shift_sensitivity'].values,
                    yerr=shift_df_ordered['shift_sensitivity_std'].values,
                    fmt='none', ecolor='black', elinewidth=1, capsize=3, alpha=0.7)
        
        # Add value annotations on top of bars (skip errorbar containers)
        for container in ax2_plot.containers:
            if isinstance(container, BarContainer):
                ax2_plot.bar_label(container, fmt='%.3f', fontsize=11, padding=3, fontweight='bold')
        
        ax2.set_title('Shift Sensitivity by Method Category\n(|OOD Gap|)', fontsize=16, fontweight='bold')
        ax2.set_xlabel('Method Category', fontsize=14)
        ax2.set_ylabel('Absolute Performance Drop', fontsize=14)
        ax2.tick_params(axis='x', labelsize=12)
        ax2.tick_params(axis='y', labelsize=12)
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Overall title
        fig.suptitle(f'{title_prefix} by Method Category\n(Aggregated across methods within each category)',
                    fontsize=18, fontweight='bold')
        
        plt.tight_layout()
        
        # Save the plot to category folder
        filename = f"{self.output_dir}/images/category/{category_name.lower().replace(' ', '_')}_by_category.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"{category_name} category aggregated plot saved to {filename}")
        plt.close()
    
    def _create_category_bar_plot(self, agg_df: pd.DataFrame, category_name: str):
        """Create bar plot aggregated by method category."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Get method name mapping
        method_name_mapping = self._get_method_name_mapping()
        
        # Clean metric names
        agg_df['metric_clean'] = agg_df['metric'].apply(self._clean_metric_name)
        
        # Handle both column name formats
        if 'ood_gap_mean' in agg_df.columns:
            gap_col = 'ood_gap_mean'
            std_col = 'ood_gap_std'
        else:
            gap_col = 'ood_gap'
            std_col = 'ood_gap_std_mean' if 'ood_gap_std_mean' in agg_df.columns else None
        
        # Create grouped bar plot
        sns.barplot(data=agg_df, x='metric_clean', y=gap_col, hue='category',
                   palette='Set2', ax=ax)
        
        # Add error bars if std data is available
        if std_col and std_col in agg_df.columns:
            categories = agg_df['category'].unique()
            metrics = agg_df['metric_clean'].unique()
            n_categories = len(categories)
            n_metrics = len(metrics)
            bar_width = 0.8 / n_categories
            
            for i, category in enumerate(categories):
                cat_data = agg_df[agg_df['category'] == category].sort_values('metric_clean')
                
                # Calculate x positions for this category's bars
                x_offset = (i - n_categories / 2 + 0.5) * bar_width
                x_positions = [pos + x_offset for pos in range(len(cat_data))]
                
                # Add error bars
                ax.errorbar(x_positions, cat_data[gap_col].values,
                           yerr=cat_data[std_col].values,
                           fmt='none', ecolor='black', elinewidth=1, capsize=3, alpha=0.7)
        
        plt.title(f'{category_name.replace("_", " ").title()} OOD Gap by Method Category\n(Averaged within each category)',
                 fontsize=16, fontweight='bold')
        plt.xlabel('Metric', fontsize=12)
        plt.ylabel('OOD Gap (Negative = Performance Drop)', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='No Gap')
        plt.legend(title='Method Category', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        # Save the plot to category folder
        filename = f"{self.output_dir}/images/category/{category_name.lower().replace(' ', '_')}_by_category.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"{category_name} category aggregated plot saved to {filename}")
        plt.close()

    def run_analysis(self):
        """Run the complete OOD gap analysis."""
        logger.info("Starting OOD Gap Analysis...")
        logger.info(f"OOD folder: {self.ood_folder}")
        logger.info(f"No-validation folder: {self.no_val_folder}")
        logger.info(f"Output directory: {self.output_dir}")

        # Compare methods
        comparison_df = self.compare_methods()

        if comparison_df.empty:
            logger.error("No comparison data generated. Check input folders and file formats.")
            return

        logger.info(f"Generated comparison for {len(comparison_df)} method-metric pairs")

        # Generate visualizations
        self.plot_method_comparison()
        
        # Generate category-aggregated plots
        logger.info("Generating category-aggregated plots...")
        self.plot_category_aggregated_comparison()

        # Create LaTeX tables
        self.create_latex_tables()

        # Save results
        self.save_results()

        # Print summary
        summary = self.generate_summary_table()
        if not summary.empty:
            logger.info("\n=== OOD Gap Summary (Worst to Best) ===")
            print(summary.to_string(index=False))

        stats = self.statistical_analysis()
        if not stats.empty:
            logger.info("\n=== Statistical Analysis ===")
            print(stats.to_string(index=False))

        logger.info(f"\nAnalysis complete! Results saved to {self.output_dir}")
        logger.info("Files generated:")
        logger.info("  - ood_gap_comparison.csv")
        logger.info("  - ood_gap_summary.csv")
        logger.info("  - ood_gap_statistics.csv")
        logger.info("\nHeadline plots (per-method comparisons):")
        logger.info("  - images/headline/headline_figures_ood_gap_comparison.png")
        logger.info("  - images/headline/scib_metrics_ood_gap_comparison.png")
        logger.info("  - images/headline/classification_metrics_ood_vs_iid_comparison.png (with shift sensitivity)")
        logger.info("  - images/headline/regression_metrics_ood_vs_iid_comparison.png (with shift sensitivity)")
        logger.info("  - images/headline/spatial_metrics_ood_gap_comparison.png")
        logger.info("\nCategory-aggregated plots (Linear/Graph/Probabilistic):")
        logger.info("  - images/category/classification_metrics_by_category.png")
        logger.info("  - images/category/regression_metrics_by_category.png")
        logger.info("  - images/category/spatial_metrics_by_category.png")
        logger.info("\nLaTeX tables:")
        logger.info("  - latex/classification_metrics_ood_gap_table.tex")
        logger.info("  - latex/regression_metrics_ood_gap_table.tex")
        logger.info("  - latex/spatial_metrics_ood_gap_table.tex")


def main():
    """Main function."""
    # Commented out for direct execution from debugger
    parser = argparse.ArgumentParser(
        description="Compare OOD vs no-validation performance to evaluate method robustness"
    )
    parser.add_argument(
        "--ood_folder",
        type=str,
        required=True,
        help="Path to folder containing OOD (in-distribution) results"
    )
    parser.add_argument(
        "--no_val_folder",
        type=str,
        required=True,
        help="Path to folder containing no-validation (out-of-distribution) results"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for comparison results (default: figures/outputs/YYYY-MM-DD/HH-MM-SS/gap extracted from OOD folder)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Direct execution parameters (example - commented out)
    # args = type('Args', (), {})()
    # args.ood_folder = "results/iid/"
    # args.no_val_folder = "results/ood/"
    # args.output_dir = None
    # args.verbose = False

    # Configure logging
    if not args.verbose:
        logger.remove()
        logger.add(lambda msg: print(msg), level="INFO")

    # Create default output directory with date/time structure from OOD folder if not specified
    if args.output_dir is None:
        # Extract the date/time structure from the OOD folder path
        # For st_benchmark/outputs/2025-08-27/17-43-46, we want 2025-08-27/17-43-46/gap
        ood_path = Path(args.ood_folder)
        dir_structure = str(ood_path).split("outputs/")[-1] if "outputs/" in str(ood_path) else str(ood_path)

        # Create output directory structure in figures/outputs/ with gap subfolder
        figures_root = Path(__file__).parent  # st_benchmark/figures/
        args.output_dir = figures_root / "outputs" / dir_structure / "gap"

    # Run analysis
    analyzer = OODGapAnalyzer(
        ood_folder=args.ood_folder,
        no_val_folder=args.no_val_folder,
        output_dir=args.output_dir
    )

    analyzer.run_analysis()


if __name__ == "__main__":
    main()
