#!/usr/bin/env python3
"""
Script to compare metrics from different integration methods.

This script automatically finds all metric.csv files from a given output directory,
calculates averages and standard deviations across folds, and presents them side by side 
for easy comparison. Results are saved in the figures folder.
"""

import argparse
import glob
import os
import warnings
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


warnings.filterwarnings('ignore')


def extract_cancer_type_from_path(file_path: str) -> str:
    """
    Extract cancer type from file path.
    
    Parameters
    ----------
    file_path : str
        Path to the metrics.csv file
        
    Returns
    -------
    str
        Cancer type extracted from the path, or 'Unknown' if not found
    """
    path_parts = Path(file_path).parts
    for part in path_parts:
        if part.startswith('integration_'):
            # Extract cancer type from integration_{method}_{cancer_type}
            method_parts = part.split('_')
            if len(method_parts) >= 3:
                # For integration_scviva_Bladder, return 'Bladder'
                return method_parts[-1]  # Last part is the cancer type
    return 'Unknown'


def find_metric_files(output_dir: str) -> Dict[str, str]:
    """
    Automatically find all metric.csv files in the output directory.
    
    Parameters
    ----------
    output_dir : str
        Path to the output directory containing experiment results
        
    Returns
    -------
    Dict[str, str]
        Dictionary mapping method names to file paths
    """
    metric_files = {}

    # Find all metric.csv files recursively
    pattern = os.path.join(output_dir, "**", "metrics.csv")
    csv_files = glob.glob(pattern, recursive=True)

    for file_path in csv_files:
        # Extract method name from path
        # Expected path structure: .../integration_{method}_{dataset}/metrics.csv
        path_parts = Path(file_path).parts
        for part in path_parts:
            if part.startswith('integration_'):
                # Extract method name from integration_{method}_{dataset} or integration_{method}_r_{dataset}
                method_parts = part.split('_')
                if len(method_parts) >= 2:
                    # Standard case: integration_{method}_{dataset}
                    method_name = method_parts[1].upper()
                    metric_files[method_name] = file_path
                    print(f"Found {method_name}: {file_path}")
                break

    if not metric_files:
        print(f"No metric.csv files found in {output_dir}")
        print("Expected path structure: .../integration_{method}_{dataset}/metrics.csv")
        return {}

    # Reorder methods according to preferred order
    preferred_order = ['PCA', 'FASTMNN', 'HARMONY', 'COMBAT', 'SEDR', 'STAGATE', 'SPIRAL', 'SCVI', 'SCVIVA', 'SYSVI', 'PRECAST']

    # Create ordered dictionary with preferred methods first
    ordered_metric_files = {}

    # Add methods in preferred order (if they exist)
    for method in preferred_order:
        # Case-insensitive matching
        matching_method = None
        for found_method in metric_files.keys():
            if found_method.upper() == method.upper():
                matching_method = found_method
                break

        if matching_method:
            ordered_metric_files[matching_method] = metric_files[matching_method]

    # Add any remaining methods alphabetically
    remaining_methods = [method for method in metric_files.keys() if method not in ordered_metric_files.values()]
    remaining_methods.sort()
    for method in remaining_methods:
        ordered_metric_files[method] = metric_files[method]

    return ordered_metric_files


def load_metrics_from_csv(file_path: str) -> pd.DataFrame:
    """
    Load metrics from a CSV file.
    
    Parameters
    ----------
    file_path : str
        Path to the CSV file containing metrics
        
    Returns
    -------
    pd.DataFrame
        Loaded metrics data
    """
    try:
        # Handle CSV files with extra commas at the beginning
        df = pd.read_csv(file_path, index_col=0)
        return df
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return pd.DataFrame()


def calculate_metrics_summary(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    Calculate mean and std for each metric across folds.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: metric, fold_id, value
        
    Returns
    -------
    Dict[str, Dict[str, float]]
        Dictionary with metric names as keys and {'mean': float, 'std': float} as values
    """
    summary = {}

    # Group by metric and calculate statistics
    for metric in df['metric'].unique():
        metric_data = df[df['metric'] == metric]['value']

        # Handle empty or NaN values
        metric_data = metric_data.dropna()
        if len(metric_data) == 0:
            summary[metric] = {'mean': np.nan, 'std': np.nan}
            continue

        # Convert to numeric, handling any string values
        try:
            metric_data = pd.to_numeric(metric_data, errors='coerce')
            metric_data = metric_data.dropna()
        except:
            summary[metric] = {'mean': np.nan, 'std': np.nan}
            continue

        if len(metric_data) == 0:
            summary[metric] = {'mean': np.nan, 'std': np.nan}
        else:
            mean_val = metric_data.mean()
            # If only one value, std is 0, not NaN
            std_val = metric_data.std() if len(metric_data) > 1 else 0.0

            summary[metric] = {
                'mean': mean_val,
                'std': std_val
            }

    return summary


def calculate_spatial_conservation_score(method_summaries: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """
    Calculate aggregated Spatial Conservation score by scaling and averaging spatial metrics.
    
    Uses fixed domain-appropriate ranges to avoid data leakage where scores would depend
    on which methods are included in the comparison.
    
    Parameters
    ----------
    method_summaries : Dict[str, Dict[str, Dict[str, float]]]
        Dictionary with method names as keys and metric summaries as values
        
    Returns
    -------
    Dict[str, Dict[str, float]]
        Updated method_summaries with added 'Spatial Conservation' metric
    """
    # Define spatial metrics and their optimization direction
    spatial_metrics = {
        'asw_score': 'higher',           # Higher is better
        # 'chaos_score': 'lower',          # Lower is better
        'morans_i': 'higher',            # Higher is better
        'pas_score': 'lower',            # Lower is better
        # 'spatial_coherence_score': 'lower'  # Lower is better (more negative = worse)
    }

    # Define fixed domain-appropriate ranges for each metric to avoid data leakage
    # These ranges are based on theoretical bounds and typical observed values
    fixed_ranges = {
        'asw_score': {'min': -1.0, 'max': 1.0},        # Silhouette-based, theoretical [-1, 1]
        # 'chaos_score': {'min': 0.0, 'max': 1.0},       # Probability-based, [0, 1]
        'morans_i': {'min': -1.0, 'max': 1.0},         # Correlation-based, theoretical [-1, 1]
        'pas_score': {'min': 0.0, 'max': 1.0},         # Distance-based, [0, 1]
        # 'spatial_coherence_score': {'min': -600.0, 'max': 0.0},  # Observed range: 0 to -300 avg, -600 worst outliers
    }

    # Calculate min-max scaling parameters for each metric
    # Use fixed ranges first, fallback to observed ranges if not defined
    scaling_params = {}
    for metric in spatial_metrics.keys():
        if metric in fixed_ranges:
            # Use fixed range (preferred - no data leakage)
            scaling_params[metric] = fixed_ranges[metric]
        else:
            # Fallback: use observed range across methods (data leakage warning)
            values = []
            for method_name, summary in method_summaries.items():
                if metric in summary and not pd.isna(summary[metric]['mean']):
                    values.append(summary[metric]['mean'])
            
            if len(values) > 0:
                min_val = min(values)
                max_val = max(values)
                scaling_params[metric] = {'min': min_val, 'max': max_val}
                print(f"WARNING: Using observed range for {metric}: [{min_val:.4f}, {max_val:.4f}]. "
                      f"Consider adding fixed range to avoid data leakage.")

    # Calculate Spatial Conservation score for each method
    for method_name, summary in method_summaries.items():
        scaled_scores = []
        metric_stds = []  # Track std for proper error propagation

        for metric, direction in spatial_metrics.items():
            if metric in summary and not pd.isna(summary[metric]['mean']):
                value = summary[metric]['mean']
                value_std = summary[metric].get('std', 0.0)

                # Min-max scale to [0, 1]
                if metric in scaling_params:
                    min_val = scaling_params[metric]['min']
                    max_val = scaling_params[metric]['max']

                    if max_val != min_val:
                        scaled_value = (value - min_val) / (max_val - min_val)
                        # Scale the std proportionally
                        scaled_std = value_std / (max_val - min_val)
                    else:
                        scaled_value = 0.5  # If all values are the same
                        scaled_std = 0.0

                    # Invert for metrics where lower is better
                    if direction == 'lower':
                        scaled_value = 1 - scaled_value
                        # std remains the same when inverting

                    scaled_scores.append(scaled_value)
                    metric_stds.append(scaled_std)

        # Calculate average of scaled scores
        if scaled_scores:
            spatial_conservation_mean = np.mean(scaled_scores)
            
            # Proper error propagation for mean: std(mean) = sqrt(sum(std_i^2)) / n
            if metric_stds and len(metric_stds) > 0:
                variance_sum = sum(std**2 for std in metric_stds)
                spatial_conservation_std = np.sqrt(variance_sum) / len(scaled_scores)
            else:
                spatial_conservation_std = 0.0

            # Add to method summary
            summary['Spatial Conservation'] = {
                'mean': spatial_conservation_mean,
                'std': spatial_conservation_std
            }

    return method_summaries


def calculate_batch_correction_score(method_summaries: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """
    Calculate aggregated Batch Correction score by scaling and averaging batch correction metrics.
    
    Uses fixed domain-appropriate ranges to avoid data leakage where scores would depend
    on which methods are included in the comparison.
    
    Parameters
    ----------
    method_summaries : Dict[str, Dict[str, Dict[str, float]]]
        Dictionary with method names as keys and metric summaries as values
        
    Returns
    -------
    Dict[str, Dict[str, float]]
        Updated method_summaries with added 'test_scib_Batch correction' metric
    """
    # Define batch correction metrics and their optimization direction
    batch_metrics = {
        'test_scib_Graph connectivity': 'higher',     # Higher is better
        'test_scib_iLISI': 'higher',                 # Higher is better
        'test_scib_KBET': 'higher',                  # Higher is better
        'test_scib_PCR comparison': 'higher',       # Higher is better
        'test_scib_Silhouette batch': 'higher'       # Higher is better
    }

    # Define fixed domain-appropriate ranges for each metric to avoid data leakage
    # All scIB metrics are normalized to [0, 1] by design
    fixed_ranges = {
        'test_scib_Graph connectivity': {'min': 0.0, 'max': 1.0},
        'test_scib_iLISI': {'min': 0.0, 'max': 1.0},
        'test_scib_KBET': {'min': 0.0, 'max': 1.0},
        'test_scib_PCR comparison': {'min': 0.0, 'max': 1.0},
        'test_scib_Silhouette batch': {'min': 0.0, 'max': 1.0}
    }

    # Calculate min-max scaling parameters for each metric
    # Use fixed ranges first, fallback to observed ranges if not defined
    scaling_params = {}
    for metric in batch_metrics.keys():
        if metric in fixed_ranges:
            # Use fixed range (preferred - no data leakage)
            scaling_params[metric] = fixed_ranges[metric]
        else:
            # Fallback: use observed range across methods (data leakage warning)
            values = []
            for method_name, summary in method_summaries.items():
                if metric in summary and not pd.isna(summary[metric]['mean']):
                    values.append(summary[metric]['mean'])
            
            if len(values) > 0:
                min_val = min(values)
                max_val = max(values)
                scaling_params[metric] = {'min': min_val, 'max': max_val}
                print(f"WARNING: Using observed range for {metric}: [{min_val:.4f}, {max_val:.4f}]. "
                      f"Consider adding fixed range to avoid data leakage.")

    # Calculate Batch Correction score for each method
    for method_name, summary in method_summaries.items():
        scaled_scores = []
        metric_stds = []  # Track std for proper error propagation

        for metric, direction in batch_metrics.items():
            if metric in summary and not pd.isna(summary[metric]['mean']):
                value = summary[metric]['mean']
                value_std = summary[metric].get('std', 0.0)

                # Min-max scale to [0, 1]
                if metric in scaling_params:
                    min_val = scaling_params[metric]['min']
                    max_val = scaling_params[metric]['max']

                    if max_val != min_val:
                        scaled_value = (value - min_val) / (max_val - min_val)
                        # Scale the std proportionally
                        scaled_std = value_std / (max_val - min_val)
                    else:
                        scaled_value = 0.5  # If all values are the same
                        scaled_std = 0.0

                    # Invert for metrics where lower is better
                    if direction == 'lower':
                        scaled_value = 1 - scaled_value
                        # std remains the same when inverting

                    scaled_scores.append(scaled_value)
                    metric_stds.append(scaled_std)

        # Calculate average of scaled scores
        if scaled_scores:
            batch_correction_mean = np.mean(scaled_scores)
            
            # Proper error propagation for mean: std(mean) = sqrt(sum(std_i^2)) / n
            if metric_stds and len(metric_stds) > 0:
                variance_sum = sum(std**2 for std in metric_stds)
                batch_correction_std = np.sqrt(variance_sum) / len(scaled_scores)
            else:
                batch_correction_std = 0.0

            # Add to method summary
            summary['test_scib_Batch correction'] = {
                'mean': batch_correction_mean,
                'std': batch_correction_std
            }

    return method_summaries


def calculate_bio_conservation_score(method_summaries: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, float]]:
    """
    Calculate aggregated Bio Conservation score by scaling and averaging bio conservation metrics.
    
    Uses fixed domain-appropriate ranges to avoid data leakage where scores would depend
    on which methods are included in the comparison.
    
    Parameters
    ----------
    method_summaries : Dict[str, Dict[str, Dict[str, float]]]
        Dictionary with method names as keys and metric summaries as values
        
    Returns
    -------
    Dict[str, Dict[str, float]]
        Updated method_summaries with added 'test_scib_Bio conservation' metric
    """
    # Define bio conservation metrics and their optimization direction
    bio_metrics = {
        'test_scib_cLISI': 'higher',                 # Higher is better
        'test_scib_Isolated labels': 'higher',       # Higher is better
        # 'test_scib_KMeans ARI': 'higher',             # Higher is better
        'test_scib_KMeans NMI': 'higher',             # Higher is better
        'test_scib_Silhouette label': 'higher'       # Higher is better
    }

    # Define fixed domain-appropriate ranges for each metric to avoid data leakage
    # All scIB metrics are normalized to [0, 1] by design
    fixed_ranges = {
        'test_scib_cLISI': {'min': 0.0, 'max': 1.0},
        'test_scib_Isolated labels': {'min': 0.0, 'max': 1.0},
        # 'test_scib_KMeans ARI': {'min': 0.0, 'max': 1.0},
        'test_scib_KMeans NMI': {'min': 0.0, 'max': 1.0},
        'test_scib_Silhouette label': {'min': 0.0, 'max': 1.0}
    }

    # Calculate min-max scaling parameters for each metric
    # Use fixed ranges first, fallback to observed ranges if not defined
    scaling_params = {}
    for metric in bio_metrics.keys():
        if metric in fixed_ranges:
            # Use fixed range (preferred - no data leakage)
            scaling_params[metric] = fixed_ranges[metric]
        else:
            # Fallback: use observed range across methods (data leakage warning)
            values = []
            for method_name, summary in method_summaries.items():
                if metric in summary and not pd.isna(summary[metric]['mean']):
                    values.append(summary[metric]['mean'])
            
            if len(values) > 0:
                min_val = min(values)
                max_val = max(values)
                scaling_params[metric] = {'min': min_val, 'max': max_val}
                print(f"WARNING: Using observed range for {metric}: [{min_val:.4f}, {max_val:.4f}]. "
                      f"Consider adding fixed range to avoid data leakage.")

    # Calculate Bio Conservation score for each method
    for method_name, summary in method_summaries.items():
        scaled_scores = []
        metric_stds = []  # Track std for proper error propagation

        for metric, direction in bio_metrics.items():
            if metric in summary and not pd.isna(summary[metric]['mean']):
                value = summary[metric]['mean']
                value_std = summary[metric].get('std', 0.0)

                # Min-max scale to [0, 1]
                if metric in scaling_params:
                    min_val = scaling_params[metric]['min']
                    max_val = scaling_params[metric]['max']

                    if max_val != min_val:
                        scaled_value = (value - min_val) / (max_val - min_val)
                        # Scale the std proportionally
                        scaled_std = value_std / (max_val - min_val)
                    else:
                        scaled_value = 0.5  # If all values are the same
                        scaled_std = 0.0

                    # Invert for metrics where lower is better
                    if direction == 'lower':
                        scaled_value = 1 - scaled_value
                        # std remains the same when inverting

                    scaled_scores.append(scaled_value)
                    metric_stds.append(scaled_std)

        # Calculate average of scaled scores
        if scaled_scores:
            bio_conservation_mean = np.mean(scaled_scores)
            
            # Proper error propagation for mean: std(mean) = sqrt(sum(std_i^2)) / n
            if metric_stds and len(metric_stds) > 0:
                variance_sum = sum(std**2 for std in metric_stds)
                bio_conservation_std = np.sqrt(variance_sum) / len(scaled_scores)
            else:
                bio_conservation_std = 0.0

            # Add to method summary
            summary['test_scib_Bio conservation'] = {
                'mean': bio_conservation_mean,
                'std': bio_conservation_std
            }

    return method_summaries


def compare_methods(metrics_files: Dict[str, str], output_dir: str = "outputs", cancer_type: str = None) -> pd.DataFrame:
    """
    Compare metrics from multiple methods.
    
    Parameters
    ----------
    metrics_files : Dict[str, str]
        Dictionary mapping method names to file paths
    output_dir : str
        Directory to save comparison results (default: figures folder)
        
    Returns
    -------
    pd.DataFrame
        Comparison table with methods as columns and metrics as rows
    """
    # Create output directories
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(f"{output_dir}/images").mkdir(parents=True, exist_ok=True)
    Path(f"{output_dir}/latex").mkdir(parents=True, exist_ok=True)

    # Extract cancer type from the first file path if not provided
    if cancer_type is None and metrics_files:
        first_file_path = list(metrics_files.values())[0]
        cancer_type = extract_cancer_type_from_path(first_file_path)
        print(f"Extracted cancer type: {cancer_type}")

    # Load and process each method's metrics
    method_summaries = {}

    for method_name, file_path in metrics_files.items():
        if method_name.upper() == 'SPATIALPCA':
            continue
        print(f"Processing {method_name}...")
        df = load_metrics_from_csv(file_path)

        if df.empty:
            print(f"Warning: Could not load data for {method_name}")
            continue

        summary = calculate_metrics_summary(df)
        method_summaries[method_name] = summary

    # Calculate Spatial Conservation score for each method
    method_summaries = calculate_spatial_conservation_score(method_summaries)

    # Calculate Batch Correction score for each method
    method_summaries = calculate_batch_correction_score(method_summaries)

    # Calculate Bio Conservation score for each method
    method_summaries = calculate_bio_conservation_score(method_summaries)

    # Create comparison DataFrame
    all_metrics = set()
    for summary in method_summaries.values():
        all_metrics.update(summary.keys())

    # Create comparison table - consolidate _mean and _std metrics
    comparison_data = []

    # Group metrics by their base name (without _mean or _std suffix)
    metric_groups = {}
    for metric in sorted(all_metrics):
        if metric.endswith('_mean') or metric.endswith('_std'):
            # Check if the part before _mean/_std ends with _sample
            base_name = metric[:-5] if metric.endswith('_mean') else metric[:-4]
            if not base_name.endswith('_sample'):
                # This is a metric we want to consolidate
                if base_name not in metric_groups:
                    metric_groups[base_name] = {'mean_metric': None, 'std_metric': None}

                if metric.endswith('_mean'):
                    metric_groups[base_name]['mean_metric'] = metric
                elif metric.endswith('_std'):
                    metric_groups[base_name]['std_metric'] = metric
            else:
                # This metric ends with _sample, keep as separate row
                metric_groups[metric] = {'mean_metric': metric, 'std_metric': None}
        else:
            # Regular metric, keep as separate row
            metric_groups[metric] = {'mean_metric': metric, 'std_metric': None}

    # Create rows for each metric group
    for base_metric, group in metric_groups.items():
        row = {'metric': base_metric}

        for method_name in metrics_files.keys():
            mean_val = None
            std_val = None

            # Get mean value
            if group['mean_metric'] and group['mean_metric'] in method_summaries.get(method_name, {}):
                mean_val = method_summaries[method_name][group['mean_metric']]['mean']

            # Get std value
            if group['std_metric'] and group['std_metric'] in method_summaries.get(method_name, {}):
                # Use the actual std value from the _std metric
                std_val = method_summaries[method_name][group['std_metric']]['mean']
            elif group['mean_metric'] and group['mean_metric'] in method_summaries.get(method_name, {}):
                # Calculate std across folds for the _mean metric
                std_val = method_summaries[method_name][group['mean_metric']]['std']

            if pd.isna(mean_val) or pd.isna(std_val):
                row[f"{method_name}_mean"] = "N/A"
                row[f"{method_name}_std"] = "N/A"
            else:
                row[f"{method_name}_mean"] = f"{mean_val:.4f}"
                row[f"{method_name}_std"] = f"{std_val:.4f}"

        comparison_data.append(row)

    comparison_df = pd.DataFrame(comparison_data)

    # Reorder columns: metric first, then method columns in the order they were found
    metric_cols = ['metric']
    method_cols = [col for col in comparison_df.columns if col != 'metric']
    comparison_df = comparison_df[metric_cols + method_cols]

    # Save comparison table
    comparison_df.to_csv(f"{output_dir}/metrics_comparison.csv", index=False)
    print(f"Comparison table saved to {output_dir}/metrics_comparison.csv")

    return comparison_df





def get_method_name_mapping():
    """Get the global method name mapping for consistent labeling."""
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


def get_preferred_method_order():
    """Get the preferred method order for consistent display (same as ood_gap.py)."""
    return ['PCA', 'FASTMNN', 'HARMONY', 'COMBAT', 'STAGATE', 'SPIRAL', 'SEDR', 'SYSVI', 'SCVI', 'SCVIVA', 'PRECAST']


def order_methods(method_names: List[str]) -> List[str]:
    """Order methods according to preferred order (same as ood_gap.py)."""
    preferred_method_order = get_preferred_method_order()
    ordered_methods = []
    
    # Add methods in preferred order (if they exist)
    for preferred_method in preferred_method_order:
        # Case-insensitive matching with display names
        method_name_mapping = get_method_name_mapping()
        matching_method = None
        for found_method in method_names:
            # Check both the raw name and mapped name
            if (found_method.upper() == preferred_method.upper() or 
                method_name_mapping.get(found_method.upper(), found_method).upper() == 
                method_name_mapping.get(preferred_method.upper(), preferred_method).upper()):
                matching_method = found_method
                break
        
        if matching_method:
            ordered_methods.append(matching_method)
    
    # Add any remaining methods alphabetically
    remaining_methods = [method for method in method_names if method not in ordered_methods]
    remaining_methods.sort()
    ordered_methods.extend(remaining_methods)
    
    return ordered_methods


def clean_metric_name(metric_name):
    """Clean metric names for better readability."""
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

    # Handle other metrics
    if 'pearson per sample' in clean_name.lower():
        clean_name = clean_name.replace('pearson per sample', 'Pearson')
        if 'mean' in clean_name.lower():
            return 'Pearson Mean'
        elif 'p25' in clean_name.lower():
            return 'Pearson P25'
        elif 'p50' in clean_name.lower():
            return 'Pearson P50'
        elif 'p75' in clean_name.lower():
            return 'Pearson P75'
        elif 'p95' in clean_name.lower():
            return 'Pearson P95'

    if 'rmse per sample' in clean_name.lower():
        clean_name = clean_name.replace('rmse per sample', 'RMSE')
        if 'mean' in clean_name.lower():
            return 'RMSE Mean'
        elif 'p25' in clean_name.lower():
            return 'RMSE P25'
        elif 'p50' in clean_name.lower():
            return 'RMSE P50'
        elif 'p75' in clean_name.lower():
            return 'RMSE P75'
        elif 'p95' in clean_name.lower():
            return 'RMSE P95'

    # Handle spatial metrics
    if 'asw score' in clean_name.lower():
        return 'ASW'
    elif 'chaos score' in clean_name.lower():
        return 'CHAOS'
    elif 'morans i' in clean_name.lower():
        return "Moran's I"
    elif 'pas score' in clean_name.lower():
        return 'PAS'
    elif 'spatial coherence score' in clean_name.lower():
        return 'Spatial Coherence Score'
    elif 'spatial conservation' in clean_name.lower():
        return 'Spatial Conservation'
    elif 'scgraph' in clean_name.lower():
        return 'scGraph'

    # Handle classification metrics
    if 'cla bal acc' in clean_name.lower():
        return 'Balanced Accuracy'
    elif 'cla f1 micro' in clean_name.lower():
        return 'F1 Micro'
    elif 'cla f1 weight' in clean_name.lower():
        return 'F1 Weighted'

    # Default: capitalize first letter of each word
    return ' '.join(word.capitalize() for word in clean_name.split())


def create_combined_headline_spatial_plot(headline_df: pd.DataFrame, spatial_df: pd.DataFrame, output_dir: str):
    """Create a combined plot with headline figures on the left and spatial metrics on the right."""
    # Separate spatial coherence score from other spatial metrics
    coherence_data = spatial_df[spatial_df['metric_clean'] == 'Spatial Coherence Score']
    other_spatial_data = spatial_df[spatial_df['metric_clean'] != 'Spatial Coherence Score']

    # Create figure with 1 row and 4 columns: headline figures, spatial metrics, spatial coherence score, legend
    # Use width_ratios to make spatial coherence score half the width and legend smaller
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(28, 8), width_ratios=[1, 1, 0.3, 0.25])

    # Left subplot: Headline figures
    if not headline_df.empty:
        sns.barplot(data=headline_df, x='metric_clean', y='value', hue='method', ax=ax1)
        ax1.set_title('Headline Figures', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Metric', fontsize=12)
        ax1.set_ylabel('Score', fontsize=12)
        ax1.tick_params(axis='x', rotation=45)
        ax1.set_xticklabels(ax1.get_xticklabels(), ha='right')
        ax1.legend().remove()  # Remove individual legend

    # Middle subplot: Other spatial metrics
    if not other_spatial_data.empty:
        sns.barplot(data=other_spatial_data, x='metric_clean', y='value', hue='method', ax=ax2)
        ax2.set_title('Spatial Metrics', fontsize=16, fontweight='bold')
        ax2.set_xlabel('Metric', fontsize=12)
        ax2.set_ylabel('Score', fontsize=12)
        ax2.tick_params(axis='x', rotation=45)
        ax2.set_xticklabels(ax2.get_xticklabels(), ha='right')
        ax2.legend().remove()  # Remove individual legend

    # Third subplot: Spatial coherence score
    if not coherence_data.empty:
        sns.barplot(data=coherence_data, x='metric_clean', y='value', hue='method', ax=ax3)
        ax3.set_title('Spatial Coherence Score', fontsize=16, fontweight='bold')
        ax3.set_xlabel('Metric', fontsize=12)
        ax3.set_ylabel('Spatial Coherence Score', fontsize=12)
        ax3.tick_params(axis='x', rotation=45)
        ax3.set_xticklabels(ax3.get_xticklabels(), ha='right')
        ax3.legend().remove()  # Remove individual legend

    # Right subplot: Single legend
    ax4.axis('off')  # Turn off axes for legend subplot

    # Get the legend from the first plot that has data
    legend_handles = None
    legend_labels = None

    if not headline_df.empty:
        # Get handles and labels from the first plot
        handles, labels = ax1.get_legend_handles_labels()
        legend_handles = handles
        legend_labels = labels
    elif not other_spatial_data.empty:
        handles, labels = ax2.get_legend_handles_labels()
        legend_handles = handles
        legend_labels = labels
    elif not coherence_data.empty:
        handles, labels = ax3.get_legend_handles_labels()
        legend_handles = handles
        legend_labels = labels

    # Create the single legend in the right subplot
    if legend_handles and legend_labels:
        ax4.legend(legend_handles, legend_labels, title='Method', loc='center', fontsize=16, title_fontsize=18,
                  frameon=True, fancybox=True, shadow=True, ncol=1, columnspacing=1.0, handletextpad=0.8)

    # Adjust layout
    plt.tight_layout()

    # Save the combined plot
    filename = f"{output_dir}/images/headline_spatial_combined.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Combined headline and spatial metrics plot saved to {filename}")
    plt.close()


def create_combined_classification_deconvolution_plot(classification_df: pd.DataFrame, deconvolution_df: pd.DataFrame,
                                                   comparison_df: pd.DataFrame, method_names: List[str], output_dir: str):
    """Create a combined plot with classification metrics on the left and deconvolution networks on the right."""
    # Create figure with 1 row and 4 columns: classification, legend, pearson, rmse
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(28, 8), width_ratios=[1, 0.3, 0.8, 0.8])

    # Left subplot: Classification metrics
    if not classification_df.empty:
        sns.barplot(data=classification_df, x='metric_clean', y='value', hue='method', ax=ax1)
        ax1.set_title('Classification Metrics', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Metric', fontsize=12)
        ax1.set_ylabel('Score', fontsize=12)
        ax1.tick_params(axis='x', rotation=45)
        ax1.set_xticklabels(ax1.get_xticklabels(), ha='right')
        ax1.legend().remove()  # Remove individual legend

    # Second subplot: Legend
    ax2.axis('off')  # Turn off axes for legend subplot

    # Get the legend from the first plot
    legend_handles = None
    legend_labels = None

    if not classification_df.empty:
        # Get handles and labels from the first plot
        handles, labels = ax1.get_legend_handles_labels()
        legend_handles = handles
        legend_labels = labels

    # Create the single legend in the second subplot
    if legend_handles and legend_labels:
        ax2.legend(legend_handles, legend_labels, title='Method', loc='center', fontsize=16, title_fontsize=18,
                  frameon=True, fancybox=True, shadow=True, ncol=1, columnspacing=1.0, handletextpad=0.8)

    # Third subplot: Pearson correlation metrics (boxplot)
    if not deconvolution_df.empty:
        pearson_metrics = ['test_pearson_per_sample_q1', 'test_pearson_per_sample_med', 'test_pearson_per_sample_q3']
        # Check if the required metrics exist in the comparison data
        if any(metric in comparison_df['metric'].values for metric in pearson_metrics):
            create_pearson_boxplot(pearson_metrics, comparison_df, method_names, ax3)
            ax3.set_title('Pearson Correlation over Spots', fontsize=16, fontweight='bold')
        else:
            ax3.text(0.5, 0.5, 'Pearson metrics not available', ha='center', va='center', transform=ax3.transAxes)
            ax3.set_title('Pearson Correlation over Spots', fontsize=16, fontweight='bold')

    # Fourth subplot: RMSE metrics (boxplot)
    if not deconvolution_df.empty:
        rmse_metrics = ['test_rmse_per_sample_q1', 'test_rmse_per_sample_med', 'test_rmse_per_sample_q3']
        # Check if the required metrics exist in the comparison data
        if any(metric in comparison_df['metric'].values for metric in rmse_metrics):
            create_rmse_boxplot(rmse_metrics, comparison_df, method_names, ax4)
            ax4.set_title('RMSE over Spots', fontsize=16, fontweight='bold')
        else:
            ax4.text(0.5, 0.5, 'RMSE metrics not available', ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('RMSE over Spots', fontsize=16, fontweight='bold')

    # Adjust layout with tight spacing
    plt.tight_layout()

    # Save the combined plot
    filename = f"{output_dir}/images/classification_deconvolution_combined.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Combined classification and deconvolution plot saved to {filename}")
    plt.close()


def create_bar_plot(plot_df: pd.DataFrame, category_name: str, output_dir: str, cancer_type: str = None):
    """Create a bar plot for the given category."""
    plt.figure(figsize=(12, 8))

    # Create grouped bar plot
    sns.barplot(data=plot_df, x='metric_clean', y='value', hue='method')

    # Create title with cancer type if available
    if cancer_type and cancer_type != 'Unknown':
        plt.title(f'{category_name} Comparison - {cancer_type}', fontsize=16, fontweight='bold')
    else:
        plt.title(f'{category_name} Comparison', fontsize=16, fontweight='bold')

    plt.xlabel('Metric', fontsize=12)
    plt.ylabel('Value', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()

    # Save the plot
    filename = f"{output_dir}/images/{category_name.lower().replace(' ', '_')}_comparison.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"{category_name} comparison saved to {filename}")
    plt.close()


def create_deconvolution_networks_plot(plot_df: pd.DataFrame, comparison_df: pd.DataFrame,
                                     method_names: List[str], output_dir: str):
    """Create box plots for deconvolution networks metrics."""
    # Separate Pearson and RMSE metrics
    pearson_metrics = [m for m in plot_df['metric_clean'].unique() if 'Pearson' in m]
    rmse_metrics = [m for m in plot_df['metric_clean'].unique() if 'RMSE' in m]

    # Create subplots for Pearson and RMSE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    # Plot Pearson metrics using precomputed stats
    if pearson_metrics:
        create_pearson_boxplot(pearson_metrics, comparison_df, method_names, ax1)

    # Plot RMSE metrics using precomputed stats
    if rmse_metrics:
        create_rmse_boxplot(rmse_metrics, comparison_df, method_names, ax2)

    plt.suptitle('Deconvolution Networks Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()

    # Save the plot
    filename = f"{output_dir}/images/deconvolution_networks_comparison.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Deconvolution Networks comparison saved to {filename}")
    plt.close()


def create_pearson_boxplot(pearson_metrics: List[str], comparison_df: pd.DataFrame,
                          method_names: List[str], ax):
    """Create box plot for Pearson correlation metrics."""
    # Collect P25, P50, P75 values for each method
    method_data = {}

    # Define the stats we want to extract (standard versions first)
    stats_of_interest = {
        'q1': 'test_pearson_per_sample_q1',
        'med': 'test_pearson_per_sample_med',
        'q3': 'test_pearson_per_sample_q3',
        'whislo': 'test_pearson_per_sample_whislo',
        'whishi': 'test_pearson_per_sample_whishi'
    }

    for method in method_names:
        method_stats = {}

        # Iterate through stats of interest
        for stat_name, metric_name in stats_of_interest.items():
            if metric_name in comparison_df['metric'].values:
                row = comparison_df[comparison_df['metric'] == metric_name]
                if len(row) > 0:
                    value = row[f"{method}_mean"].iloc[0]
                    if value != "N/A":
                        try:
                            method_stats[stat_name] = float(value)
                        except:
                            pass

        # Only add method if we have the essential stats (q1, med, q3)
        if all(key in method_stats for key in ['q1', 'med', 'q3']):
            # Use whiskers if available, otherwise fall back to quartiles
            method_stats['whislo'] = method_stats.get('whislo', method_stats['q1'])
            method_stats['whishi'] = method_stats.get('whishi', method_stats['q3'])
            method_data[method] = method_stats

    # Create box plots - one box per method
    box_stats = []
    labels = []
    colors = []

    # Use global method name mapping
    method_name_mapping = get_method_name_mapping()

    # Use seaborn husl palette to match other plots
    distinct_colors = sns.color_palette("husl", len(method_names))

    for i, method in enumerate(method_names):
        if method in method_data:  # Only create box if we have data
            data = method_data[method]
            boxprops = {
                'whislo': data['whislo'],  # Lower whisker
                'q1': data['q1'],          # First quartile
                'med': data['med'],        # Median
                'q3': data['q3'],          # Third quartile
                'whishi': data['whishi'],  # Upper whisker
                'fliers': []               # outliers
            }
            box_stats.append(boxprops)
            labels.append(method_name_mapping.get(method, method))
            colors.append(distinct_colors[i])

    boxes = ax.bxp(box_stats, patch_artist=True, showfliers=False)

    # Set colors and make median lines darker
    for patch, color in zip(boxes['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Make median lines darker
    for median in boxes['medians']:
        median.set_color('black')
        median.set_linewidth(2)

    # Set the labels manually - fix alignment
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)

    ax.set_title('Pearson Correlation Metrics', fontsize=14, fontweight='bold')
    ax.set_xlabel('Method', fontsize=12)
    ax.set_ylabel('Pearson Correlation', fontsize=12)
    ax.tick_params(axis='x', rotation=45)


def create_rmse_boxplot(rmse_metrics: List[str], comparison_df: pd.DataFrame,
                       method_names: List[str], ax):
    """Create box plot for RMSE metrics."""
    # Collect P25, P50, P75 values for each method
    method_data = {}

    # Define the stats we want to extract (standard versions first)
    stats_of_interest = {
        'q1': 'test_rmse_per_sample_q1',
        'med': 'test_rmse_per_sample_med',
        'q3': 'test_rmse_per_sample_q3',
        'whislo': 'test_rmse_per_sample_whislo',
        'whishi': 'test_rmse_per_sample_whishi'
    }

    for method in method_names:
        method_stats = {}

        # Iterate through stats of interest
        for stat_name, metric_name in stats_of_interest.items():
            if metric_name in comparison_df['metric'].values:
                row = comparison_df[comparison_df['metric'] == metric_name]
                if len(row) > 0:
                    value = row[f"{method}_mean"].iloc[0]
                    if value != "N/A":
                        try:
                            method_stats[stat_name] = float(value)
                        except:
                            pass

        # Only add method if we have the essential stats (q1, med, q3)
        if all(key in method_stats for key in ['q1', 'med', 'q3']):
            # Use whiskers if available, otherwise fall back to quartiles
            method_stats['whislo'] = method_stats.get('whislo', method_stats['q1'])
            method_stats['whishi'] = method_stats.get('whishi', method_stats['q3'])
            method_data[method] = method_stats

    # Create box plots - one box per method
    box_stats = []
    labels = []
    colors = []

    # Use global method name mapping
    method_name_mapping = get_method_name_mapping()

    # Use seaborn husl palette to match other plots
    distinct_colors = sns.color_palette("husl", len(method_names))

    for i, method in enumerate(method_names):
        if method in method_data:  # Only create box if we have data
            data = method_data[method]
            boxprops = {
                'whislo': data['whislo'],  # Lower whisker
                'q1': data['q1'],          # First quartile
                'med': data['med'],        # Median
                'q3': data['q3'],          # Third quartile
                'whishi': data['whishi'],  # Upper whisker
                'fliers': []               # outliers
            }
            box_stats.append(boxprops)
            labels.append(method_name_mapping.get(method, method))
            colors.append(distinct_colors[i])

    boxes = ax.bxp(box_stats, patch_artist=True, showfliers=False)

    # Set colors and make median lines darker
    for patch, color in zip(boxes['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    # Make median lines darker
    for median in boxes['medians']:
        median.set_color('black')
        median.set_linewidth(2)

    # Set the labels manually - fix alignment
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)

    ax.set_title('RMSE Metrics', fontsize=14, fontweight='bold')
    ax.set_xlabel('Method', fontsize=12)
    ax.set_ylabel('RMSE', fontsize=12)
    ax.tick_params(axis='x', rotation=45)


def create_cross_cohort_ranking_summary(cohort_dirs: List[str], output_dir: str):
    """
    Create a comprehensive ranking summary across all cohorts.
    
    This visualization aggregates rankings from multiple cohorts and shows
    average performance for each method across different metric categories.
    
    Parameters
    ----------
    cohort_dirs : List[str]
        List of directories containing metrics_comparison.csv files for each cohort
    output_dir : str
        Output directory for the summary figure
    """
    import os
    from pathlib import Path
    
    # Define metric categories (in preferred display order)
    metric_categories = {
        'Batch Correction': 'test_scib_Batch correction',
        'Bio Conservation': 'test_scib_Bio conservation', 
        'Spatial Conservation': 'Spatial Conservation',
    }
    
    # Get method name mapping and preferred order
    method_name_mapping = get_method_name_mapping()
    preferred_method_order = get_preferred_method_order()
    
    # Collect rankings from all cohorts
    all_rankings = {cat: {} for cat in metric_categories.keys()}
    cohort_names = []
    
    for cohort_dir in cohort_dirs:
        metrics_file = Path(cohort_dir) / "metrics_comparison.csv"
        if not metrics_file.exists():
            print(f"Warning: {metrics_file} not found, skipping...")
            continue
            
        cohort_name = Path(cohort_dir).name
        cohort_names.append(cohort_name)
        
        # Read metrics comparison file
        df = pd.read_csv(metrics_file)
        
        # Extract method names from column names
        method_cols = [col.replace('_mean', '') for col in df.columns if col.endswith('_mean')]
        
        # Filter out "Spatial PCA" method (case-insensitive, handle variations)
        method_cols = [m for m in method_cols if m.upper().replace(' ', '') != 'SPATIALPCA_R']
        
        # Calculate rankings for each category
        for category, metrics in metric_categories.items():
            if isinstance(metrics, str):
                metrics = [metrics]
            
            # Calculate average rank across metrics in this category
            category_ranks = []
            for metric in metrics:
                metric_row = df[df['metric'] == metric]
                if metric_row.empty:
                    continue
                    
                # Get values for all methods
                values = []
                for method in method_cols:
                    mean_col = f"{method}_mean"
                    if mean_col in df.columns:
                        val = metric_row.iloc[0][mean_col]
                        if val != "N/A":
                            try:
                                values.append((method, float(val)))
                            except:
                                pass
                
                if not values:
                    continue
                
                # Rank methods (higher is better for all our aggregate metrics)
                values_sorted = sorted(values, key=lambda x: x[1], reverse=True)
                ranks = {method: rank for rank, (method, _) in enumerate(values_sorted, 1)}
                category_ranks.append(ranks)
            
            # Average ranks across metrics in category
            if category_ranks:
                for method in method_cols:
                    method_ranks = [r.get(method, None) for r in category_ranks if method in r]
                    if method_ranks:
                        avg_rank = np.mean(method_ranks)
                        if method not in all_rankings[category]:
                            all_rankings[category][method] = []
                        all_rankings[category][method].append(avg_rank)
    
    # Calculate average rankings across all cohorts
    avg_rankings_matrix = []
    methods_list = []
    categories_list = list(metric_categories.keys())
    
    # Create category display name mapping
    category_display_names = {
        'Batch Correction': 'scIB Batch',
        'Bio Conservation': 'scIB Bio',
        'Spatial Conservation': 'Spatial Conservation'
    }
    
    # Get unique list of methods across all cohorts
    all_methods = set()
    for category_data in all_rankings.values():
        all_methods.update(category_data.keys())
    
    # Order methods according to preferred order (same as ood_gap.py)
    methods_list = []
    for preferred_method in preferred_method_order:
        # Case-insensitive matching
        for found_method in all_methods:
            if found_method.upper() == preferred_method.upper():
                methods_list.append(found_method)
                break
    
    # Add any remaining methods alphabetically
    remaining_methods = [method for method in all_methods if method not in methods_list]
    remaining_methods.sort()
    methods_list.extend(remaining_methods)
    
    # Build ranking matrix
    for method in methods_list:
        row = []
        for category in categories_list:
            if method in all_rankings[category] and all_rankings[category][method]:
                avg_rank = np.mean(all_rankings[category][method])
                row.append(avg_rank)
            else:
                row.append(np.nan)
        avg_rankings_matrix.append(row)
    
    # Create DataFrame with display names
    display_methods = [method_name_mapping.get(m, m) for m in methods_list]
    display_categories = [category_display_names.get(cat, cat) for cat in categories_list]
    rankings_df = pd.DataFrame(avg_rankings_matrix, 
                              index=display_methods, 
                              columns=display_categories)
    
    # Ensure DataFrame has numeric dtype (convert object dtype to float)
    # This handles cases where all values are NaN or data is missing
    for col in rankings_df.columns:
        rankings_df[col] = pd.to_numeric(rankings_df[col], errors='coerce')
    
    # Check if we have any valid data
    if rankings_df.empty or rankings_df.isna().all().all():
        print("Warning: No valid ranking data found across cohorts. Cannot generate heatmap.")
        return pd.DataFrame()
    
    # Transpose DataFrame for horizontal orientation: methods on x-axis, categories on y-axis
    rankings_df_transposed = rankings_df.T
    
    # Create the visualization - single heatmap (wider for horizontal layout)
    fig, ax_heatmap = plt.subplots(figsize=(16, 6))
    
    # Create custom annotations with relative ranking per category
    # Now categories are rows and methods are columns
    annot_array = np.empty(rankings_df_transposed.shape, dtype=object)
    
    # For each row (category), determine relative ranks
    for i in range(rankings_df_transposed.shape[0]):
        # Get all values in this row and sort them
        row_values = []
        for j in range(rankings_df_transposed.shape[1]):
            val = rankings_df_transposed.iloc[i, j]
            if not pd.isna(val):
                row_values.append((j, val))
        
        # Sort by value (lower is better)
        row_values_sorted = sorted(row_values, key=lambda x: x[1])
        
        # Assign relative ranks
        relative_ranks = {}
        for rel_rank, (j, val) in enumerate(row_values_sorted, 1):
            relative_ranks[j] = rel_rank
    
        # Create annotations with symbols based on relative rank
        for j in range(rankings_df_transposed.shape[1]):
            val = rankings_df_transposed.iloc[i, j]
            if not pd.isna(val):
                rel_rank = relative_ranks.get(j, None)
                if rel_rank is not None:
                    # Add symbol for top 3 within this category
                    if rel_rank == 1:
                        symbol = "★"  # Star for 1st place in category
                    elif rel_rank == 2:
                        symbol = "☆"  # Hollow star for 2nd place
                    elif rel_rank == 3:
                        symbol = "•"  # Bullet for 3rd place
                    else:
                        symbol = ""
                    annot_array[i, j] = f"{val:.2f}\n{symbol}" if symbol else f"{val:.2f}"
                else:
                    annot_array[i, j] = f"{val:.2f}"
            else:
                annot_array[i, j] = ""
    
    # Plot heatmap with Red-Yellow-Green reversed (green=best, red=worst)
    sns.heatmap(rankings_df_transposed, annot=annot_array, fmt='', cmap='RdYlGn_r',
                cbar_kws={'label': 'Average Rank (lower is better)'}, ax=ax_heatmap,
                linewidths=1.5, linecolor='white', vmin=1, vmax=len(methods_list),
                annot_kws={'fontsize': 14, 'fontweight': 'bold'})
    
    ax_heatmap.set_title(f'Average Rankings Across {len(cohort_names)} Cohorts ({", ".join([c.title() for c in cohort_names])})',
                        fontsize=16, fontweight='bold', pad=20)
    ax_heatmap.set_xlabel('Method', fontsize=13, fontweight='bold')
    ax_heatmap.set_ylabel('Metric Category', fontsize=13, fontweight='bold')
    ax_heatmap.tick_params(axis='x', labelsize=16, rotation=45)
    ax_heatmap.tick_params(axis='y', labelsize=12, rotation=0)
    # Set horizontal alignment and bold font for x-axis labels after rotation
    plt.setp(ax_heatmap.get_xticklabels(), ha='right', fontweight='bold')
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(f"{output_dir}/images", exist_ok=True)
    filename = f"{output_dir}/images/cross_cohort_ranking_summary.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n{'='*60}")
    print(f"Cross-cohort ranking summary saved to {filename}")
    print(f"{'='*60}\n")
    plt.close()
    
    # Also save rankings as CSV
    csv_filename = f"{output_dir}/cross_cohort_ranking_summary.csv"
    rankings_df.to_csv(csv_filename)
    print(f"Cross-cohort rankings CSV saved to {csv_filename}")
    
    return rankings_df


def create_spatial_metrics_plot(plot_df: pd.DataFrame, category_name: str, output_dir: str, cancer_type: str = None):
    """Create a bar plot for spatial metrics with subplots for spatial coherence score."""
    # Separate spatial coherence score from other metrics
    coherence_data = plot_df[plot_df['metric_clean'] == 'Spatial Coherence Score']
    other_data = plot_df[plot_df['metric_clean'] != 'Spatial Coherence Score']

    if other_data.empty and coherence_data.empty:
        print(f"No valid data for {category_name}")
        return

    # Create subplot layout: 1 row, 2 columns (horizontal)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), width_ratios=[3, 1])

    # Plot other spatial metrics on the left subplot
    if not other_data.empty:
        sns.barplot(data=other_data, x='metric_clean', y='value', hue='method', ax=ax1)
        ax1.set_ylabel('Score', fontsize=12)
        ax1.set_xlabel('Metric', fontsize=12)
        ax1.set_title('Spatial Metrics', fontsize=14, fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        ax1.legend(title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')

    # Plot spatial coherence score on the right subplot
    if not coherence_data.empty:
        sns.barplot(data=coherence_data, x='metric_clean', y='value', hue='method', ax=ax2)
        ax2.set_ylabel('Spatial Coherence Score', fontsize=12)
        ax2.set_xlabel('Metric', fontsize=12)
        ax2.set_title('Spatial Coherence Score', fontsize=14, fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        ax2.legend(title='Method', bbox_to_anchor=(1.05, 1), loc='upper left')

    # Set overall title with cancer type if available
    if cancer_type and cancer_type != 'Unknown':
        fig.suptitle(f'{category_name} Comparison - {cancer_type}', fontsize=16, fontweight='bold')
    else:
        fig.suptitle(f'{category_name} Comparison', fontsize=16, fontweight='bold')

    # Adjust layout
    plt.tight_layout()

    # Save the plot
    filename = f"{output_dir}/images/{category_name.lower().replace(' ', '_')}_comparison.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"{category_name} comparison saved to {filename}")
    plt.close()


def create_radar_chart(plot_df: pd.DataFrame, category_name: str, output_dir: str, cancer_type: str = None):
    """Create a hexagonal radar chart for comparing metrics across methods."""
    if plot_df.empty:
        print(f"No valid data for {category_name} radar chart")
        return

    # Get unique metrics and methods
    metrics = plot_df['metric_clean'].unique()
    methods_unordered = plot_df['method'].unique()
    
    # Order methods according to preferred order (same as ood_gap.py)
    methods = order_methods(list(methods_unordered))

    if len(methods) < 3:
        print(f"Need at least 3 methods for radar chart, got {len(methods)}")
        return

    # Number of variables (methods on axes)
    N = len(methods)

    # Create angles for each method (hexagonal layout)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle

    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))

    # Get colors for metrics
    colors = sns.color_palette("husl", len(metrics))

    # Plot each metric
    for i, metric in enumerate(metrics):
        metric_data = plot_df[plot_df['metric_clean'] == metric]
        values = []

        # Get values for each method in order
        for method in methods:
            method_data = metric_data[metric_data['method'] == method]
            if not method_data.empty:
                values.append(method_data['value'].iloc[0])
            else:
                values.append(0)

        values += values[:1]  # Complete the circle

        # Plot the radar line
        ax.plot(angles, values, 'o-', linewidth=3, label=metric, color=colors[i], markersize=8)
        # Fill the area
        ax.fill(angles, values, alpha=0.25, color=colors[i])

    # Set the labels (methods on axes)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(methods, fontsize=12, fontweight='bold')

    # Set y-axis limits (normalize to 0-1 if needed)
    max_val = plot_df['value'].max()
    min_val = plot_df['value'].min()
    if max_val > 1 or min_val < 0:
        ax.set_ylim(0, max_val * 1.1)
    else:
        ax.set_ylim(0, 1)

    # Add grid
    ax.grid(True, alpha=0.3)

    # Add legend
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=12)

    # Add title with cancer type if available
    if cancer_type and cancer_type != 'Unknown':
        plt.title(f'{category_name} Radar Chart - {cancer_type}', size=20, y=1.08, fontweight='bold')
    else:
        plt.title(f'{category_name} Radar Chart', size=20, y=1.08, fontweight='bold')

    plt.tight_layout()

    # Save the plot
    filename = f"{output_dir}/images/{category_name.lower().replace(' ', '_')}_radar_chart.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"{category_name} radar chart saved to {filename}")
    plt.close()


def create_radar_chart_by_category(plot_df: pd.DataFrame, category_name: str, output_dir: str, cancer_type: str = None):
    """Create a radar chart grouped by method categories (Linear, Graph, Probabilistic)."""
    if plot_df.empty:
        print(f"No valid data for {category_name} category radar chart")
        return
    
    # Define method categories (same as ood_gap.py)
    method_categories = {
        'Linear': ['PCA', 'ComBat', 'Harmony', 'fastMNN'],
        'Graph': ['SEDR', 'STAGATE', 'SPIRAL'],
        'Probabilistic': ['scVI', 'scVIVA', 'sysVI', 'PRECAST']
    }
    
    # Function to get category for a method
    def get_method_category(method: str) -> str:
        for category, methods in method_categories.items():
            if method in methods:
                return category
        return 'Other'
    
    # Add category column to dataframe
    plot_df = plot_df.copy()
    plot_df['category'] = plot_df['method'].apply(get_method_category)
    
    # Filter out 'Other' category
    plot_df = plot_df[plot_df['category'] != 'Other']
    
    if plot_df.empty:
        print(f"No categorized methods found for {category_name} category radar chart")
        return
    
    # Get unique metrics and categories
    metrics = plot_df['metric_clean'].unique()
    categories = ['Linear', 'Graph', 'Probabilistic']  # Fixed order
    
    # Aggregate by category (mean of all methods in each category)
    aggregated_data = []
    for metric in metrics:
        metric_data = plot_df[plot_df['metric_clean'] == metric]
        for category in categories:
            category_data = metric_data[metric_data['category'] == category]
            if not category_data.empty:
                avg_value = category_data['value'].mean()
                aggregated_data.append({
                    'metric_clean': metric,
                    'category': category,
                    'value': avg_value
                })
    
    if not aggregated_data:
        print(f"No valid aggregated data for {category_name} category radar chart")
        return
    
    agg_df = pd.DataFrame(aggregated_data)
    
    # Number of variables (categories on axes)
    N = len(categories)
    
    # Create angles for each category
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]  # Complete the circle
    
    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
    
    # Get colors for metrics
    colors = sns.color_palette("husl", len(metrics))
    
    # Plot each metric
    for i, metric in enumerate(metrics):
        metric_data = agg_df[agg_df['metric_clean'] == metric]
        values = []
        
        # Get values for each category in order
        for category in categories:
            category_data = metric_data[metric_data['category'] == category]
            if not category_data.empty:
                values.append(category_data['value'].iloc[0])
            else:
                values.append(0)
        
        values += values[:1]  # Complete the circle
        
        # Plot the radar line
        ax.plot(angles, values, 'o-', linewidth=3, label=metric, color=colors[i], markersize=8)
        # Fill the area
        ax.fill(angles, values, alpha=0.25, color=colors[i])
    
    # Set the labels (categories on axes)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=14, fontweight='bold')
    
    # Set y-axis limits
    max_val = agg_df['value'].max()
    min_val = agg_df['value'].min()
    if max_val > 1 or min_val < 0:
        ax.set_ylim(0, max_val * 1.1)
    else:
        ax.set_ylim(0, 1)
    
    # Add grid
    ax.grid(True, alpha=0.3)
    
    # Add legend
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=12)
    
    # Add title with cancer type if available
    if cancer_type and cancer_type != 'Unknown':
        plt.title(f'{category_name} by Method Category - {cancer_type}', size=20, y=1.08, fontweight='bold')
    else:
        plt.title(f'{category_name} by Method Category', size=20, y=1.08, fontweight='bold')
    
    plt.tight_layout()
    
    # Save the plot
    filename = f"{output_dir}/images/{category_name.lower().replace(' ', '_')}_radar_chart_by_category.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"{category_name} category radar chart saved to {filename}")
    plt.close()


def create_latex_table(comparison_df: pd.DataFrame, category_name: str, metrics: List[str],
                      method_names: List[str], output_dir: str):
    """Create a LaTeX table for a specific metric category."""
    if not metrics:
        print(f"No metrics provided for {category_name}")
        return

    # Get method name mapping
    method_name_mapping = get_method_name_mapping()

    # Filter available metrics
    available_metrics = [m for m in metrics if m in comparison_df['metric'].values]

    if not available_metrics:
        print(f"No available metrics for {category_name}")
        return

    # Start LaTeX table
    latex_content = []
    latex_content.append(f"% {category_name} Metrics Table")
    latex_content.append("\\begin{table}[htbp]")
    latex_content.append("\\centering")
    latex_content.append("\\begin{tabular}{l" + "c" * len(available_metrics) + "}")
    latex_content.append("\\hline")

    # Header row with metric names
    header = "Method"
    for metric in available_metrics:
        clean_name = clean_metric_name(metric)
        header += f" & {clean_name}"
    header += " \\\\"
    latex_content.append(header)
    latex_content.append("\\hline")

    # Data rows for each method
    for method in method_names:
        row = method_name_mapping.get(method, method)
        for metric in available_metrics:
            mean_col = f"{method}_mean"
            if mean_col in comparison_df.columns:
                metric_row = comparison_df[comparison_df['metric'] == metric]
                if not metric_row.empty:
                    mean_val = metric_row[mean_col].iloc[0]
                    if mean_val != "N/A":
                        try:
                            # Format to 4 decimal places
                            formatted_val = f"{float(mean_val):.4f}"
                            row += f" & {formatted_val}"
                        except:
                            row += f" & {mean_val}"
                    else:
                        row += " & N/A"
                else:
                    row += " & N/A"
            else:
                row += " & N/A"
        row += " \\\\"
        latex_content.append(row)

    # End table
    latex_content.append("\\hline")
    latex_content.append("\\end{tabular}")
    latex_content.append(f"\\caption{{{category_name} metrics comparison across integration methods.}}")
    latex_content.append(f"\\label{{tab:{category_name.lower().replace(' ', '_')}}}")
    latex_content.append("\\end{table}")

    # Save table-only file
    filename = f"{output_dir}/latex/{category_name.lower().replace(' ', '_')}_table.tex"
    with open(filename, 'w') as f:
        f.write('\n'.join(latex_content))

    print(f"{category_name} LaTeX table saved to {filename}")

    return latex_content


def create_combined_embedding_plots(output_dir, method_names, method_name_mapping, original_output_path=None):
    """
    Create a combined plot showing embedding visualizations for all methods.
    
    Parameters
    ----------
    output_dir : Path
        Output directory for saving the combined plot
    method_names : list
        List of method names
    method_name_mapping : dict
        Mapping from method names to display names
    original_output_path : Path, optional
        Original path to the output directory containing the data
    """
    from PIL import Image

    # Find the base directory containing all method folders
    if original_output_path is not None:
        base_dir = original_output_path
    else:
        # Fallback: try to construct the path
        base_dir = output_dir.parent.parent.parent.parent / "outputs" / output_dir.name

    # Check if embedding plots exist for each method
    available_methods = []
    cell_type_images = []
    sample_id_images = []

    for method in method_names:
        # Look for the embedding plots in the method's fold_0/plots directory
        # Convert method name to lowercase to match the directory structure
        method_lower = method.lower()

        # Find the actual directory by searching for integration_{method}_{cancer_type} pattern
        method_dir_found = None
        if base_dir.exists():
            # Search for directories matching the pattern
            for item in base_dir.iterdir():
                if item.is_dir():
                    dir_name = item.name
                    if dir_name.startswith(f"integration_{method_lower}_"):
                        method_dir_found = item / "fold_0" / "plots"
                        break

        if method_dir_found and method_dir_found.exists():
            cell_type_file = method_dir_found / "integrated_embedding_dominant_cell_type.png"
            sample_id_file = method_dir_found / "integrated_embedding_sample_id.png"

            if cell_type_file.exists() and sample_id_file.exists():
                available_methods.append(method)
                cell_type_images.append(str(cell_type_file))
                sample_id_images.append(str(sample_id_file))
            else:
                print(f"Warning: Embedding plots not found for method {method} in {method_dir_found}")
        else:
            print(f"Warning: Method directory not found for {method} in {base_dir}")

    if not available_methods:
        print("No embedding plots found for any method")
        return

    def crop_legend_and_title(img, is_cell_type=False):
        """Crop out the legend and title text from an image."""
        # Convert to numpy array for processing
        img_array = np.array(img)

        # Get image dimensions
        height, width = img_array.shape[:2]

        # Estimate legend width - crop more for cell-type plots
        if is_cell_type:
            legend_width_estimate = int(width * 0.25)  # 30% of width for cell-type
        else:
            legend_width_estimate = int(width * 0.2)  # 20% of width for sample ID

        # Estimate title height (typically 5-10% of image height on the top)
        title_height_estimate = int(height * 0.07)  # 7% of height

        # Crop the image to remove the right side (legend area) and top (title area)
        cropped_img = img.crop((0, title_height_estimate, width - legend_width_estimate, height))

        return cropped_img

    # Load original images for cropping
    cell_type_original_imgs = [Image.open(img_path) for img_path in cell_type_images]
    sample_id_original_imgs = [Image.open(img_path) for img_path in sample_id_images]

    # Crop images (remove legend and title)
    cell_type_imgs = [crop_legend_and_title(img.copy(), is_cell_type=True) for img in cell_type_original_imgs]
    sample_id_imgs = [crop_legend_and_title(img.copy(), is_cell_type=False) for img in sample_id_original_imgs]

    # Extract legend portions from the first cell type and sample ID images
    def extract_legend(img, is_cell_type=False):
        """Extract just the legend portion from an image."""
        img_array = np.array(img)
        height, width = img_array.shape[:2]

        # Estimate legend width - same as what we cropped
        if is_cell_type:
            legend_width_estimate = int(width * 0.25)  # 25% of width for cell-type
        else:
            legend_width_estimate = int(width * 0.2)  # 20% of width for sample ID

        # Estimate title height (typically 5-10% of image height on the top)
        title_height_estimate = int(height * 0.07)  # 7% of height

        # Extract the legend portion (right side, excluding title area)
        legend_img = img.crop((width - legend_width_estimate, title_height_estimate, width, height))

        return legend_img

    # Extract legends from the first images of each type
    cell_type_legend = extract_legend(cell_type_original_imgs[0], is_cell_type=True)
    sample_id_legend = extract_legend(sample_id_original_imgs[0], is_cell_type=False)

    # Get dimensions from the first image
    img_width, img_height = cell_type_imgs[0].size

    # Create the combined figure with 2 rows and 4 columns + 1 column for legends
    n_methods = len(available_methods)
    n_cols = 4
    n_rows = 2

    # Calculate how many rows we need for the methods
    n_method_rows = (n_methods + n_cols - 1) // n_cols  # Ceiling division

    # Create figure with 2 rows (cell type and sample ID) and method rows × 5 columns (4 for plots + 1 for legends)
    fig, axes = plt.subplots(n_rows * n_method_rows, n_cols + 1,
                            figsize=(img_width * (n_cols + 1) / 100, img_height * n_method_rows * 2 / 100))

    # If only one method row, ensure axes is 2D
    if n_method_rows == 1:
        axes = axes.reshape(n_rows, n_cols + 1)

    # Plot cell type embeddings (top rows)
    for i, (method, img) in enumerate(zip(available_methods, cell_type_imgs)):
        row_idx = i // n_cols
        col_idx = i % n_cols
        axes[row_idx, col_idx].imshow(img)
        axes[row_idx, col_idx].set_title(method_name_mapping.get(method, method), fontsize=16, fontweight='bold')
        axes[row_idx, col_idx].axis('off')

    # Plot sample ID embeddings (bottom rows)
    for i, (method, img) in enumerate(zip(available_methods, sample_id_imgs)):
        row_idx = (i // n_cols) + n_method_rows
        col_idx = i % n_cols
        axes[row_idx, col_idx].imshow(img)
        axes[row_idx, col_idx].set_title(method_name_mapping.get(method, method), fontsize=16, fontweight='bold')
        axes[row_idx, col_idx].axis('off')

    # Add legends to the rightmost column spanning full height of their sections
    legend_col = n_cols  # Index of the rightmost column

    # Create a merged subplot for cell type legend spanning the top n_method_rows
    # Remove the individual subplots in the legend column for cell type section
    for row in range(n_method_rows):
        axes[row, legend_col].remove()

    # Create a single subplot for cell type legend spanning the full height of cell type section
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(n_rows * n_method_rows, n_cols + 1, figure=fig)

    cell_type_legend_ax = fig.add_subplot(gs[0:n_method_rows, legend_col])
    cell_type_legend_ax.imshow(cell_type_legend)
    cell_type_legend_ax.set_title('Cell Type Legend', fontsize=16, fontweight='bold')
    cell_type_legend_ax.axis('off')

    # Create a merged subplot for sample ID legend spanning the bottom n_method_rows
    # Remove the individual subplots in the legend column for sample ID section
    for row in range(n_method_rows, n_rows * n_method_rows):
        axes[row, legend_col].remove()

    # Create a single subplot for sample ID legend spanning the full height of sample ID section
    sample_id_legend_ax = fig.add_subplot(gs[n_method_rows:n_rows * n_method_rows, legend_col])
    sample_id_legend_ax.imshow(sample_id_legend)
    sample_id_legend_ax.set_title('Sample ID Legend', fontsize=16, fontweight='bold')
    sample_id_legend_ax.axis('off')

    # Add horizontal rule between cell type and sample ID plots
    # Calculate the position for the rule (between the two sections)
    rule_y = 0.5  # Middle of the figure
    fig.add_artist(plt.Line2D([0.05, 0.95], [rule_y, rule_y], color='black', linewidth=2, alpha=0.7, transform=fig.transFigure))

    # Add row labels
    # Calculate positions for the labels
    cell_type_y = 0.5 + 0.5 / n_method_rows
    sample_id_y = 0.5 - 0.5 / n_method_rows

    fig.text(0.02, cell_type_y, 'Cell Type', fontsize=18, fontweight='bold', rotation=90, ha='center', va='center')
    fig.text(0.02, sample_id_y, 'Sample ID', fontsize=18, fontweight='bold', rotation=90, ha='center', va='center')

    # Adjust layout
    plt.tight_layout()
    plt.subplots_adjust(left=0.08)  # Make room for row labels

    # Create figure directory if it doesn't exist
    figure_dir = output_dir / "images"
    figure_dir.mkdir(exist_ok=True)

    # Save the combined plot
    output_path = figure_dir / "combined_embedding_plots.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Combined embedding plots saved to: {output_path}")

    # Clean up
    for img in cell_type_imgs + sample_id_imgs + cell_type_original_imgs + sample_id_original_imgs:
        img.close()
    cell_type_legend.close()
    sample_id_legend.close()


def main():
    """Main function to run the comparison."""
    parser = argparse.ArgumentParser(description='Compare metrics from different integration methods')
    parser.add_argument('--metrics_dir', required=True, help='Path to the output directory containing experiment results')
    parser.add_argument('--output_dir', default='outputs', help='Output directory for comparison results (default: outputs)')

    args = parser.parse_args()

    # Find all metric files from the output directory
    metrics_files = find_metric_files(args.metrics_dir)

    if not metrics_files:
        print("No metric files found. Exiting.")
        return

    print("Starting metrics comparison...")
    print(f"Comparing {', '.join(metrics_files.keys())}")

    # Run comparison
    comparison_df = compare_methods(metrics_files, args.output_dir)

    # Print summary
    print("\n" + "="*50)
    print("COMPARISON SUMMARY")
    print("="*50)

    # Print key metrics comparison
    key_metrics = [
        'test_scib_Total',
        'test_scib_Batch correction',
        'test_scib_Bio conservation',
        'test_scib_Graph connectivity',
        'test_scib_Silhouette batch',
        'test_scib_Silhouette label',
        'asw_score',
        'chaos_score',
        'morans_i',
        'pas_score',
        'scGraph'
    ]

    for metric in key_metrics:
        if metric in comparison_df['metric'].values:
            print(f"\n{metric}:")
            row = comparison_df[comparison_df['metric'] == metric].iloc[0]
            for method_name in metrics_files.keys():
                mean_col = f"{method_name}_mean"
                std_col = f"{method_name}_std"
                if mean_col in comparison_df.columns:
                    mean_val = row[mean_col]
                    std_val = row[std_col]
                    print(f"  {method_name}: {mean_val} ± {std_val}")

    print(f"\nResults saved to: {args.output_dir}/")
    print("Files generated:")
    print("  - outputs/metrics_comparison.csv")
    print("  - outputs/headline_figures_comparison.png")
    print("  - outputs/batch_correction_comparison.png")
    print("  - outputs/bio_conservation_comparison.png")
    print("  - outputs/spatial_metrics_comparison.png")
    print("  - outputs/deconvolution_networks_comparison.png")
    print("  - outputs/scib_heatmap.png")


if __name__ == "__main__":
    # Example usage (uncomment to run directly)
    # output_dir = "st_benchmark/outputs/2025-08-26/10-45-38"
    # metrics_files = find_metric_files(output_dir)
    # comparison_df = compare_methods(metrics_files, "figures")

    main()
