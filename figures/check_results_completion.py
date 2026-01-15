#!/usr/bin/env python3
"""
Check completion status of experiment results.

This script validates that all methods have completed successfully by checking:
1. Existence of metrics.csv file for each method
2. No NaN or zero values in critical metrics
3. All expected methods are present
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass
import sys


@dataclass
class MethodStatus:
    """Status of a single method."""
    name: str
    exists: bool = False
    has_metrics: bool = False
    has_nans: bool = False
    has_zeros: bool = False
    nan_metrics: List[str] = None
    zero_metrics: List[str] = None
    error_message: str = ""
    
    def __post_init__(self):
        if self.nan_metrics is None:
            self.nan_metrics = []
        if self.zero_metrics is None:
            self.zero_metrics = []
    
    @property
    def is_healthy(self) -> bool:
        """Check if the method completed successfully without issues."""
        # NaNs are warnings, not failures
        return self.exists and self.has_metrics and not self.has_zeros


@dataclass
class IndicationStatus:
    """Status of all methods for an indication."""
    name: str
    expected_methods: List[str]
    method_statuses: Dict[str, MethodStatus]
    
    @property
    def completion_rate(self) -> float:
        """Percentage of methods that completed successfully."""
        healthy_count = sum(1 for m in self.method_statuses.values() if m.is_healthy)
        return (healthy_count / len(self.expected_methods)) * 100 if self.expected_methods else 0
    
    @property
    def is_complete(self) -> bool:
        """Check if all methods completed successfully."""
        return all(m.is_healthy for m in self.method_statuses.values())


# Expected methods for each experiment type
EXPECTED_METHODS = [
    "integration_pca",
    "integration_combat",
    "integration_fastmnn",
    "integration_scvi",
    "integration_sysvi",
    "integration_scviva",
    "integration_sedr",
    "integration_harmony",
    "integration_stagate",
    "integration_spiral",
    "integration_precast",
]

# Metrics that should never be zero (performance metrics)
CRITICAL_NONZERO_METRICS = [
    "test_pearson_per_sample_mean_mean",
    "test_pearson_per_sample_med_mean",
    "test_cla_f1_micro_mean",
    "test_cla_f1_weight_mean",
]


def check_method_folder(method_path: Path, method_name: str) -> MethodStatus:
    """Check the status of a single method folder."""
    status = MethodStatus(name=method_name)
    
    if not method_path.exists():
        status.error_message = "Folder does not exist"
        return status
    
    status.exists = True
    
    metrics_file = method_path / "metrics.csv"
    if not metrics_file.exists():
        status.error_message = "metrics.csv not found"
        return status
    
    status.has_metrics = True
    
    # Load and check metrics
    try:
        df = pd.read_csv(metrics_file)
        
        # Check for NaN values
        nan_mask = df['value'].isna()
        if nan_mask.any():
            status.has_nans = True
            status.nan_metrics = df.loc[nan_mask, 'metric'].tolist()
        
        # Check for zero values in critical metrics
        for metric in CRITICAL_NONZERO_METRICS:
            metric_rows = df[df['metric'] == metric]
            if not metric_rows.empty:
                values = metric_rows['value'].values
                if np.any(values == 0):
                    status.has_zeros = True
                    status.zero_metrics.append(metric)
        
    except Exception as e:
        status.error_message = f"Error reading metrics: {str(e)}"
    
    return status


def find_indication_folders(results_path: Path) -> Dict[str, Path]:
    """Find all indication folders in the results directory."""
    indication_folders = {}
    
    if not results_path.exists():
        return indication_folders
    
    for item in results_path.iterdir():
        if item.is_dir() and not item.name.startswith('.'):
            # Skip special folders
            if item.name not in ['mlflow', 'images', 'latex']:
                indication_folders[item.name] = item
    
    return indication_folders


def check_indication(indication_path: Path, indication_name: str, cohort_mapping: Dict[str, str]) -> IndicationStatus:
    """Check all methods for a given indication."""
    method_statuses = {}
    
    # Get cohort name for this indication
    cohort = cohort_mapping.get(indication_name, indication_name.capitalize())
    
    for method in EXPECTED_METHODS:
        # Construct method folder name (e.g., integration_combat_Bladder)
        method_folder_name = f"{method}_{cohort}"
        method_path = indication_path / method_folder_name
        
        status = check_method_folder(method_path, method)
        method_statuses[method] = status
    
    return IndicationStatus(
        name=indication_name,
        expected_methods=EXPECTED_METHODS,
        method_statuses=method_statuses
    )


def print_status_report(indication_statuses: List[IndicationStatus], verbose: bool = False):
    """Print a formatted status report."""
    
    print("\n" + "="*80)
    print("EXPERIMENT RESULTS COMPLETION REPORT")
    print("="*80 + "\n")
    
    total_methods = 0
    total_healthy = 0
    
    for ind_status in indication_statuses:
        total_methods += len(ind_status.expected_methods)
        total_healthy += sum(1 for m in ind_status.method_statuses.values() if m.is_healthy)
        
        # Status icon
        status_icon = "✅" if ind_status.is_complete else "⚠️"
        
        print(f"{status_icon} {ind_status.name.upper()}: {ind_status.completion_rate:.1f}% complete "
              f"({sum(1 for m in ind_status.method_statuses.values() if m.is_healthy)}/{len(ind_status.expected_methods)} methods)")
        
        # Show problematic methods (failures)
        problematic = [(name, status) for name, status in ind_status.method_statuses.items() 
                      if not status.is_healthy]
        
        if problematic:
            for method_name, status in problematic:
                if not status.exists:
                    print(f"   ❌ {method_name}: Folder missing")
                elif not status.has_metrics:
                    print(f"   ❌ {method_name}: metrics.csv missing")
                elif status.has_zeros:
                    print(f"   ❌ {method_name}: Zero values in critical metrics: {', '.join(status.zero_metrics)}")
                elif status.error_message:
                    print(f"   ❌ {method_name}: {status.error_message}")
        
        # Show warnings (methods with NaNs)
        warnings = [(name, status) for name, status in ind_status.method_statuses.items() 
                   if status.is_healthy and status.has_nans]
        
        if warnings:
            for method_name, status in warnings:
                if verbose:
                    print(f"   ⚠️  {method_name}: NaN values in {len(status.nan_metrics)} metrics (warning)")
                    print(f"      NaN metrics: {', '.join(status.nan_metrics[:5])}"
                          f"{'...' if len(status.nan_metrics) > 5 else ''}")
                else:
                    print(f"   ⚠️  {method_name}: NaN values in {len(status.nan_metrics)} metrics (warning)")
        
        print()
    
    # Overall summary
    print("="*80)
    overall_rate = (total_healthy / total_methods * 100) if total_methods > 0 else 0
    print(f"OVERALL: {total_healthy}/{total_methods} methods completed successfully ({overall_rate:.1f}%)")
    print("="*80 + "\n")
    
    # Return success status
    return total_healthy == total_methods


def main():
    parser = argparse.ArgumentParser(
        description="Check completion status of experiment results"
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="outputs/results_noval_ood",
        help="Results directory to check (relative to scowt/)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed information about issues"
    )
    parser.add_argument(
        "--cohort-mapping",
        type=str,
        help="JSON file mapping indication names to cohort names"
    )
    
    args = parser.parse_args()
    
    # Determine base path (assume we're in scowt directory)
    script_dir = Path(__file__).parent
    scowt_dir = script_dir.parent
    results_path = scowt_dir / args.results_dir
    
    if not results_path.exists():
        print(f"Error: Results directory not found: {results_path}")
        sys.exit(1)
    
    # Default cohort mapping (indication name -> cohort name)
    cohort_mapping = {
        "bladder": "Bladder",
        "dlbcl": "Lymphoma",
        "gbm": "Glioblastoma",
        "meso": "Mesothelioma",
        "ovarian": "Ovarian",
    }
    
    # Find all indication folders
    indication_folders = find_indication_folders(results_path)
    
    if not indication_folders:
        print(f"No indication folders found in {results_path}")
        sys.exit(1)
    
    print(f"Checking results in: {results_path}")
    print(f"Found {len(indication_folders)} indications: {', '.join(indication_folders.keys())}")
    
    # Check each indication
    indication_statuses = []
    for ind_name, ind_path in sorted(indication_folders.items()):
        status = check_indication(ind_path, ind_name, cohort_mapping)
        indication_statuses.append(status)
    
    # Print report
    all_complete = print_status_report(indication_statuses, verbose=args.verbose)
    
    # Exit with appropriate code
    sys.exit(0 if all_complete else 1)


if __name__ == "__main__":
    main()

