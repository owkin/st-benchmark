#!/usr/bin/env python3
"""
Script to generate comprehensive LaTeX tables for supplementary materials.

This script creates detailed tables showing all integration method performance
across different metric categories for each cohort.
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add the figures directory to the path
figures_dir = Path(__file__).parent
sys.path.insert(0, str(figures_dir))

from compare_metrics import (
    find_metric_files,
    compare_methods,
    get_method_name_mapping,
    order_methods,
)


def get_best_method_idx(values, higher_is_better=True):
    """Get index of best performing method."""
    valid_values = [(i, v) for i, v in enumerate(values) if not pd.isna(v)]
    if not valid_values:
        return None
    
    if higher_is_better:
        return max(valid_values, key=lambda x: x[1])[0]
    else:
        return min(valid_values, key=lambda x: x[1])[0]


def format_value(value, is_best=False):
    """Format a metric value for LaTeX."""
    if pd.isna(value) or value == "N/A":
        return "-"
    
    try:
        val = float(value)
        formatted = f"{val:.3f}"
        if is_best:
            return f"\\textbf{{{formatted}}}"
        return formatted
    except:
        return "-"


def create_supplementary_table(cohort_dir, output_dir):
    """
    Create a comprehensive supplementary table for a cohort.
    
    Parameters
    ----------
    cohort_dir : Path
        Path to the cohort directory
    output_dir : Path
        Output directory for LaTeX tables
    """
    cohort_path = Path(cohort_dir)
    cohort_name = cohort_path.name.title()
    
    # Mapping for full cohort names
    cohort_name_mapping = {
        'bladder': 'Bladder',
        'gbm': 'Glioblastoma',
        'glioblastoma': 'Glioblastoma',
        'ovarian': 'Ovarian',
        'meso': 'Mesothelioma',
        'nsclc': 'NSCLC',
    }
    
    cohort_name_full = cohort_name_mapping.get(cohort_name.lower(), cohort_name)
    
    print(f"\nProcessing {cohort_name_full}...")
    
    # Find metric files
    metrics_files = find_metric_files(str(cohort_path))
    if not metrics_files:
        print(f"No metric files found for {cohort_name_full}, skipping...")
        return
    
    # Filter out "Spatial PCA" method (case-insensitive, handle variations)
    metrics_files = {k: v for k, v in metrics_files.items() 
                    if k.upper().replace(' ', '').replace('_', '') != 'SPATIALPCA'}
    
    # Run comparison to get aggregated metrics
    comparison_df = compare_methods(metrics_files, str(cohort_path / "temp_output"))
    
    # Get method names in preferred order
    method_names = list(metrics_files.keys())
    method_names = order_methods(method_names)
    
    # Deduplicate while preserving order
    seen = set()
    method_names_dedup = []
    for m in method_names:
        if m not in seen:
            seen.add(m)
            method_names_dedup.append(m)
    method_names = method_names_dedup
    
    # Get method name mapping for display
    method_name_mapping = get_method_name_mapping()
    display_names = [method_name_mapping.get(m.upper(), m) for m in method_names]
    
    # Define metric categories with their aggregated counterparts
    metric_categories = {
        'Batch Correction': {
            'metrics': [
                'test_scib_Graph connectivity',
                'test_scib_iLISI',
                'test_scib_KBET',
                'test_scib_PCR comparison',
                'test_scib_Silhouette batch'
            ],
            'aggregated': 'test_scib_Batch correction',
            'higher_is_better': True
        },
        'Bio Conservation': {
            'metrics': [
                'test_scib_cLISI',
                'test_scib_Isolated labels',
                'test_scib_KMeans NMI',
                'test_scib_Silhouette label',
                'scGraph'
            ],
            'aggregated': 'test_scib_Bio conservation',
            'higher_is_better': True
        },
        'Spatial Metrics': {
            'metrics': [
                'asw_score',
                'morans_i',
                'pas_score'
            ],
            'aggregated': 'Spatial Conservation',
            'higher_is_better': True,
            'special_directions': {
                'pas_score': False  # Lower is better
            }
        }
    }
    
    # Metric display names
    metric_display_names = {
        'test_scib_Graph connectivity': 'Graph Connectivity',
        'test_scib_iLISI': 'iLISI',
        'test_scib_KBET': 'KBET',
        'test_scib_PCR comparison': 'PCR Comparison',
        'test_scib_Silhouette batch': 'Silhouette Batch',
        'test_scib_Batch correction': 'Batch Correction (Agg.)',
        'test_scib_cLISI': 'cLISI',
        'test_scib_Isolated labels': 'Isolated Labels',
        'test_scib_KMeans NMI': 'K-Means NMI',
        'test_scib_Silhouette label': 'Silhouette Label',
        'scGraph': 'scGraph',
        'test_scib_Bio conservation': 'Bio Conservation (Agg.)',
        'asw_score': 'ASW',
        'morans_i': "Moran's I",
        'pas_score': 'PAS',
        'Spatial Conservation': 'Spatial Conservation (Agg.)'
    }
    
    # Start building LaTeX table
    latex_lines = []
    latex_lines.append(f"% Supplementary Table - {cohort_name_full} Cohort")
    latex_lines.append("% Note: Requires \\usepackage{booktabs}, \\usepackage{graphicx}")
    latex_lines.append("\\begin{table*}[htbp]")  # Use table* for two-column documents
    latex_lines.append("\\centering")
    latex_lines.append(f"\\caption{{Integration method performance on {cohort_name_full} cohort. "
                      f"Best performance for each metric is highlighted in bold.}}")
    latex_lines.append(f"\\label{{tab:supp_{cohort_name.lower()}}}")
    latex_lines.append("\\scriptsize")  # Even smaller font
    
    # Table with auto-scaling
    n_methods = len(display_names)
    latex_lines.append("\\resizebox{\\textwidth}{!}{%")
    latex_lines.append(f"\\begin{{tabular}}{{l{'c' * n_methods}}}")
    latex_lines.append("\\toprule")
    
    # Column headers
    header = "Metric"
    for display_name in display_names:
        header += f" & {display_name}"
    header += " \\\\"
    latex_lines.append(header)
    latex_lines.append("\\midrule")
    
    # Process each category
    category_list = list(metric_categories.items())
    for idx, (category_name, category_info) in enumerate(category_list):
        # Category header
        latex_lines.append(f"\\multicolumn{{{n_methods + 1}}}{{l}}{{\\textit{{{category_name}}}}} \\\\")
        
        # Individual metrics
        for metric in category_info['metrics']:
            if metric not in comparison_df['metric'].values:
                continue
            
            # Get metric direction
            if 'special_directions' in category_info and metric in category_info['special_directions']:
                higher_is_better = category_info['special_directions'][metric]
            else:
                higher_is_better = category_info['higher_is_better']
            
            # Get values for all methods
            metric_row = comparison_df[comparison_df['metric'] == metric]
            if metric_row.empty:
                continue
            
            metric_row = metric_row.iloc[0]
            values = []
            stds = []
            
            for method in method_names:
                mean_col = f"{method}_mean"
                std_col = f"{method}_std"
                
                if mean_col in comparison_df.columns:
                    mean_val = metric_row[mean_col]
                    std_val = metric_row[std_col]
                    
                    try:
                        values.append(float(mean_val) if mean_val != "N/A" else np.nan)
                        stds.append(float(std_val) if std_val != "N/A" else np.nan)
                    except:
                        values.append(np.nan)
                        stds.append(np.nan)
                else:
                    values.append(np.nan)
                    stds.append(np.nan)
            
            # Find best method
            best_idx = get_best_method_idx(values, higher_is_better)
            
            # Build row
            display_name = metric_display_names.get(metric, metric)
            row = f"\\quad {display_name}"
            
            for i, val in enumerate(values):
                if pd.isna(val):
                    row += " & -"
                else:
                    is_best = (i == best_idx)
                    val_str = f"{val:.3f}"
                    
                    if is_best:
                        row += f" & \\textbf{{{val_str}}}"
                    else:
                        row += f" & {val_str}"
            
            row += " \\\\"
            latex_lines.append(row)
        
        # Aggregated metric (with special formatting)
        aggregated_metric = category_info['aggregated']
        if aggregated_metric in comparison_df['metric'].values:
            metric_row = comparison_df[comparison_df['metric'] == aggregated_metric].iloc[0]
            values = []
            stds = []
            
            for method in method_names:
                mean_col = f"{method}_mean"
                std_col = f"{method}_std"
                
                if mean_col in comparison_df.columns:
                    mean_val = metric_row[mean_col]
                    std_val = metric_row[std_col]
                    
                    try:
                        values.append(float(mean_val) if mean_val != "N/A" else np.nan)
                        stds.append(float(std_val) if std_val != "N/A" else np.nan)
                    except:
                        values.append(np.nan)
                        stds.append(np.nan)
                else:
                    values.append(np.nan)
                    stds.append(np.nan)
            
            best_idx = get_best_method_idx(values, True)  # Aggregated metrics are always higher is better
            
            display_name = metric_display_names.get(aggregated_metric, aggregated_metric)
            row = f"\\quad \\textit{{{display_name}}}"
            
            for i, val in enumerate(values):
                if pd.isna(val):
                    row += " & -"
                else:
                    is_best = (i == best_idx)
                    val_str = f"{val:.3f}"
                    
                    if is_best:
                        row += f" & \\textbf{{{val_str}}}"
                    else:
                        row += f" & {val_str}"
            
            row += " \\\\"
            latex_lines.append(row)
        
        # Add midrule between categories (but not after the last one)
        if idx < len(category_list) - 1:
            latex_lines.append("\\midrule")
    
    # Table footer
    latex_lines.append("\\bottomrule")
    latex_lines.append("\\end{tabular}%")
    latex_lines.append("}")  # Close resizebox
    latex_lines.append("\\end{table*}")
    
    # Save to file
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    output_file = output_path / f"supplementary_table_{cohort_name.lower()}.tex"
    with open(output_file, 'w') as f:
        f.write('\n'.join(latex_lines))
    
    print(f"✓ LaTeX table saved to {output_file}")
    
    return output_file


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Generate LaTeX supplementary tables for all cohorts'
    )
    parser.add_argument(
        '--results_dir',
        required=True,
        help='Path to results directory containing cohort subdirectories'
    )
    parser.add_argument(
        '--output_dir',
        default=None,
        help='Output directory for LaTeX tables (default: results_dir/latex_tables)'
    )
    parser.add_argument(
        '--cohorts',
        nargs='+',
        default=['bladder', 'gbm', 'ovarian', 'meso'],
        help='List of cohort names to process'
    )
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"ERROR: Results directory {results_dir} does not exist.")
        return 1
    
    # Set output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = results_dir / "latex_tables"
    
    print(f"\n{'='*70}")
    print(f"GENERATING SUPPLEMENTARY LATEX TABLES")
    print(f"{'='*70}")
    print(f"\nResults directory: {results_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Cohorts to process: {', '.join(args.cohorts)}")
    print(f"\n{'='*70}\n")
    
    # Process each cohort
    generated_files = []
    for cohort in args.cohorts:
        cohort_dir = results_dir / cohort
        if not cohort_dir.exists():
            print(f"Warning: Cohort directory {cohort_dir} not found, skipping...")
            continue
        
        output_file = create_supplementary_table(cohort_dir, output_dir)
        if output_file:
            generated_files.append(output_file)
    
    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"\nGenerated {len(generated_files)} LaTeX tables:")
    for file in generated_files:
        print(f"  ✓ {file}")
    print(f"\n{'='*70}\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

