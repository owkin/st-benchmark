#!/usr/bin/env python3
"""
Script to generate a combined radar chart across multiple cohorts.

This script creates a single figure with 4 subplots, each showing a radar chart
for a different cohort with a shared legend.
"""

import sys
from pathlib import Path

# Add the figures directory to the path so we can import compare_metrics
figures_dir = Path(__file__).parent
sys.path.insert(0, str(figures_dir))

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from compare_metrics import (
    find_metric_files,
    compare_methods,
    clean_metric_name,
    get_method_name_mapping,
    order_methods,
)


def create_combined_radar_chart(cohort_dirs, output_dir):
    """
    Create a combined radar chart with one subplot per cohort.
    
    Parameters
    ----------
    cohort_dirs : list
        List of cohort directory paths
    output_dir : str
        Output directory for the combined figure
    """
    # Define metrics to include (headline figures)
    headline_metrics = [
        'test_scib_Batch correction',
        'test_scib_Bio conservation',
        'Spatial Conservation'
    ]
    
    # Mapping for full cohort names
    cohort_name_mapping = {
        'bladder': 'Bladder',
        'gbm': 'Glioblastoma',
        'ovarian': 'Ovarian',
        'meos': 'Mesothelioma',
    }
    
    # Get method name mapping
    method_name_mapping = get_method_name_mapping()
    
    # Create figure with 2x2 subplots
    fig = plt.figure(figsize=(24, 24))
    
    # We'll collect all metrics for consistent coloring
    all_metrics = ['scIB Batch', 'scIB Bio', 'Spatial Conservation']
    cohort_data = []
    
    # First pass: collect all data
    for cohort_dir in cohort_dirs:
        cohort_path = Path(cohort_dir)
        if not cohort_path.exists():
            print(f"Warning: Cohort directory {cohort_dir} does not exist, skipping...")
            continue
        
        cohort_name_raw = cohort_path.name.lower()
        cohort_name = cohort_name_mapping.get(cohort_name_raw, cohort_path.name.title())
        
        # Find metric files
        metrics_files = find_metric_files(str(cohort_path))
        if not metrics_files:
            print(f"No metric files found for {cohort_name}, skipping...")
            continue
        
        # Run comparison to get metrics
        comparison_df = compare_methods(metrics_files, str(cohort_path / "temp_output"))
        
        # Filter for headline metrics
        available_metrics = [m for m in headline_metrics if m in comparison_df['metric'].values]
        if not available_metrics:
            print(f"No headline metrics available for {cohort_name}, skipping...")
            continue
        
        # Prepare data for plotting
        plot_data = []
        method_names = list(metrics_files.keys())
        
        for metric in available_metrics:
            matching_rows = comparison_df[comparison_df['metric'] == metric]
            for _, row in matching_rows.iterrows():
                for method_name in method_names:
                    mean_col = f"{method_name}_mean"
                    if mean_col in comparison_df.columns:
                        mean_val = row[mean_col]
                        if mean_val != "N/A":
                            try:
                                plot_data.append({
                                    'metric': row['metric'],
                                    'method': method_name,
                                    'value': float(mean_val)
                                })
                            except:
                                continue
        
        if plot_data:
            plot_df = pd.DataFrame(plot_data)
            plot_df['metric_clean'] = plot_df['metric'].apply(clean_metric_name)
            
            # Rename metrics to shorter versions
            name_mapping = {
                'scIB - Batch Correction': 'scIB Batch',
                'scIB - Bio Conservation': 'scIB Bio',
            }
            plot_df['metric_clean'] = plot_df['metric_clean'].map(name_mapping).fillna(plot_df['metric_clean'])
            
            cohort_data.append({
                'name': cohort_name,
                'data': plot_df,
                'methods': method_names
            })
    
    if not cohort_data:
        print("ERROR: No valid cohort data found. Exiting.")
        return
    
    # Get consistent colors for all metrics (not methods)
    metric_colors = {
        'scIB Batch': '#FF6B6B',           # Red
        'scIB Bio': '#50C878',             # Green (Emerald green)
        'Spatial Conservation': '#4ECDC4'  # Teal (moved from scIB Bio)
    }
    
    # Create subplots
    n_cohorts = len(cohort_data)
    n_cols = 2
    n_rows = (n_cohorts + 1) // 2
    
    for idx, cohort_info in enumerate(cohort_data):
        ax = fig.add_subplot(n_rows, n_cols, idx + 1, projection='polar')
        
        plot_df = cohort_info['data']
        cohort_name = cohort_info['name']
        
        # Get unique metrics and methods
        metrics = ['scIB Batch', 'scIB Bio', 'Spatial Conservation']  # Fixed order
        methods_raw = list(plot_df['method'].unique())
        
        methods_in_cohort = order_methods(methods_raw)
        
        # Deduplicate while preserving order
        seen = set()
        methods_in_cohort_dedup = []
        for m in methods_in_cohort:
            if m not in seen:
                seen.add(m)
                methods_in_cohort_dedup.append(m)
        methods_in_cohort = methods_in_cohort_dedup
        
        if len(methods_in_cohort) < 2:
            print(f"Need at least 2 methods for radar chart in {cohort_name}, skipping...")
            continue
        
        # Number of variables (METHODS on axes, NOT metrics)
        N = len(methods_in_cohort)
        
        # Create angles for each METHOD
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]  # Complete the circle
        
        # Plot each METRIC (colored lines)
        for metric in metrics:
            metric_data = plot_df[plot_df['metric_clean'] == metric]
            values = []
            
            # Get values for each METHOD in order
            for method in methods_in_cohort:
                method_rows = metric_data[metric_data['method'] == method]
                if not method_rows.empty:
                    values.append(method_rows['value'].iloc[0])
                else:
                    values.append(0)
            
            values += values[:1]  # Complete the circle
            
            # Plot the radar line with consistent color for this metric
            color = metric_colors.get(metric, '#4ECDC4')
            ax.plot(angles, values, 'o-', linewidth=4, label=metric, 
                   color=color, markersize=10)
            # Fill the area
            ax.fill(angles, values, alpha=0.20, color=color)
        
        # Set the labels (METHODS on axes)
        ax.set_xticks(angles[:-1])
        method_labels = [method_name_mapping.get(m.upper(), m) for m in methods_in_cohort]
        ax.set_xticklabels(method_labels, fontsize=18, fontweight='bold')
        
        # Set y-axis limits
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=16)
        
        # Add grid
        ax.grid(True, alpha=0.3, linewidth=1.5)
        
        # Set title (only cohort name)
        ax.set_title(cohort_name, size=24, fontweight='bold', pad=30)
    
    # Create a single shared legend
    # Get handles and labels from the last subplot
    handles, labels = ax.get_legend_handles_labels()
    
    # Add legend outside the subplots with much larger fontsize
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.02),
              ncol=3, fontsize=24, frameon=True, 
              fancybox=True, shadow=True, title='Metric', title_fontsize=28,
              markerscale=2)
    
    # Adjust layout to make room for legend
    plt.subplots_adjust(bottom=0.12, hspace=0.35, wspace=0.35, top=0.95)
    
    # Save the plot
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    filename = output_path / "combined_radar_chart_all_cohorts.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"\n{'='*70}")
    print(f"Combined radar chart saved to {filename}")
    print(f"{'='*70}\n")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Generate combined radar chart for multiple cohorts'
    )
    parser.add_argument(
        '--cohort_dirs',
        nargs='+',
        required=True,
        help='Paths to cohort result directories (e.g., results/bladder results/gbm results/ovarian results/nsclc)'
    )
    parser.add_argument(
        '--output_dir',
        required=True,
        help='Output directory for the combined radar chart'
    )
    
    args = parser.parse_args()
    
    # Verify all cohort directories exist
    cohort_dirs = []
    for cohort_dir in args.cohort_dirs:
        cohort_path = Path(cohort_dir)
        if not cohort_path.exists():
            print(f"Warning: Cohort directory {cohort_dir} does not exist, skipping...")
            continue
        cohort_dirs.append(str(cohort_path))
    
    if not cohort_dirs:
        print("ERROR: No valid cohort directories found. Exiting.")
        return 1
    
    print(f"\n{'='*70}")
    print(f"COMBINED RADAR CHART GENERATION")
    print(f"{'='*70}")
    print(f"\nAnalyzing {len(cohort_dirs)} cohorts:")
    for cohort_dir in cohort_dirs:
        cohort_name = Path(cohort_dir).name
        print(f"  - {cohort_name}")
    
    print(f"\nOutput directory: {args.output_dir}")
    print(f"\n{'='*70}\n")
    
    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Generate combined radar chart
    try:
        create_combined_radar_chart(cohort_dirs, str(output_path))
        
        print(f"\n{'='*70}")
        print("✅ Combined radar chart generation complete!")
        print(f"{'='*70}\n")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ ERROR: Failed to generate combined radar chart")
        print(f"Error message: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

