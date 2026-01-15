#!/usr/bin/env python3
"""
Simple script to run the metrics comparison for all methods found in the output directory.
"""

import sys
from pathlib import Path


# Add the figures directory to the path so we can import compare_metrics
figures_dir = Path(__file__).parent
sys.path.insert(0, str(figures_dir))

import argparse

import pandas as pd
import seaborn as sns
from compare_metrics import (
    clean_metric_name,
    compare_methods,
    create_bar_plot,
    create_combined_classification_deconvolution_plot,
    create_combined_embedding_plots,
    create_combined_headline_spatial_plot,
    create_cross_cohort_ranking_summary,
    create_latex_table,
    create_radar_chart,
    create_radar_chart_by_category,
    create_scib_heatmap,
    create_spatial_heatmap_with_ranks,
    create_spatial_metrics_plot,
    find_metric_files,
    get_method_name_mapping,
)


def main():
    parser = argparse.ArgumentParser(description='Run metrics comparison for all methods')
    parser.add_argument('--metrics_dir', required=True, help='Path to the output directory containing experiment results')
    parser.add_argument('--output_dir', default='outputs', help='Output directory for comparison results (default: outputs)')

    args = parser.parse_args()

    # Find all metric files from the output directory
    metrics_files = find_metric_files(args.metrics_dir)

    if not metrics_files:
        print("No metric files found. Exiting.")
        return

    # Get method name mapping
    method_name_mapping = get_method_name_mapping()

    print(f"Found {len(metrics_files)} methods to compare:")
    for method, file_path in metrics_files.items():
        display_name = method_name_mapping.get(method, method)
        print(f"  - {display_name}: {file_path}")

    print("\nStarting comparison...")
    print("="*50)

    # Run comparison - use input directory name as subdirectory
    from pathlib import Path

    # Extract the full directory structure from the input path
    input_path = Path(args.metrics_dir)
    # For st_benchmark/outputs/2025-08-27/17-43-46, we want 2025-08-27/17-43-46
    # Get the relative path from the outputs directory
    dir_structure = str(input_path).split("outputs/")[-1] if "outputs/" in str(input_path) else str(input_path)

    # Create output directory structure in outputs/ (always relative to project root)
    # Get the project root directory (assuming we're in st_benchmark/figures/)
    figures_root = Path(__file__).parent  # Go up from figures/run_comparison.py to project root
    output_dir = figures_root / "outputs" / dir_structure
    comparison_df = compare_methods(metrics_files, output_dir)

    # Extract cancer type from the first file path
    cancer_type = None
    if metrics_files:
        first_file_path = list(metrics_files.values())[0]
        from compare_metrics import extract_cancer_type_from_path
        cancer_type = extract_cancer_type_from_path(first_file_path)
        print(f"Extracted cancer type: {cancer_type}")

    # Set up plotting style - use a consistent color palette
    # Define a consistent color palette for all plots
    consistent_colors = sns.color_palette("husl", 5)  # 5 methods: PCA, scVIVA, sysVI, scVI, Combat
    sns.set_palette(consistent_colors)

    # Get method names
    method_names = list(metrics_files.keys())

    # Define metric categories
    metric_categories = {
        'Headline Figures': [
            # 'test_scib_Total',
            'test_scib_Batch correction',
            'test_scib_Bio conservation',
            'Spatial Conservation'
        ],
        'Batch Correction': [
            'test_scib_Batch correction',
            'test_scib_Graph connectivity',
            'test_scib_iLISI',
            'test_scib_KBET',
            'test_scib_PCR comparison',
            'test_scib_Silhouette batch'
        ],
        'Bio Conservation': [
            'test_scib_Bio conservation',
            'test_scib_cLISI',
            'test_scib_Isolated labels',
            'test_scib_KMeans ARI',
            'test_scib_KMeans NMI',
            'test_scib_Silhouette label',
            'scGraph'
        ],
        'Spatial Metrics': [
            'asw_score',
            'chaos_score',
            'morans_i',
            'pas_score',
            # 'spatial_coherence_score'
        ],
        'Classification Metrics': [
            'test_cla_bal_acc',
            'test_cla_f1_micro',
            'test_cla_f1_weight'
        ],
        'Deconvolution Networks': [
            'test_pearson_per_sample_mean',
            'test_pearson_per_sample_q1',
            'test_pearson_per_sample_med',
            'test_pearson_per_sample_q3',
            'test_rmse_per_sample_mean',
            'test_rmse_per_sample_q1',
            'test_rmse_per_sample_med',
            'test_rmse_per_sample_q3',
            'test_rmse_per_sample_whislo',
            'test_rmse_per_sample_whishi',
            'test_pearson_per_sample_whislo',
            'test_pearson_per_sample_whishi',
        ]
    }

    # Initialize variables for combined plots
    classification_df = None
    deconvolution_df = None
    headline_df = None
    spatial_df = None

    # Create separate plots for each category
    for category_name, metrics in metric_categories.items():
        # Filter metrics that exist in the comparison data
        available_metrics = [m for m in metrics if m in comparison_df['metric'].values]

        if not available_metrics:
            print(f"No {category_name} metrics available")
            continue

        # Prepare data for plotting
        plot_data = []
        for metric in available_metrics:
            # Find the actual metric row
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
                                    'method': method_name_mapping.get(method_name, method_name),
                                    'value': float(mean_val)
                                })
                            except:
                                continue

        if not plot_data:
            print(f"No valid data for {category_name}")
            continue

        plot_df = pd.DataFrame(plot_data)

        # Clean metric names for better readability
        plot_df['metric_clean'] = plot_df['metric'].apply(clean_metric_name)

        # Create the appropriate plot based on category
        if category_name == 'Headline Figures':
            # Store headline data for combined plot
            headline_df = plot_df
            # Create both bar plot and radar chart for headline figures
            create_bar_plot(plot_df, category_name, output_dir, cancer_type)
            create_radar_chart(plot_df, category_name, output_dir, cancer_type)
            # Also create radar chart grouped by method category
            create_radar_chart_by_category(plot_df, category_name, output_dir, cancer_type)
        elif category_name == 'Classification Metrics':
            # Store classification data for combined plot
            classification_df = plot_df
        elif category_name == 'Deconvolution Networks':
            # Store deconvolution data for combined plot
            deconvolution_df = plot_df
        elif category_name == 'Spatial Metrics':
            # Store spatial data for combined plot
            spatial_df = plot_df
            create_spatial_metrics_plot(plot_df, category_name, output_dir, cancer_type)
        else:
            create_bar_plot(plot_df, category_name, output_dir, cancer_type)

        # Create LaTeX table for this category
        create_latex_table(comparison_df, category_name, metrics, method_names, output_dir)

    # Create combined classification and deconvolution plot
    if classification_df is not None and deconvolution_df is not None:
        create_combined_classification_deconvolution_plot(classification_df, deconvolution_df, comparison_df, method_names, output_dir)
    else:
        print("Warning: Could not create combined plot - missing classification or deconvolution data")

    # Create combined headline figures and spatial metrics plot
    if headline_df is not None and spatial_df is not None:
        create_combined_headline_spatial_plot(headline_df, spatial_df, output_dir)
    else:
        print("Warning: Could not create combined headline/spatial plot - missing headline or spatial data")

    # Create scib heatmap
    create_scib_heatmap(comparison_df, method_names, output_dir)

    # Create spatial metrics heatmap with rankings
    create_spatial_heatmap_with_ranks(comparison_df, method_names, output_dir)

    # Create combined embedding plots
    create_combined_embedding_plots(output_dir, method_names, method_name_mapping, Path(args.metrics_dir))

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
                    display_name = method_name_mapping.get(method_name, method_name)
                    print(f"  {display_name}: {mean_val} ± {std_val}")

    print(f"\nResults saved to: {args.output_dir}/")
    print("Files generated:")
    print("  - outputs/metrics_comparison.csv")
    print("  - outputs/headline_figures_comparison.png")
    print("  - outputs/headline_figures_radar_chart.png")
    print("  - outputs/headline_figures_radar_chart_by_category.png  ⭐ NEW! (Grouped by method category)")
    print("  - outputs/batch_correction_comparison.png")
    print("  - outputs/bio_conservation_comparison.png")
    print("  - outputs/spatial_metrics_comparison.png")
    print("  - outputs/classification_deconvolution_combined.png")
    print("  - outputs/images/scib_heatmap.png  ⭐ NOW WITH RANKINGS!")
    print("  - outputs/scib_metrics_ranking_summary.csv  ⭐ NEW!")
    print("  - outputs/images/scib_metrics_ranking_summary.png  ⭐ NEW!")
    print("  - outputs/images/spatial_metrics_heatmap_with_ranks.png  ⭐ NEW!")
    print("  - outputs/spatial_metrics_ranking_summary.csv  ⭐ NEW!")
    print("  - outputs/images/spatial_metrics_ranking_summary.png  ⭐ NEW!")
    print("  - outputs/images/combined_embedding_plots.png")

if __name__ == "__main__":
    main()


