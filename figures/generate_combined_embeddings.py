#!/usr/bin/env python3
"""
Script to generate combined embedding visualizations for all methods.

This script creates two large figures showing embeddings from all integration methods:
1. Embeddings colored by cell type
2. Embeddings colored by sample ID
"""

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
import numpy as np

# Add the figures directory to the path
figures_dir = Path(__file__).parent
sys.path.insert(0, str(figures_dir))

from compare_metrics import get_method_name_mapping, order_methods


def find_method_directories(cohort_dir):
    """
    Find all method directories in the cohort folder.
    
    Parameters
    ----------
    cohort_dir : Path
        Path to the cohort directory
        
    Returns
    -------
    list
        List of method directory paths
    """
    cohort_path = Path(cohort_dir)
    method_dirs = []
    
    for item in cohort_path.iterdir():
        if item.is_dir() and item.name.startswith('integration_'):
            method_dirs.append(item)
    
    return method_dirs


def extract_method_name(method_dir):
    """
    Extract method name from directory name.
    
    Parameters
    ----------
    method_dir : Path
        Path to method directory (e.g., integration_combat_Glioblastoma)
        
    Returns
    -------
    str
        Method name (e.g., COMBAT)
    """
    dir_name = method_dir.name
    # Remove 'integration_' prefix
    parts = dir_name.replace('integration_', '').split('_')
    
    # Standard case: integration_{method}_{dataset}
    if parts:
        return parts[0].upper()
    
    return dir_name.upper()


def crop_legend_from_image(img, is_cell_type=False):
    """
    Crop out the legend from the right side of an embedding image.
    
    Parameters
    ----------
    img : numpy.ndarray
        Image array
    is_cell_type : bool
        Whether this is a cell type image (may have larger legend)
        
    Returns
    -------
    numpy.ndarray
        Cropped image without legend
    """
    height, width = img.shape[:2]
    
    # Estimate legend width - crop more for cell-type plots
    if is_cell_type:
        legend_width_estimate = int(width * 0.25)  # 25% of width for cell-type
    else:
        legend_width_estimate = int(width * 0.20)  # 20% of width for sample ID
    
    # Crop the right side (legend area)
    cropped_img = img[:, :width - legend_width_estimate]
    
    return cropped_img


def extract_legend_from_image(img, is_cell_type=False):
    """
    Extract just the legend portion from an embedding image.
    
    Parameters
    ----------
    img : numpy.ndarray
        Image array
    is_cell_type : bool
        Whether this is a cell type image (may have larger legend)
        
    Returns
    -------
    numpy.ndarray
        Legend portion of the image
    """
    height, width = img.shape[:2]
    
    # Estimate legend width - same as cropping
    if is_cell_type:
        legend_width_estimate = int(width * 0.25)
    else:
        legend_width_estimate = int(width * 0.20)
    
    # Extract the legend portion (right side)
    legend_img = img[:, width - legend_width_estimate:]
    
    return legend_img


def create_combined_embedding_plot(cohort_dir, output_dir, embedding_type='cell_type'):
    """
    Create a combined plot showing embeddings from all methods with a single shared legend.
    
    Parameters
    ----------
    cohort_dir : Path or str
        Path to the cohort directory
    output_dir : Path or str
        Output directory for the combined figure
    embedding_type : str
        Type of embedding to plot ('cell_type' or 'sample_id')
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
    
    print(f"\nGenerating {embedding_type} embeddings for {cohort_name_full}...")
    
    # Find all method directories
    method_dirs = find_method_directories(cohort_path)
    
    if not method_dirs:
        print(f"No method directories found in {cohort_path}")
        return
    
    # Map method names to their directories and image paths
    method_data = {}
    
    for method_dir in method_dirs:
        method_name = extract_method_name(method_dir)
        
        # Filter out "Spatial PCA" method (case-insensitive, handle variations)
        method_name_normalized = method_name.upper().replace(' ', '').replace('_', '')
        if 'SPATIAL' in method_name_normalized and 'PCA' in method_name_normalized:
            continue
        
        # Determine the correct image filename
        if embedding_type == 'cell_type':
            img_filename = 'integrated_embedding_dominant_cell_type.png'
        else:
            img_filename = 'integrated_embedding_sample_id.png'
        
        # Look for the image in fold_0/plots/
        img_path = method_dir / 'fold_0' / 'plots' / img_filename
        
        if img_path.exists():
            method_data[method_name] = img_path
        else:
            print(f"Warning: Image not found for {method_name} at {img_path}")
    
    if not method_data:
        print(f"No embedding images found for {cohort_name_full}")
        return
    
    # Order methods
    method_names_ordered = order_methods(list(method_data.keys()))
    
    # Deduplicate while preserving order (order_methods may create duplicates)
    seen = set()
    method_names_dedup = []
    for m in method_names_ordered:
        if m not in seen:
            seen.add(m)
            method_names_dedup.append(m)
    method_names_ordered = method_names_dedup
    
    # Get method name mapping for display
    method_name_mapping = get_method_name_mapping()
    
    print(f"Found {len(method_names_ordered)} methods: {method_names_ordered}")
    
    # Load first image to extract legend
    first_method = method_names_ordered[0]
    first_img_path = method_data[first_method]
    first_img = mpimg.imread(str(first_img_path))
    
    # Extract legend from first image
    is_cell_type = (embedding_type == 'cell_type')
    legend_img = extract_legend_from_image(first_img, is_cell_type=is_cell_type)
    
    # Create figure with 4 rows and 4 columns (3 for plots + 1 for legend)
    n_rows = 4
    n_cols = 4  # 3 for plots + 1 for legend
    fig = plt.figure(figsize=(24, 24))
    
    # Create a grid spec for better control
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(n_rows, n_cols, figure=fig, width_ratios=[1, 1, 1, 0.5])
    
    # Plot each method's embedding (cropped)
    for idx, method_name in enumerate(method_names_ordered):
        if idx >= n_rows * 3:  # 3 columns for plots
            break
        
        row = idx // 3
        col = idx % 3
        
        ax = fig.add_subplot(gs[row, col])
        img_path = method_data[method_name]
        
        # Load and display image (cropped to remove legend)
        try:
            img = mpimg.imread(str(img_path))
            cropped_img = crop_legend_from_image(img, is_cell_type=is_cell_type)
            ax.imshow(cropped_img)
            ax.axis('off')
            
            # Set title with method display name
            display_name = method_name_mapping.get(method_name, method_name)
            ax.set_title(display_name, fontsize=16, fontweight='bold', pad=10)
            
        except Exception as e:
            print(f"Error loading image for {method_name}: {e}")
            ax.text(0.5, 0.5, f"Error loading\n{method_name}", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
    
    # Add shared legend spanning all rows in the rightmost column
    ax_legend = fig.add_subplot(gs[:, 3])
    ax_legend.imshow(legend_img)
    ax_legend.axis('off')
    
    # Set overall title
    title_text = f"{cohort_name_full} - Integrated Embeddings"
    if embedding_type == 'cell_type':
        title_text += " (Colored by Cell Type)"
    else:
        title_text += " (Colored by Sample ID)"
    
    fig.suptitle(title_text, fontsize=20, fontweight='bold', y=0.995)
    
    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.99])
    
    # Save figure
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    output_filename = f"combined_embeddings_{embedding_type}_{cohort_name.lower()}.png"
    output_file = output_path / output_filename
    
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved to {output_file}")
    plt.close()
    
    return output_file


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Generate combined embedding visualizations for all methods'
    )
    parser.add_argument(
        '--cohort_dir',
        required=True,
        help='Path to cohort directory (e.g., results/results_noval_ood/gbm)'
    )
    parser.add_argument(
        '--output_dir',
        default=None,
        help='Output directory for combined figures (default: cohort_dir/combined_embeddings)'
    )
    parser.add_argument(
        '--embedding_types',
        nargs='+',
        default=['cell_type', 'sample_id'],
        choices=['cell_type', 'sample_id'],
        help='Types of embeddings to generate'
    )
    
    args = parser.parse_args()
    
    cohort_path = Path(args.cohort_dir)
    if not cohort_path.exists():
        print(f"ERROR: Cohort directory {cohort_path} does not exist.")
        return 1
    
    # Set output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = cohort_path / "combined_embeddings"
    
    print(f"\n{'='*70}")
    print(f"GENERATING COMBINED EMBEDDING PLOTS")
    print(f"{'='*70}")
    print(f"\nCohort directory: {cohort_path}")
    print(f"Output directory: {output_dir}")
    print(f"Embedding types: {', '.join(args.embedding_types)}")
    print(f"\n{'='*70}\n")
    
    # Generate plots for each embedding type
    generated_files = []
    for embedding_type in args.embedding_types:
        output_file = create_combined_embedding_plot(cohort_path, output_dir, embedding_type)
        if output_file:
            generated_files.append(output_file)
    
    # Summary
    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}")
    print(f"\nGenerated {len(generated_files)} combined embedding plots:")
    for file in generated_files:
        print(f"  ✓ {file}")
    print(f"\n{'='*70}\n")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

