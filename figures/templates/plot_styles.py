"""Plot style templates for consistent figure generation."""

import matplotlib.pyplot as plt
import seaborn as sns


def set_default_style():
    """Set default plotting style for all figures."""
    plt.style.use('default')
    sns.set_palette("husl")

    # Set default figure size
    plt.rcParams['figure.figsize'] = (10, 6)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10


def get_color_palette(n_colors: int):
    """
    Get a consistent color palette for plotting.
    
    Parameters
    ----------
    n_colors : int
        Number of colors needed
        
    Returns
    -------
    list
        List of colors
    """
    return sns.color_palette("husl", n_colors)


def save_figure(fig, filepath: str, dpi: int = 300, bbox_inches: str = 'tight'):
    """
    Save figure with consistent settings.
    
    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to save
    filepath : str
        Path to save the figure
    dpi : int, optional
        DPI for the saved figure, by default 300
    bbox_inches : str, optional
        Bounding box setting, by default 'tight'
    """
    fig.savefig(filepath, dpi=dpi, bbox_inches=bbox_inches)
    plt.close(fig)
    print(f"Figure saved to: {filepath}")


def create_subplot_grid(n_plots: int, max_cols: int = 3):
    """
    Create a subplot grid for multiple plots.
    
    Parameters
    ----------
    n_plots : int
        Number of plots needed
    max_cols : int, optional
        Maximum number of columns, by default 3
        
    Returns
    -------
    tuple
        (fig, axes) tuple
    """
    n_cols = min(n_plots, max_cols)
    n_rows = (n_plots + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))

    # Handle single subplot case
    if n_plots == 1:
        axes = [axes]
    elif n_rows == 1:
        axes = axes.reshape(-1)
    else:
        axes = axes.flatten()

    # Hide unused subplots
    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)

    return fig, axes
