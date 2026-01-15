"""Plotting functions for to display the losses evolutions."""

# mypy: disable-error-code="index"

import matplotlib.pyplot as plt


# mypy: disable-error-code="index"


def plot_losses(loss_dict, save_path, mode) -> None:
    """Plot a losses dictionnary.

    Plots the values of each key in the dictionary as subplots and also creates a
    combined plot with all the losses together.

    Parameters
    ----------
    loss_dict (dict): Dictionary with keys as loss names and values as lists of losses.
    save_path (str): Path where the figure will be saved.
    """
    # Number of subplots
    num_plots = len(loss_dict)

    # Create a figure and subplots
    fig, axes = plt.subplots(num_plots + 1, 1, figsize=(10, 5 * (num_plots + 1)))

    # Plot each loss separately
    for i, (key, values) in enumerate(loss_dict.items()):
        axes[i].plot(values, label=key)
        axes[i].set_title(f"{key} over time")
        axes[i].set_xlabel("Epoch")
        axes[i].set_ylabel("Loss")
        axes[i].legend()

    # Combined plot
    for key, values in loss_dict.items():
        axes[num_plots].plot(values, label=key)
    axes[num_plots].set_title("Combined Losses over time")
    axes[num_plots].set_xlabel("Epoch")
    axes[num_plots].set_ylabel("Loss")
    axes[num_plots].legend()

    # Adjust layout
    plt.tight_layout()

    # Save the figure
    file_name = f"losses_{mode}.png"
    file_path = save_path / file_name

    plt.savefig(file_path)

    # Close the figure to free memory
    plt.close(fig)


# Example usage
if __name__ == "__main__":
    loss_dict = {"loss1": [3, 2, 1, 5, 4], "loss2": [14, 7, 9, 10, 6]}
    save_path = "loss_plots.png"
    plot_losses(loss_dict, save_path, "test")
