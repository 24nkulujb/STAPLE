import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy import stats
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def plot_dg_distribution(data_splits_dir, output_dir):

    # Data paths
    data_paths = {
        'Train': os.path.join(data_splits_dir, 'train.csv'),
        'Val': os.path.join(data_splits_dir, 'val.csv'),
        'Test1': os.path.join(data_splits_dir, 'test1.csv'),
        'Test2': os.path.join(data_splits_dir, 'test2.csv')
    }

    # RGB colors (normalized to 0-1 range)
    colors = {
        'Train': (57/255, 81/255, 162/255),      # Dark blue
        'Val': (114/255, 170/255, 207/255),       # Light blue
        'Test1': (253/255, 185/255, 107/255),     # Orange
        'Test2': (236/255, 93/255, 59/255)        # Red-orange
    }

    # Setup plotting style — referencing plot.py
    plt.rcParams.update({
        'font.family': 'Arial',
        'font.size': 13,
        'axes.linewidth': 1.2,
        'xtick.major.width': 1.2,
        'ytick.major.width': 1.2,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })

    # Create figure
    fig, ax = plt.subplots(figsize=(8, 6))

    # Load data and plot
    all_data = {}
    legend_handles = []

    print(f"\n{'='*80}")
    print("LOADING DATASETS")
    print(f"{'='*80}")

    for dataset_name, path in data_paths.items():
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping {dataset_name}")
            continue

        # Load data
        df = pd.read_csv(path)

        if 'dG' not in df.columns:
            print(f"Warning: 'dG' column not found in {dataset_name}, skipping")
            continue

        dg_values = df['dG'].values
        all_data[dataset_name] = dg_values

        print(f"Loaded {dataset_name}: {len(dg_values)} samples, "
              f"range [{np.min(dg_values):.2f}, {np.max(dg_values):.2f}] kcal/mol")

        # Plot density using KDE
        density = stats.gaussian_kde(dg_values)
        x_range = np.linspace(dg_values.min() - 1, dg_values.max() + 1, 200)
        density_values = density(x_range)

        c = colors[dataset_name]

        # Plot line
        ax.plot(x_range, density_values,
                color=c,
                linewidth=2.5,
                alpha=0.9)

        # Fill under curve with transparency
        ax.fill_between(x_range, density_values,
                        color=c,
                        alpha=0.2)

        # Square patch for legend: filled color with same-color edge
        patch = mpatches.Patch(
            facecolor=c,
            edgecolor=c,
            linewidth=1.5,
            alpha=0.8,
            label=f'{dataset_name} (n={len(dg_values)})'
        )
        legend_handles.append(patch)

    if not all_data:
        raise ValueError("No valid datasets found! Please check the data_splits_dir path.")

    # Styling — use LaTeX-style ΔG like plot.py
    ax.set_xlabel(r'$\Delta$G (kcal/mol)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Density', fontsize=14, fontweight='bold')
    ax.set_title(r'Distribution of $\Delta$G',
                 fontsize=14, fontweight='bold', pad=15)

    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    # Legend: upper left, square markers, white bg, black border
    legend = ax.legend(
        handles=legend_handles,
        loc='upper left',
        fontsize=12,
        frameon=True,
        facecolor='white',
        edgecolor='black',
        framealpha=1.0,
        borderpad=0.8,
        labelspacing=0.6,
        handlelength=1.2,
        handleheight=1.2,
        borderaxespad=0.8
    )
    legend.get_frame().set_linewidth(1.5)

    # Set x-axis limits based on data range
    all_dg = np.concatenate(list(all_data.values()))
    x_min, x_max = all_dg.min() - 1, all_dg.max() + 1
    ax.set_xlim(x_min, x_max)

    plt.tight_layout()

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save figure
    pdf_path = os.path.join(output_dir, 'dg_distribution.pdf')
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')

    print(f"\nPlot saved to: {pdf_path}")

    plt.close()

    return pdf_path


def main():
    print("\n" + "="*80)
    print("dG DISTRIBUTION PLOTTING")
    print("="*80)
    print(f"Data / Output directory: {SCRIPT_DIR}")
    print("="*80)

    try:
        pdf_path = plot_dg_distribution(SCRIPT_DIR, SCRIPT_DIR)

        print("Plotting completed successfully!\n")
        return 0

    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())

# python data/plot_dG.py