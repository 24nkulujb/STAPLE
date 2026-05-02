import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error

# === Load data ===
df1 = pd.read_csv('/home/lujb/PPI-Affinity/test_evaluation/test1_results.csv').dropna(subset=['experimental_dG', 'predicted_dG'])
df2 = pd.read_csv('/home/lujb/PPI-Affinity/test_evaluation/test2_results.csv').dropna(subset=['experimental_dG', 'predicted_dG'])
df_all = pd.concat([df1, df2], ignore_index=True)

def get_metrics(true, pred):
    pcc, pval = pearsonr(true, pred)
    mae = mean_absolute_error(true, pred)
    return pcc, pval, mae

# === Plot ===
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 13,
    'axes.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
})

output_dir = '/home/lujb/PPI-Affinity/test_evaluation'

panels = [
    (df1, 'Test1', 'test1_scatter.png'),
    (df2, 'Test2', 'test2_scatter.png'),
    (df_all, 'Combined', 'combined_scatter.png'),
]

for df, title, fname in panels:
    fig, ax = plt.subplots(figsize=(6, 5.2))
    x = df['experimental_dG'].values
    y = df['predicted_dG'].values
    pcc, pval, mae = get_metrics(x, y)

    sns.regplot(x=x, y=y, ax=ax,
                scatter_kws={'s': 70, 'alpha': 0.75, 'edgecolors': 'black',
                             'linewidths': 0.5, 'zorder': 5,
                             'color': '#5B8DBE'},
                line_kws={'color': '#E8873A', 'linewidth': 2},
                ci=95, color='#E8873A')

    metrics_text = (f'PCC = {pcc:.3f}\n'
                    f'P = {pval:.2e}\n'
                    f'MAE = {mae:.3f}\n'
                    f'n = {len(x)}')
    ax.text(0.95, 0.05, metrics_text, transform=ax.transAxes,
            ha='right', va='bottom', fontsize=12, fontweight='bold',
            bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

    ax.set_xlabel(r'True  $\Delta G$', fontsize=14)
    ax.set_ylabel(r'Predicted  $\Delta G$', fontsize=14)
    ax.set_title(title, fontsize=14)

    plt.tight_layout()
    save_path = f'{output_dir}/{fname}'
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Saved {fname}')

print('Done.')