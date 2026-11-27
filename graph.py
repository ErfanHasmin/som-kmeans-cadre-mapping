import matplotlib.pyplot as plt
import numpy as np

# Data dari Table 4: Sensitivity Analysis of Alternative SOM Grid Dimensions
grids = ['15×15\n(225)', '20×20\n(400)', '28×28\n(784)', '35×35\n(1,225)']
qe_values = [0.1802, 0.1668, 0.2847, 0.1735]
silhouette_values = [0.6311, 0.5551, 0.5519, 0.6319]

x = np.arange(len(grids))

# Konfigurasi gaya grafik untuk publikasi jurnal
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=300)
fig.suptitle(
    'SOM Grid Topology Sensitivity Analysis\nComparison of Quantization Error (QE) and Downstream Silhouette Score (K=2)',
    fontsize=12,
    fontweight='bold',
    y=1.02
)

# --- Subplot 1: Quantization Error (QE) ---
ax1.plot(x, qe_values, color='#9E1B34', marker='o', linewidth=2.2, markersize=8)
# Sorot titik 28x28 yang dipilih
ax1.plot(x[2], qe_values[2], marker='o', markersize=11, color='#9E1B34', markeredgecolor='black', markeredgewidth=1.2)

ax1.set_title('Quantization Error (QE)', fontsize=11, fontweight='bold', pad=10)
ax1.set_xlabel('Grid Topology (Total Nodes)', fontsize=10, labelpad=8)
ax1.set_ylabel('QE Value', fontsize=10)
ax1.set_xticks(x)
ax1.set_xticklabels(grids, fontsize=9.5)
ax1.set_ylim(0.10, 0.34)
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

for i, val in enumerate(qe_values):
    ax1.annotate(
        f'{val:.4f}',
        (x[i], val),
        textcoords='offset points',
        xytext=(0, 10),
        ha='center',
        fontsize=9.5,
        fontweight='bold' if i == 2 else 'normal'
    )

# --- Subplot 2: Silhouette Score ---
ax2.plot(x, silhouette_values, color='#1B365D', marker='D', linewidth=2.2, markersize=7.5)
# Sorot titik 28x28 yang dipilih
ax2.plot(x[2], silhouette_values[2], marker='D', markersize=10.5, color='#1B365D', markeredgecolor='black', markeredgewidth=1.2)

ax2.set_title('Silhouette Score (K=2)', fontsize=11, fontweight='bold', pad=10)
ax2.set_xlabel('Grid Topology (Total Nodes)', fontsize=10, labelpad=8)
ax2.set_ylabel('Silhouette Score', fontsize=10)
ax2.set_xticks(x)
ax2.set_xticklabels(grids, fontsize=9.5)
ax2.set_ylim(0.48, 0.70)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

for i, val in enumerate(silhouette_values):
    ax2.annotate(
        f'{val:.4f}',
        (x[i], val),
        textcoords='offset points',
        xytext=(0, 10),
        ha='center',
        fontsize=9.5,
        fontweight='bold' if i == 2 else 'normal'
    )

plt.tight_layout()
plt.savefig('som_grid_sensitivity.png', dpi=300, bbox_inches='tight')
plt.show()