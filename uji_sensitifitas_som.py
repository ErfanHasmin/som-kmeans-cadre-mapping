import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from minisom import MiniSom

# ==============================================================================
# 1. MUAT DATASET WIDE-FORMAT (23.742 baris)
# ==============================================================================
# Opsi A: Jika data disimpan dalam file CSV atau Excel (sesuaikan nama filenya)
df = pd.read_csv('laporankinerja.csv')
# df = pd.read_excel('data_kader_wide.xlsx')

# Opsi B: Jika mengambil langsung dari database MySQL, aktifkan baris di bawah ini:
# import mysql.connector
# conn = mysql.connector.connect(host='localhost', user='root', password='', database='nama_db')
# df = pd.read_sql("SELECT K1, K2, K3, K4, K5, K6, K7, K8 FROM nama_tabel_wide", conn)

# ==============================================================================
# 2. KONSTRUKSI FITUR & NORMALISASI MIN-MAX (Membentuk X_norm 23.742 x 8)
# ==============================================================================
fitur = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
df_fitur = df[fitur].copy()

# Pastikan K1-K5 dan K8 bertipe numerik biner (0/1)
kolom_biner = ['K1', 'K2', 'K3', 'K4', 'K5', 'K8']
df_fitur[kolom_biner] = df_fitur[kolom_biner].astype(float)

# Terapkan Min-Max Normalization [0, 1] pada K6 dan K7 (sesuai Persamaan 8)
scaler = MinMaxScaler(feature_range=(0, 1))
df_fitur[['K6', 'K7']] = scaler.fit_transform(df_fitur[['K6', 'K7']])

# Konversi ke array NumPy sebagai X_norm (23742, 8)
X_norm = df_fitur.values
print("Dimensi matriks X_norm:", X_norm.shape)  # Harus menghasilkan (23742, 8)

# ==============================================================================
# 3. UJI SENSITIVITAS UKURAN GRID SOM (15x15, 20x20, 28x28, 35x35)
# ==============================================================================
grids = [(15, 15), (20, 20), (28, 28), (35, 35)]
hasil = []

for gx, gy in grids:
    sigma_init = gx / 2.0  # Rasio radius awal = setengah lebar grid (28/2 = 14.0)
    
    som = MiniSom(
        x=gx,
        y=gy,
        input_len=X_norm.shape[1],
        sigma=sigma_init,
        learning_rate=0.5,
        neighborhood_function='gaussian',
        random_seed=42
    )
    som.pca_weights_init(X_norm)
    som.train_random(X_norm, num_iteration=100, verbose=False)

    qe = som.quantization_error(X_norm)
    te = som.topographic_error(X_norm)

    # Ekstrak prototype vectors (gx*gy, 8) dan hitung Silhouette K-Means (K=2)
    prototypes = som.get_weights().reshape(-1, X_norm.shape[1])
    km = KMeans(n_clusters=2, init='k-means++', max_iter=300, tol=1e-4, random_state=42)
    labels = km.fit_predict(prototypes)
    sil = silhouette_score(prototypes, labels)

    hasil.append({
        'Grid Topology': f"{gx}x{gy}",
        'Total Nodes': gx * gy,
        'QE': round(qe, 4),
        'TE': round(te, 4),
        'Silhouette (K=2)': round(sil, 4)
    })

df_hasil = pd.DataFrame(hasil)
print("\n=== HASIL UJI SENSITIVITAS GRID SOM ===")
print(df_hasil.to_string(index=False))