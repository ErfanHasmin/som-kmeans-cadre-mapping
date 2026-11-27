from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
from minisom import MiniSom
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os

app = Flask(__name__)
DATASET_PATH = 'laporankinerja.csv'

# Cache hasil eksekusi model final agar halaman /kmeans & /cluster-profile cepat dimuat
_cached_final_kmeans = None


def run_final_som_kmeans(force_recompute=False):
    """
    Menjalankan pipeline final SOM (28x28) -> K-Means (K=2) pada ruang terstandarisasi [0, 1],
    mencetak koordinat centroid ke terminal, dan mengembalikan metrik untuk UI.
    """
    global _cached_final_kmeans
    if _cached_final_kmeans is not None and not force_recompute:
        return _cached_final_kmeans

    if not os.path.exists(DATASET_PATH):
        return None

    df_original = pd.read_csv(DATASET_PATH)
    fitur = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']

    # Salin data dan terapkan Min-Max Normalization [0, 1] pada K6 & K7 (sesuai Persamaan 8)
    df_norm = df_original[fitur].copy().astype(float)
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_norm[['K6', 'K7']] = scaler.fit_transform(df_norm[['K6', 'K7']])
    data_matrix_norm = df_norm.values

    # 1. Pelatihan SOM (28x28 = 784 neuron) pada ruang [0, 1]
    som = MiniSom(
        x=28,
        y=28,
        input_len=8,
        sigma=14.0,
        learning_rate=0.5,
        neighborhood_function='gaussian',
        random_seed=42
    )
    som.pca_weights_init(data_matrix_norm)
    som.train_random(data_matrix_norm, 100)

    # Ekstrak 784 prototype vectors dalam ruang [0, 1]
    som_weights = som.get_weights()
    prototypes_norm = som_weights.reshape(-1, som_weights.shape[2])

    # 2. Eksekusi K-Means Final (Konfigurasi Reproducible sesuai Manuskrip)
    kmeans = KMeans(
        n_clusters=2,
        init='k-means++',
        n_init=10,              # Eksplisit 10 kali inisialisasi centroid
        max_iter=300,
        tol=1e-4,
        algorithm='lloyd',
        random_state=42
    )
    cluster_labels = kmeans.fit_predict(prototypes_norm)

    unique_labels, counts = np.unique(cluster_labels, return_counts=True)
    distribution = {
        f"C{int(label) + 1}": int(count)
        for label, count in zip(unique_labels, counts)
    }

    # 3. Cetak koordinat centroid dalam ruang optimasi terstandarisasi [0, 1]
    df_centroids_norm = pd.DataFrame(
        kmeans.cluster_centers_,
        columns=fitur,
        index=['Cluster_0', 'Cluster_1']
    )

    print("\n=== HASIL KONVERGENSI MODEL FINAL SOM-K-MEANS (K=2) ===")
    print(f"Konvergen pada iterasi ke-: {kmeans.n_iter_} (dari maks. 300)")
    print(f"Final WCSS (Inertia)      : {kmeans.inertia_:.4f}")
    print(f"Distribusi Node per Klaster: {distribution}")
    print("\n=== FINAL CENTROIDS (STANDARDIZED [0, 1] SPACE) ===")
    print(df_centroids_norm.round(4))
    print("=========================================================\n")

    # 4. Hitung juga koordinat centroid dalam skala operasional asli (untuk interpretasi kebijakan)
    centroids_orig_array = kmeans.cluster_centers_.copy()
    centroids_orig_array[:, [5, 6]] = scaler.inverse_transform(centroids_orig_array[:, [5, 6]])
    df_centroids_orig = pd.DataFrame(
        centroids_orig_array,
        columns=fitur,
        index=['Cluster_0', 'Cluster_1']
    )

    _cached_final_kmeans = {
        "n_clusters": 2,
        "init": "k-means++",
        "n_init": 10,
        "max_iter": 300,
        "tol": "1e-4",
        "algorithm": "lloyd",
        "random_state": 42,
        "n_iter": int(kmeans.n_iter_),
        "converged": bool(kmeans.n_iter_ < 300),
        "wcss": round(float(kmeans.inertia_), 4),
        "empty_clusters": int(2 - len(unique_labels)),
        "distribution": distribution,
        "centroids": np.round(kmeans.cluster_centers_, 4).tolist(),
        "centroids_norm": df_centroids_norm.round(4).to_dict(orient='index'),
        "centroids_orig": df_centroids_orig.round(4).to_dict(orient='index'),
        "df_centroids_norm": df_centroids_norm.round(4),
        "df_centroids_orig": df_centroids_orig.round(4)
    }
    return _cached_final_kmeans


# ==========================================
# 1. ROUTER HALAMAN WEB (FRONT-END)
# ==========================================
@app.route('/')
@app.route('/som')
def som_process():
    return render_template('som.html', title="SOM Process")


@app.route('/kmeans')
def kmeans_process():
    convergence_info = run_final_som_kmeans()
    return render_template(
        'kmeans.html',
        title="K-Means Process",
        convergence=convergence_info
    )


@app.route('/validation')
def validation_model():
    return render_template('validation.html', title="Validation Model")


@app.route('/insight')
def insight_cluster():
    return render_template('insight.html', title="Insight Cluster")


@app.route('/mapped-distribution')
def show_mapped_distribution():
    try:
        df_original = pd.read_csv(DATASET_PATH)
        features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
        data_matrix = df_original[features].values

        som = MiniSom(x=28, y=28, input_len=8, sigma=14.0, learning_rate=0.5, random_seed=42)
        som.random_weights_init(data_matrix)
        som.train_random(data_matrix, 100000)

        qe = som.quantization_error(data_matrix)
        te = som.topographic_error(data_matrix)

        som_weights = som.get_weights()
        prototypes_2d_to_1d = som_weights.reshape(-1, som_weights.shape[2])

        kmeans = KMeans(
            n_clusters=2,
            init='k-means++',
            n_init=10,
            max_iter=300,
            tol=1e-4,
            algorithm='lloyd',
            random_state=42
        )
        node_labels = kmeans.fit_predict(prototypes_2d_to_1d)

        original_labels = []
        for x in data_matrix:
            bmu = som.winner(x)
            index_1d = (bmu[0] * 28) + bmu[1]
            cluster_assignment = node_labels[index_1d]
            original_labels.append(cluster_assignment)

        df_original['Final_Cluster'] = original_labels

        unique_nodes, node_counts = np.unique(node_labels, return_counts=True)
        cadre_counts = df_original['Final_Cluster'].value_counts().sort_index().values

        distribution_data = {
            "C1": {
                "name": "Comprehensive Performers",
                "nodes": int(node_counts[0]),
                "cadres": int(cadre_counts[0]),
                "cadre_percentage": round((cadre_counts[0] / len(df_original)) * 100, 2)
            },
            "C2": {
                "name": "Operational Trade-off",
                "nodes": int(node_counts[1]),
                "cadres": int(cadre_counts[1]),
                "cadre_percentage": round((cadre_counts[1] / len(df_original)) * 100, 2)
            }
        }

        return render_template(
            'mapped_distribution.html',
            dist=distribution_data,
            total_cadres=len(df_original),
            qe=round(qe, 4),
            te=round(te, 4)
        )

    except Exception as e:
        return f"An internal error occurred during mapping: {str(e)}", 500


def build_cluster_profile_tables(result):
    """
    Menyusun DataFrame profil centroid dalam ruang standar [0, 1] dan skala operasional asli
    untuk ditampilkan pada halaman cluster_profile.html.
    """
    df_norm = result["df_centroids_norm"]
    df_orig = result["df_centroids_orig"]

    indicator_descriptions = {
        'K1': 'Meeting Discipline',
        'K2': 'Family Map Update',
        'K3': 'New SIGA Reporting',
        'K4': 'PUS Map Update',
        'K5': 'Counseling Intensity',
        'K6': 'Non-MKJP Recruitment',
        'K7': 'MKJP Recruitment',
        'K8': 'Active User Maintenance'
    }

    # Tabel 1: Format matriks langsung (Cluster_0 & Cluster_1 vs K1..K8) di ruang [0, 1]
    table_norm_html = df_norm.to_html(
        classes='table table-bordered table-hover text-center align-middle mb-0',
        index=True,
        justify='center',
        float_format=lambda x: f"{x:.4f}"
    )

    # Tabel 2: Format perbandingan per indikator (Standardized [0, 1] vs Original Scale)
    profile_df = pd.DataFrame(index=df_norm.columns)
    profile_df['Operational Indicator'] = profile_df.index.map(indicator_descriptions.get)
    profile_df['Cluster_0 / C1 (Standardized [0, 1])'] = df_norm.loc['Cluster_0'].values
    profile_df['Cluster_0 / C1 (Original Scale)'] = df_orig.loc['Cluster_0'].values
    profile_df['Cluster_1 / C2 (Standardized [0, 1])'] = df_norm.loc['Cluster_1'].values
    profile_df['Cluster_1 / C2 (Original Scale)'] = df_orig.loc['Cluster_1'].values
    profile_df = profile_df.round(4)

    table_combined_html = profile_df.to_html(
        classes='table table-bordered table-hover text-center align-middle mb-0',
        index=True,
        justify='center',
        float_format=lambda x: f"{x:.4f}"
    )

    return table_norm_html, table_combined_html


@app.route('/cluster-profile')
def show_cluster_profile():
    try:
        if not os.path.exists(DATASET_PATH):
            return f"Error: Dataset {DATASET_PATH} tidak ditemukan.", 404

        result = run_final_som_kmeans()
        if result is None:
            return "Error: Gagal memproses model SOM-K-Means.", 500

        # Cetak ulang ke terminal saat halaman /cluster-profile dibuka
        print("\n=== FINAL CENTROIDS (STANDARDIZED [0, 1] SPACE) ===")
        print(result["df_centroids_norm"])

        table_norm_html, table_combined_html = build_cluster_profile_tables(result)

        return render_template(
            'cluster_profile.html',
            title="Cluster Profile",
            table_data=table_combined_html,
            table_norm=table_norm_html,
            convergence=result
        )

    except Exception as e:
        return f"An internal error occurred: {str(e)}", 500


# ==========================================
# 2. MESIN KOMPUTASI ALGORITMA (API BACK-END)
# ==========================================
@app.route('/api/som-extract', methods=['POST'])
def api_som_extract():
    try:
        if not os.path.exists(DATASET_PATH):
            return jsonify({"status": "error", "message": f"Dataset {DATASET_PATH} tidak ditemukan."}), 404

        params = request.get_json()
        grid_x, grid_y = int(params.get('grid_x', 28)), int(params.get('grid_y', 28))
        iterations = int(params.get('iterations', 100))

        df = pd.read_csv(DATASET_PATH)
        features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
        available_features = [col for col in features if col in df.columns]

        df_norm = df[available_features].copy().astype(float)
        if 'K6' in df_norm.columns and 'K7' in df_norm.columns:
            scaler = MinMaxScaler(feature_range=(0, 1))
            df_norm[['K6', 'K7']] = scaler.fit_transform(df_norm[['K6', 'K7']])
        data_matrix = df_norm.values

        som = MiniSom(
            x=grid_x,
            y=grid_y,
            input_len=data_matrix.shape[1],
            sigma=grid_x / 2.0,
            learning_rate=0.5,
            neighborhood_function='gaussian',
            random_seed=42
        )
        som.pca_weights_init(data_matrix)
        som.train_random(data_matrix, iterations)
        weights = som.get_weights()

        prototypes = []
        for i in range(grid_x):
            for j in range(grid_y):
                prototypes.append({
                    "node": f"Node_{i}_{j}",
                    "features": weights[i, j].tolist()
                })

        return jsonify({"status": "success", "prototypes": prototypes, "total_nodes": len(prototypes)})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/kmeans-hybrid', methods=['POST'])
def api_kmeans_hybrid():
    try:
        params = request.get_json()
        input_type = params.get('input_type', 'dataset')
        min_k, max_k = int(params.get('min_k', 2)), int(params.get('max_k', 10))

        if input_type == 'prototypes':
            prototypes = params.get('prototypes', [])
            if not prototypes:
                return jsonify({"status": "error", "message": "Data prototipe kosong."}), 400
            data_matrix = np.array([item['features'] for item in prototypes])
        else:
            if not os.path.exists(DATASET_PATH):
                return jsonify({"status": "error", "message": f"Dataset {DATASET_PATH} tidak ditemukan."}), 404
            df = pd.read_csv(DATASET_PATH)
            features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
            available_features = [col for col in features if col in df.columns]
            df_norm = df[available_features].copy().astype(float)
            if 'K6' in df_norm.columns and 'K7' in df_norm.columns:
                scaler = MinMaxScaler(feature_range=(0, 1))
                df_norm[['K6', 'K7']] = scaler.fit_transform(df_norm[['K6', 'K7']])
            data_matrix = df_norm.values

        max_k = min(max_k, len(data_matrix) - 1)

        results = []
        for k in range(min_k, max_k + 1):
            kmeans = KMeans(
                n_clusters=k,
                init='k-means++',
                n_init=10,
                max_iter=300,
                tol=1e-4,
                algorithm='lloyd',
                random_state=42
            )
            labels = kmeans.fit_predict(data_matrix)
            wcss = kmeans.inertia_
            silhouette_avg = silhouette_score(data_matrix, labels) if k > 1 else 0

            unique_labels, counts = np.unique(labels, return_counts=True)
            distribution = {f"C{int(label) + 1}": int(count) for label, count in zip(unique_labels, counts)}
            empty_clusters = int(k - len(unique_labels))

            print(f"[K={k}] Konvergen pada iterasi ke-{kmeans.n_iter_} / 300 | WCSS={wcss:.4f} | Empty={empty_clusters}")

            results.append({
                "k": k,
                "n_iter": int(kmeans.n_iter_),
                "max_iter": 300,
                "n_init": 10,
                "tol": 1e-4,
                "algorithm": "lloyd",
                "converged": bool(kmeans.n_iter_ < 300),
                "empty_clusters": empty_clusters,
                "wcss": round(float(wcss), 4),
                "silhouette": round(float(silhouette_avg), 4),
                "distribution": distribution,
                "centroids": np.round(kmeans.cluster_centers_, 4).tolist()
            })

        return jsonify({
            "status": "success",
            "config": {
                "init": "k-means++",
                "n_init": 10,
                "max_iter": 300,
                "tol": 1e-4,
                "algorithm": "lloyd",
                "random_state": 42
            },
            "scenarios": results
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/get-insight', methods=['POST'])
def api_get_insight():
    try:
        params = request.get_json()
        k = int(params.get('k', 2))
        prototypes = params.get('prototypes', [])

        if not prototypes:
            return jsonify({"status": "error", "message": "Data prototipe kosong."}), 400

        data_matrix = np.array([item['features'] for item in prototypes])

        kmeans = KMeans(
            n_clusters=k,
            init='k-means++',
            n_init=10,
            max_iter=300,
            tol=1e-4,
            algorithm='lloyd',
            random_state=42
        )
        labels = kmeans.fit_predict(data_matrix)
        centroids = kmeans.cluster_centers_.tolist()

        scatter_data = []
        for i, row in enumerate(data_matrix):
            scatter_data.append({
                "x": round(float(row[4]), 4),
                "y": round(float(row[6]), 4),
                "cluster": int(labels[i])
            })

        return jsonify({
            "status": "success",
            "k_optimal": k,
            "n_iter": int(kmeans.n_iter_),
            "scatter": scatter_data,
            "centroids": centroids
        }), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)