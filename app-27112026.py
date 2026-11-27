from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
from minisom import MiniSom
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os

app = Flask(__name__)
DATASET_PATH = 'laporankinerja.csv'

# ==========================================
# 1. ROUTER HALAMAN WEB (FRONT-END)
# ==========================================
@app.route('/')
@app.route('/som')
def som_process():
    return render_template('som.html', title="SOM Process")

@app.route('/kmeans')
def kmeans_process():
    return render_template('kmeans.html', title="K-Means Process")

@app.route('/validation')
def validation_model():
    return render_template('validation.html', title="Validation Model")

@app.route('/insight')
def insight_cluster():
    return render_template('insight.html', title="Insight Cluster")

@app.route('/mapped-distribution')
def show_mapped_distribution():
    try:
        # 1. Load the Original Dataset (23,742 records)
        df_original = pd.read_csv(DATASET_PATH)
        features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
        data_matrix = df_original[features].values
        
        # 2. INITIALIZE AND TRAIN THE SOM 
        som = MiniSom(x=28, y=28, input_len=8, sigma=14.0, learning_rate=0.5, random_seed=42)
        som.random_weights_init(data_matrix)
        som.train_random(data_matrix, 100000) 
        
        # ======================================================
        # CALCULATE SOM QUALITY METRICS (QE & TE)
        # ======================================================
        qe = som.quantization_error(data_matrix)
        te = som.topographic_error(data_matrix)
        
        # 3. Extract SOM Weights (784 prototypes) and Reshape for K-Means
        som_weights = som.get_weights()
        prototypes_2d_to_1d = som_weights.reshape(-1, som_weights.shape[2])
        
        # 4. Apply K-Means to the 784 prototypes
        kmeans = KMeans(n_clusters=2, init='k-means++', max_iter=300, n_init=10, random_state=42)
        node_labels = kmeans.fit_predict(prototypes_2d_to_1d)
        
        # 5. Map Back to Original Observations (23,742 cadres)
        original_labels = []
        for x in data_matrix:
            bmu = som.winner(x)
            index_1d = (bmu[0] * 28) + bmu[1]
            cluster_assignment = node_labels[index_1d]
            original_labels.append(cluster_assignment)
            
        df_original['Final_Cluster'] = original_labels
        
        # 6. Calculate Distributions for the Report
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
        
        # Pass qe and te to the HTML template
        return render_template('mapped_distribution.html', 
                               dist=distribution_data, 
                               total_cadres=len(df_original),
                               qe=round(qe, 4),
                               te=round(te, 4))

    except Exception as e:
        return f"An internal error occurred during mapping: {str(e)}", 500

    
# 1. DEFINE THE MISSING HELPER FUNCTION FIRST
def get_cluster_profile(df, features):
    """
    Calculates the centroids for the clusters and formats them into a presentable table.
    """
    # Calculate the mean (centroid) for each indicator per cluster
    centroids = df.groupby('Cluster')[features].mean()
    
    # Transpose to make Indicators the rows and Clusters the columns
    profile_df = centroids.T
    
    # Rename columns for presentation (0 becomes C1, 1 becomes C2)
    profile_df.columns = [
        'Cluster 1 (C1) - Comprehensive Performers', 
        'Cluster 2 (C2) - Operational Trade-off'
    ]
    
    # Add descriptions for the indicators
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
    
    # Insert the description as the first column
    profile_df.insert(0, 'Operational Indicator', profile_df.index.map(indicator_descriptions.get))
    
    # Round numerical values to 4 decimal places to match your paper's precision
    profile_df = profile_df.round(4)
    
    return profile_df


# 2. DEFINE THE FLASK ROUTE
@app.route('/cluster-profile')
def show_cluster_profile():
    try:
        # Load the actual dataset using the exact path from your API
        if not os.path.exists(DATASET_PATH):
            return f"Error: Dataset {DATASET_PATH} tidak ditemukan.", 404
            
        df = pd.read_csv(DATASET_PATH)
        
        # Select the operational indicators (K1-K8)
        features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
        available_features = [col for col in features if col in df.columns]
        
        if not available_features:
            return "Error: Kolom fitur K1-K8 tidak ditemukan pada dataset.", 400

        data_matrix = df[available_features].values
        
        # Apply K-Means for the optimal cluster configuration (K=2)
        kmeans = KMeans(n_clusters=2, init='k-means++', max_iter=300, n_init=10, random_state=42)
        df['Cluster'] = kmeans.fit_predict(data_matrix)
        
        # Call the helper function defined above
        profile_df = get_cluster_profile(df, available_features)
        
        # Convert to HTML format for the template
        table_html = profile_df.to_html(
            classes='table table-bordered table-hover text-center', 
            index=True, 
            justify='center'
        )
        
        return render_template('cluster_profile.html', table_data=table_html)
        
    except Exception as e:
        return f"An internal error occurred: {str(e)}", 500
    # Load your clustered dataset (replace with your actual data source/database query)
    # df_clustered = pd.read_csv('clustered_data.csv')
    
    # Generate the profile dataframe using the function above
    profile_df = get_cluster_profile(df_clustered)
    
    # Convert the Pandas DataFrame to an HTML table using Bootstrap classes
    table_html = profile_df.to_html(
        classes='table table-bordered table-hover text-center', 
        index=True, 
        justify='center'
    )
    
    return render_template('cluster_profile.html', table_data=table_html)

# ==========================================
# 2. MESIN KOMPUTASI ALGORITMA (API BACK-END)
# ==========================================
@app.route('/api/som-extract', methods=['POST'])
def api_som_extract():
    try:
        if not os.path.exists(DATASET_PATH):
            return jsonify({"status": "error", "message": f"Dataset {DATASET_PATH} tidak ditemukan."}), 404

        params = request.get_json()
        grid_x, grid_y = int(params.get('grid_x', 2)), int(params.get('grid_y', 2))
        iterations = int(params.get('iterations', 100))

        df = pd.read_csv(DATASET_PATH)
        features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
        available_features = [col for col in features if col in df.columns]
        data_matrix = df[available_features].values if available_features else df.select_dtypes(include=[np.number]).values

        # Eksekusi SOM
        som = MiniSom(x=grid_x, y=grid_y, input_len=data_matrix.shape[1], sigma=1.0, learning_rate=0.5)
        som.random_weights_init(data_matrix)
        som.train_random(data_matrix, iterations)
        weights = som.get_weights()

        # Format Vektor Prototipe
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
            data_matrix = df[available_features].values if available_features else df.select_dtypes(include=[np.number]).values

        max_k = min(max_k, len(data_matrix) - 1) # Mencegah error jika K melebihi jumlah data/node
        
        results = []
        for k in range(min_k, max_k + 1):
            kmeans = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=42)
            labels = kmeans.fit_predict(data_matrix)
            wcss = kmeans.inertia_
            silhouette_avg = silhouette_score(data_matrix, labels) if k > 1 else 0
            
            # --- PENAMBAHAN KODE SEBARAN DATA ---
            # Menghitung jumlah anggota untuk setiap klaster yang terbentuk
            unique_labels, counts = np.unique(labels, return_counts=True)
            
            # Memformat hasil sebaran menjadi dictionary { "C1": 150, "C2": 50, ... }
            distribution = {f"C{int(label) + 1}": int(count) for label, count in zip(unique_labels, counts)}
            # ------------------------------------

            results.append({
                "k": k,
                "wcss": round(wcss, 4),
                "silhouette": round(silhouette_avg, 4),
                "distribution": distribution # Mengirim data sebaran ke Front-End
            })

        return jsonify({"status": "success", "scenarios": results})
    
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/api/get-insight', methods=['POST'])
def api_get_insight():
    """
    API khusus untuk mengambil titik koordinat Scatter Plot dan nilai Centroid 
    berdasarkan arsitektur K-Optimal yang dipilih oleh sistem.
    """
    try:
        params = request.get_json()
        k = int(params.get('k', 2)) # Menerima nilai K optimal dari frontend
        prototypes = params.get('prototypes', [])
        
        if not prototypes:
            return jsonify({"status": "error", "message": "Data prototipe kosong."}), 400
            
        # Ekstraksi matriks 8 Dimensi
        data_matrix = np.array([item['features'] for item in prototypes])
        
        # Eksekusi ulang K-Means secara cepat untuk mendapatkan Label dan Centroid
        kmeans = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=42)
        labels = kmeans.fit_predict(data_matrix)
        centroids = kmeans.cluster_centers_.tolist()
        
        # Mapping koordinat untuk Chart.js (Fokus pada K5 dan K7 untuk melihat Trade-Off)
        # Indeks 4 = K5 (Penyuluhan/Administrasi), Indeks 6 = K7 (Capaian Akseptor)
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
            "scatter": scatter_data, 
            "centroids": centroids
        }), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


    try:
        # 1. Load the actual dataset using the exact path from your API
        if not os.path.exists(DATASET_PATH):
            return f"Error: Dataset {DATASET_PATH} tidak ditemukan.", 404
            
        df = pd.read_csv(DATASET_PATH)
        
        # 2. Select the operational indicators (K1-K8)
        features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
        available_features = [col for col in features if col in df.columns]
        
        if not available_features:
            return "Error: Kolom fitur K1-K8 tidak ditemukan pada dataset.", 400

        data_matrix = df[available_features].values
        
        # 3. Apply K-Means for the optimal cluster configuration (K=2)
        # These parameters strictly match your manuscript's methodology table
        kmeans = KMeans(n_clusters=2, init='k-means++', max_iter=300, n_init=10, random_state=42)
        df['Cluster'] = kmeans.fit_predict(data_matrix)
        
        # 4. Generate the profile dataframe (Calculate Centroids)
        centroids = df.groupby('Cluster')[available_features].mean()
        
        # Transpose to make Indicators the rows and Clusters the columns
        profile_df = centroids.T
        
        # Rename columns for presentation (0 becomes C1, 1 becomes C2)
        profile_df.columns = [
            'Cluster 1 (C1) - Comprehensive Performers', 
            'Cluster 2 (C2) - Operational Trade-off'
        ]
        
        # Add descriptions for the indicators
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
        
        # Insert the description as the first column
        profile_df.insert(0, 'Operational Indicator', profile_df.index.map(indicator_descriptions.get))
        
        # Round numerical values to 4 decimal places to match your paper's precision
        profile_df = profile_df.round(4)
        
        # 5. Convert to HTML format for the template
        table_html = profile_df.to_html(
            classes='table table-bordered table-hover text-center', 
            index=True, 
            justify='center'
        )
        
        return render_template('cluster_profile.html', table_data=table_html)
        
    except Exception as e:
        # Graceful error handling if the CSV format is broken or clustering fails
        return f"An internal error occurred: {str(e)}", 500
    
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)