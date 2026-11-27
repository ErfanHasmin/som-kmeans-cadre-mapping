from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from flask import Flask, jsonify, request
import pandas as pd
import numpy as np
from minisom import MiniSom
import json

app = Flask(__name__)

def execute_som_architecture(data_path, grid_x, grid_y, iterations, learning_rate, sigma):
    """
    Fungsi inti untuk mengeksekusi ekstraksi topologi SOM (Lapisan Pertama).
    """
    # 1. Akuisisi Data
    df = pd.read_csv(data_path)
    
    # 2. Seleksi Fitur (Fokus pada kriteria kinerja K1 - K8)
    features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
    available_features = [col for col in features if col in df.columns]
    
    if not available_features:
        # Jika nama kolom berbeda, ekstrak seluruh kolom matriks numerik
        data_matrix = df.select_dtypes(include=[np.number]).values
    else:
        data_matrix = df[available_features].values

    # 3. Inisialisasi Arsitektur Jaringan SOM
    input_dimensions = data_matrix.shape[1]
    som_network = MiniSom(x=grid_x, y=grid_y, 
                          input_len=input_dimensions, 
                          sigma=sigma, 
                          learning_rate=learning_rate)
    
    # Inisialisasi bobot neuron secara acak menggunakan sebaran data asli
    som_network.random_weights_init(data_matrix)
    
    # 4. Proses Pelatihan (Kompetisi, Adaptasi, dan Pembaruan Bobot)
    som_network.train_random(data_matrix, iterations)
    
    # 5. Ekstraksi Vektor Prototipe Akhir
    prototype_weights = som_network.get_weights()
    
    # 6. Pemetaan Best Matching Unit (BMU) untuk setiap baris data
    bmu_labels = []
    for x in data_matrix:
        winner_node = som_network.winner(x)
        bmu_labels.append(f"Node_{winner_node[0]}_{winner_node[1]}")
        
    df['BMU_Node'] = bmu_labels
    
    return prototype_weights, df

@app.route('/api/som-extract', methods=['POST', 'GET'])
def api_som_extract():
    """
    Endpoint (API) untuk mengeksekusi proses SOM dan mengembalikan vektor bobot.
    """
    try:
        # Parameter komputasi dapat dikonfigurasi secara dinamis melalui JSON request
        params = request.get_json() if request.is_json else {}
        
        # Konfigurasi topologi jaringan (Default: 2x2 = 4 Node)
        grid_x = params.get('grid_x', 2)
        grid_y = params.get('grid_y', 2)
        iterations = params.get('iterations', 100)
        learning_rate = params.get('learning_rate', 0.5)
        sigma = params.get('sigma', 1.5)
        
        # Eksekusi fungsi analitik
        file_name = 'laporankinerja-for-som.csv'
        weights, df_mapped = execute_som_architecture(
            file_name, grid_x, grid_y, iterations, learning_rate, sigma
        )
        
        # Restrukturisasi matriks bobot untuk kemudahan proses Lapisan Kedua (K-Means)
        formatted_weights = []
        for i in range(grid_x):
            for j in range(grid_y):
                formatted_weights.append({
                    "node": f"Node_{i}_{j}",
                    "features": weights[i, j].tolist()
                })
        
        # Mengembalikan JSON Response
        response_payload = {
            "status": "success",
            "message": "Arsitektur topologi SOM berhasil diekstraksi.",
            "topology_size": f"{grid_x}x{grid_y}",
            "iterations": iterations,
            "prototypes": formatted_weights,
            "sample_mapping": df_mapped.head(5).to_dict(orient='records')
        }
        
        return jsonify(response_payload), 200

    except FileNotFoundError:
        return jsonify({"status": "error", "message": "Dataset laporankinerja-for-som.csv tidak ditemukan di direktori."}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": f"Terjadi kesalahan komputasi: {str(e)}"}), 500

def evaluate_kmeans_scenarios(data_matrix, min_k=2, max_k=10):
    """
    Fungsi komputasi untuk menguji skenario K-Means C2 hingga C10 
    dan menghitung metrik validasi internal (Elbow & Silhouette).
    """
    evaluation_results = []
    
    # Looping iterasi untuk Skenario C2 sampai C10
    for k in range(min_k, max_k + 1):
        # Inisialisasi dan fitting model K-Means
        kmeans_model = KMeans(n_clusters=k, init='k-means++', max_iter=300, n_init=10, random_state=42)
        cluster_labels = kmeans_model.fit_predict(data_matrix)
        
        # Kalkulasi Metrik Evaluasi
        # 1. Elbow Method (Within-Cluster Sum of Squares / Inertia)
        wcss = kmeans_model.inertia_
        
        # 2. Silhouette Coefficient (-1 hingga 1)
        # Catatan: Silhouette membutuhkan minimal 2 klaster untuk dapat dihitung
        silhouette_avg = silhouette_score(data_matrix, cluster_labels)
        
        # Ekstraksi Centroid
        centroids = kmeans_model.cluster_centers_.tolist()
        
        # Menyimpan matriks hasil per skenario
        evaluation_results.append({
            "scenario": f"C{k}",
            "number_of_clusters": k,
            "elbow_wcss": round(wcss, 4),
            "silhouette_score": round(silhouette_avg, 4),
            "centroids": centroids
        })
        
    return evaluation_results

@app.route('/api/kmeans-hybrid', methods=['POST', 'GET'])
def api_kmeans_hybrid():
    """
    Endpoint (API) untuk mengeksekusi skenario K-Means pada vektor prototipe
    atau dataset pra-pemrosesan.
    """
    try:
        # Pada arsitektur hibrida murni, data_matrix diambil dari output SOM (Prototipe).
        # Untuk simulasi ini, kita membaca matriks dataset secara langsung atau menerima payload JSON.
        params = request.get_json() if request.is_json else {}
        
        # Flag untuk menentukan apakah input dari SOM Prototypes atau Dataset Asli
        input_type = params.get('input_type', 'dataset') 
        
        if input_type == 'dataset':
            # Membaca data langsung
            df = pd.read_csv('laporankinerja.csv')
            features = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']
            available_features = [col for col in features if col in df.columns]
            
            if not available_features:
                data_matrix = df.select_dtypes(include=[np.number]).values
            else:
                data_matrix = df[available_features].values
        else:
            # Jika menggunakan output SOM, data_matrix diparsing dari request JSON
            som_prototypes = params.get('prototypes', [])
            if not som_prototypes:
                return jsonify({"status": "error", "message": "Vektor prototipe SOM tidak ditemukan dalam request."}), 400
            
            # Ekstraksi nilai matriks dari JSON prototipe
            data_matrix = np.array([item['features'] for item in som_prototypes])

        # Eksekusi evaluasi skenario C2 - C10
        min_cluster = params.get('min_cluster', 2)
        max_cluster = params.get('max_cluster', 10)
        
        scenario_results = evaluate_kmeans_scenarios(data_matrix, min_cluster, max_cluster)
        
        # Mengembalikan JSON Response
        response_payload = {
            "status": "success",
            "message": "Evaluasi skenario K-Means C2-C10 berhasil dieksekusi.",
            "data_shape": data_matrix.shape,
            "scenarios": scenario_results
        }
        
        return jsonify(response_payload), 200

    except FileNotFoundError:
        return jsonify({"status": "error", "message": "Dataset laporankinerja_2.csv tidak ditemukan."}), 404
    except Exception as e:
        return jsonify({"status": "error", "message": f"Terjadi kesalahan komputasi K-Means: {str(e)}"}), 500

    
if __name__ == '__main__':
    # Menjalankan server lokal pada port 5000
    app.run(debug=True, host='0.0.0.0', port=5000)