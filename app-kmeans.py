from flask import request # Pastikan sudah mengimpor request di bagian paling atas app.py
from flask import Flask, render_template
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import io
import base64
import os

# Set matplotlib backend to non-GUI to prevent Flask threading issues
import matplotlib
matplotlib.use('Agg')

app = Flask(__name__)

# Constants
INPUT_FILE = 'laporankinerja.csv'
OUTPUT_FILE = 'laporankinerja-cluster.csv'
FEATURES = ['K1', 'K2', 'K3', 'K4', 'K5', 'K6', 'K7', 'K8']

def get_base64_plot(fig):
    """Converts a matplotlib figure to a base64 string for HTML embedding."""
    img = io.BytesIO()
    fig.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf-8')
    plt.close(fig)
    return plot_url

@app.route('/')
def index():
    """Renders the main navigation menu."""
    return render_template('index.html')

@app.route('/kmeans')
def process_kmeans():
    """Process K-Means from k=2 to 10, saves the file, and returns cluster counts."""
    if not os.path.exists(INPUT_FILE):
        return "Dataset not found. Please ensure laporankinerja.csv is in the root directory."

    df = pd.read_csv(INPUT_FILE)
    
    # Drop rows with NaN in features to prevent KMeans errors
    df_clean = df.dropna(subset=FEATURES).copy()
    X = df_clean[FEATURES]

    cluster_counts_summary = {}

    for k in range(2, 11):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        
        # Add column to dataframe
        col_name = f'{k}cluster'
        df_clean[col_name] = labels
        
        # Calculate amount of data per cluster
        counts = pd.Series(labels).value_counts().sort_index().to_dict()
        cluster_counts_summary[k] = counts

    # Save the dataframe with new cluster columns
    df_clean.to_csv(OUTPUT_FILE, index=False)

    return render_template('kmeans.html', summary=cluster_counts_summary, output_file=OUTPUT_FILE)

@app.route('/elbow')
def process_elbow():
    """Calculates WCSS (Inertia) for Elbow Method and displays the plot."""
    if not os.path.exists(INPUT_FILE):
        return "Dataset not found."

    df = pd.read_csv(INPUT_FILE).dropna(subset=FEATURES)
    X = df[FEATURES]

    wcss = {}
    for k in range(2, 11):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        wcss[k] = kmeans.inertia_

    # Generate Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(wcss.keys()), list(wcss.values()), marker='o', linestyle='-', color='b')
    ax.set_title('Elbow Method for Optimal k')
    ax.set_xlabel('Number of Clusters (k)')
    ax.set_ylabel('WCSS (Inertia)')
    ax.grid(True)
    
    plot_url = get_base64_plot(fig)

    return render_template('elbow.html', wcss_data=wcss, plot_url=plot_url)

@app.route('/silhouette')
def process_silhouette():
    """Calculates Silhouette Score and displays the plot."""
    if not os.path.exists(INPUT_FILE):
        return "Dataset not found."

    df = pd.read_csv(INPUT_FILE).dropna(subset=FEATURES)
    X = df[FEATURES]

    silhouette_scores = {}
    for k in range(2, 11):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X)
        score = silhouette_score(X, labels)
        silhouette_scores[k] = score

    # Generate Plot
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(silhouette_scores.keys()), list(silhouette_scores.values()), marker='s', linestyle='-', color='g')
    ax.set_title('Silhouette Score for Optimal k')
    ax.set_xlabel('Number of Clusters (k)')
    ax.set_ylabel('Silhouette Score')
    ax.grid(True)
    
    plot_url = get_base64_plot(fig)

    return render_template('silhouette.html', silhouette_data=silhouette_scores, plot_url=plot_url)

@app.route('/optimal-cluster')
def optimal_cluster():
    """Renders page 4 with PCA dimensionality reduction to show the entire population clusters clearly."""
    if not os.path.exists(OUTPUT_FILE):
        return "Clustering output file not found. Please run the K-Means process (Page 1) first."

    df = pd.read_csv(OUTPUT_FILE)
    selected_upt = request.args.get('filter_upt', 'All')

    upt_list = sorted(df['upt'].dropna().unique().tolist())
    
    df_filtered = df.copy()
    if selected_upt != 'All':
        df_filtered = df_filtered[df_filtered['upt'] == selected_upt]

    # Bersihkan data null pada fitur
    df_plot = df_filtered.dropna(subset=FEATURES).copy()

    fig, ax = plt.subplots(figsize=(10, 7))

    if len(df_plot) > 0:
        # 1. Standardisasi data agar skala K6/K7 setara dengan K1-K5
        scaler = StandardScaler()
        scaled_X = scaler.fit_transform(df_plot[FEATURES])
        
        # 2. Reduksi 8 Dimensi menjadi 2 Dimensi menggunakan PCA
        pca = PCA(n_components=2)
        pca_components = pca.fit_transform(scaled_X)
        
        # 3. Plotting grafik dengan komponen PCA
        scatter = ax.scatter(
            pca_components[:, 0], 
            pca_components[:, 1], 
            c=df_plot['7cluster'], 
            cmap='Set1', # Palet warna yang tegas
            alpha=0.7, 
            edgecolors='w', 
            s=60
        )
        
        ax.set_title(f'Population Distribution of 7 Clusters (PCA 2D Projection)\nUPT: {selected_upt}')
        ax.set_xlabel('Principal Component 1 (Data Variance X)')
        ax.set_ylabel('Principal Component 2 (Data Variance Y)')
        ax.grid(True, linestyle='--', alpha=0.5)
        
        legend1 = ax.legend(*scatter.legend_elements(), title="Cluster (k=7)", loc="best")
        ax.add_artist(legend1)
    
    plot_url = get_base64_plot(fig)

    table_data = df_plot.head(100).to_dict(orient='records')
    total_rows = len(df_plot)

    return render_template(
        'optimal_cluster.html',
        upt_list=upt_list,
        selected_upt=selected_upt,
        plot_url=plot_url,
        table_data=table_data,
        total_rows=total_rows
    )

if __name__ == '__main__':
    app.run(debug=True)