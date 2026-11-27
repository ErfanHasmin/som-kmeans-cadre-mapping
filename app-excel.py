from flask import Flask, render_template
import pandas as pd

app = Flask(__name__)

# Fungsi untuk membaca data Excel
def read_excel_data():
    # Ganti 'data.xlsx' dengan nama file Excel kamu yang sebenarnya
    df = pd.read_excel('data.xlsx')
    
    # Membersihkan nama kolom dari spasi berlebih agar tidak error
    df.columns = df.columns.str.strip()
    return df

@app.route('/')
def halaman_1():
    """Menampilkan 20 data pertama dari file Excel"""
    try:
        df = read_excel_data()
        
        # Mengambil 20 data teratas saja
        df_20 = df.head(20)
        
        # Mengubah DataFrame 20 data tersebut menjadi list of dictionaries
        semua_data = df_20.to_dict(orient='records')
        kolom = df_20.columns.tolist()
        
        return render_template('halaman1.html', data=semua_data, kolom=kolom)
    except Exception as e:
        return f"Terjadi kesalahan saat membaca file: {e}"

@app.route('/rekap')
def halaman_2():
    """Menampilkan rekap data setiap tahun untuk status_detail = ACCEPTED"""
    try:
        df = read_excel_data()
        
        # 1. Filter data hanya yang status_detail-nya 'ACCEPTED'
        # Gunakan .str.strip() untuk menghindari error karena spasi tak terlihat
        df_filtered = df[df['status_detail'].astype(str).str.strip() == 'ACCEPTED'].copy()
        
        # 2. Pastikan kolom 'tahun' tipenya integer/string (bukan float jika ada baris kosong)
        # Jika kolom berupa tanggal penuh (misal: 2026-05-20), ganti baris bawah dengan:
        # df_filtered['tahun'] = pd.to_datetime(df_filtered['tahun']).dt.year
        df_filtered['tahun'] = df_filtered['tahun'].fillna(0).astype(int)
        
        # 3. Lakukan GroupBy berdasarkan 'tahun' dan hitung jumlahnya (rekap)
        rekap_df = df_filtered.groupby('tahun').size().reset_index(name='jumlah_accepted')
        
        # Urutkan berdasarkan tahun terbaru
        rekap_df = rekap_df.sort_values(by='tahun', ascending=False)
        
        rekap_data = rekap_df.to_dict(orient='records')
        
        return render_template('halaman2.html', rekap=rekap_data)
    except Exception as e:
        return f"Terjadi kesalahan saat memproses rekap: {e}"

if __name__ == '__main__':
    app.run(debug=True)