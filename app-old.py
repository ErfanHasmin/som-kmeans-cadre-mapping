from flask import Flask, render_template
import pandas as pd
import pymysql

app = Flask(__name__)

# Konfigurasi Koneksi MySQL Sesuai Parameter Baru
DB_CONFIG = {
    'host': '103.151.20.180',
    'port': 3306,
    'user': 'remote',
    'password': 'RemoteSikede2025',
    'database': 'sikede',
    'charset': 'utf8mb4'
}

def get_data_from_mysql(query):
    """Fungsi untuk membuat koneksi ke MySQL dan mengambil data menggunakan Pandas"""
    connection = pymysql.connect(
        host=DB_CONFIG['host'],
        port=DB_CONFIG['port'],
        user=DB_CONFIG['user'],
        password=DB_CONFIG['password'],
        database=DB_CONFIG['database'],
        charset=DB_CONFIG['charset']
    )
    try:
        df = pd.read_sql(query, connection)
        return df
    finally:
        connection.close()

@app.route('/')
def halaman_1():
    """Menampilkan 20 data pertama dari tabel detail_laporan"""
    try:
        query = "SELECT * FROM detail_laporan LIMIT 20"
        df = get_data_from_mysql(query)
        
        df.columns = df.columns.str.strip() # Bersihkan spasi nama kolom
        semua_data = df.to_dict(orient='records')
        kolom = df.columns.tolist()
        
        return render_template('halaman1.html', data=semua_data, kolom=kolom, active_page='home')
    except Exception as e:
        return f"Terjadi kesalahan saat mengambil data dari database: {e}"

@app.route('/rekap/data')
def rekap_data():
    """Menampilkan rekap data setiap tahun dan detail bulanan (2024-2026) untuk status_detail = ACCEPTED"""
    try:
        # 1. Query Rekap Tahunan (Semua Tahun)
        query_tahunan = """
            SELECT tahun, COUNT(*) as jumlah_accepted 
            FROM detail_laporan 
            WHERE TRIM(status_detail) = 'ACCEPTED' 
            GROUP BY tahun 
            ORDER BY tahun ASC
        """
        rekap_df = get_data_from_mysql(query_tahunan)
        rekap_tahunan_data = rekap_df.to_dict(orient='records')
        
        # 2. Query Rekap Bulanan khusus tahun 2024, 2025, dan 2026
        # Catatan: Sesuaikan nama kolom 'bulan' jika di database kamu menggunakan format angka (1-12) atau nama bulan.
        query_bulanan = """
            SELECT tahun, bulan, COUNT(*) as jumlah_accepted 
            FROM detail_laporan 
            WHERE TRIM(status_detail) = 'ACCEPTED' 
              AND tahun IN (2024, 2025, 2026)
            GROUP BY tahun, bulan
            ORDER BY tahun ASC, bulan ASC
        """
        bulanan_df = get_data_from_mysql(query_bulanan)
        rekap_bulanan_data = bulanan_df.to_dict(orient='records')
        
        return render_template(
            'rekap_data.html', 
            rekap=rekap_tahunan_data, 
            bulanan=rekap_bulanan_data, 
            active_page='rekap_data'
        )
    except Exception as e:
        return f"Terjadi kesalahan saat memproses rekap data: {e}"
    
@app.route('/rekap/kader')
def rekap_kader():
    """Menampilkan rekapitulasi bulanan berdasarkan UPT dan Tahun (2024-2026)"""
    try:
        # Query mengambil data ACCEPTED dikelompokkan berdasarkan UPT, tahun, dan bulan
        # Pastikan kolom 'upt' sesuai dengan nama kolom di tabel detail_laporan Anda
        query = """
            SELECT upt, tahun, bulan, COUNT(*) as jumlah 
            FROM detail_laporan 
            WHERE TRIM(status_detail) = 'ACCEPTED' 
              AND tahun IN (2024, 2025, 2026)
            GROUP BY upt, tahun, bulan
            ORDER BY upt ASC, tahun ASC, bulan ASC
        """
        df = get_data_from_mysql(query)
        
        # Ambil daftar unik UPT yang ada untuk looping di HTML
        daftar_upt = df['upt'].unique().tolist() if not df.empty else []
        
        data_kader = df.to_dict(orient='records')
        
        return render_template(
            'rekap_kader.html', 
            data=data_kader, 
            daftar_upt=daftar_upt, 
            active_page='rekap_kader'
        )
    except Exception as e:
        return f"Terjadi kesalahan saat memproses rekap kader: {e}"
               
@app.route('/rekap/kader_detail')
def kader_detail():
    """Menampilkan 10 kader SUB PPKBD terbanyak per bulan selama tahun 2025 (Anti-Error)"""
    try:
        # 1. Query kita buat lebih luas menggunakan LIKE agar tidak terganggu typo spasi/huruf besar-kecil
        query = """
            SELECT upt, id_kader,nama_kader, bulan, COUNT(*) as jumlah_laporan
            FROM detail_laporan
            WHERE TRIM(status_detail) = 'ACCEPTED'
              AND TRIM(jenis_kader) = 'SUB PPKB'
              AND tahun = 2025
            GROUP BY upt, id_kader,nama_kader, bulan
            ORDER BY upt ASC, bulan ASC, jumlah_laporan DESC
						
						
        """
        df = get_data_from_mysql(query)
        
        if df.empty:
            return render_template('kader_detail.html', chart_data={}, daftar_upt=[], active_page='rekap_kader_detail')

        # 2. PERBAIKAN UTAMA: Paksa kolom bulan menjadi Angka (Integer)
        # Jika di DB tertulis "01" atau "1" (String), ini akan mengubahnya murni jadi angka 1
        df['bulan'] = pd.to_numeric(df['bulan'], errors='coerce').fillna(0).astype(int)
        
        # Hapus data yang tidak memiliki nama kader atau UPT
        df = df.dropna(subset=['upt', 'nama_kader'])

        daftar_upt = df['upt'].unique().tolist()
        chart_data = {}
        dropdown_upt = []
        
        for upt in daftar_upt:
            upt_str = str(upt).strip()
            # Sanitasi ID UPT untuk Javascript
            upt_id = upt_str.replace(' ', '_').replace('.', '_').replace('-', '_')
            chart_data[upt_id] = {}
            dropdown_upt.append({'id': upt_id, 'nama': upt_str.upper()})
            
            # Filter Data per UPT
            df_upt = df[df['upt'] == upt]
            
            for m in range(1, 13):
                # Karena df['bulan'] sudah dipaksa jadi Integer, filter dengan angka (m) sekarang pasti cocok!
                df_bulan = df_upt[df_upt['bulan'] == m]
                top_10 = df_bulan.head(10)
                
                chart_data[upt_id][str(m)] = {
                    "labels": [str(nama) for nama in top_10['nama_kader'].tolist()],
                    "data": [int(jumlah) for jumlah in top_10['jumlah_laporan'].tolist()]
                }
                
        return render_template(
            'kader_detail.html', 
            chart_data=chart_data, 
            daftar_upt=dropdown_upt,
            active_page='rekap_kader_detail'
        )
    except Exception as e:
        return f"Terjadi kesalahan saat memproses detail kader: {e}"

@app.route('/rekap/penolakan')
def rekap_penolakan():
    """Menampilkan rekapitulasi alasan penolakan oleh Admin UPT dan Admin Sistem"""
    try:
        # 1. Query Alasan Terbanyak oleh Admin UPT (Hanya mengambil data yang tidak ACCEPTED dan tidak kosong)
        query_upt = """
            SELECT alasan_upt, COUNT(*) as jumlah 
            FROM detail_laporan 
            WHERE UPPER(TRIM(status_detail)) != 'ACCEPTED' 
              AND alasan_upt IS NOT NULL 
              AND TRIM(alasan_upt) != ''
            GROUP BY alasan_upt 
            ORDER BY jumlah DESC 
            LIMIT 20
        """
        df_upt = get_data_from_mysql(query_upt)
        data_upt = df_upt.to_dict(orient='records')

        # 2. Query Alasan Terbanyak oleh Admin Sistem
        query_admin = """
            SELECT alasan_admin, COUNT(*) as jumlah 
            FROM detail_laporan 
            WHERE UPPER(TRIM(status_detail)) != 'ACCEPTED' 
              AND alasan_admin IS NOT NULL 
              AND TRIM(alasan_admin) != ''
            GROUP BY alasan_admin 
            ORDER BY jumlah DESC 
            LIMIT 20
        """
        df_admin = get_data_from_mysql(query_admin)
        data_admin = df_admin.to_dict(orient='records')
        
        return render_template(
            'rekap_penolakan.html', 
            data_upt=data_upt, 
            data_admin=data_admin, 
            active_page='rekap_penolakan'
        )
    except Exception as e:
        return f"Terjadi kesalahan saat memproses rekap penolakan: {e}"
        
if __name__ == '__main__':
    app.run(debug=True)
