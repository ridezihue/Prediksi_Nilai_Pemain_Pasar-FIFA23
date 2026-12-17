# Prediksi Nilai Pasar Pemain Liga Eropa (FIFA 23)

Aplikasi Streamlit Kelompok 11 (Analisis Data Multivariat, UNESA): perbandingan OLS, Stepwise AIC, dan Ridge.
Logika analisis ada di `adm_core.py` (disalin dari notebook), tampilan di `app.py`.

## 1. Siapkan data (sekali saja, di komputermu)
```
pip install -r requirements.txt
python prepare_data.py "male_players (legacy).csv"      # boleh juga berkas .zip
```
Hasilnya `data/fifa23_eropa.csv` (sekitar 11.770 baris, kecil, aman untuk GitHub). Baris yang tercetak harus
menunjukkan `Liga Eropa 13241`, `Tanpa GK 11775`, `data bersih: 11770`.

## 2. Jalankan lokal
```
streamlit run app.py
```

## 3. Deploy gratis ke Streamlit Community Cloud
1. Buat repositori GitHub, unggah SELURUH isi folder ini, termasuk `data/fifa23_eropa.csv`.
2. Buka https://share.streamlit.io, login dengan GitHub, klik **Create app**.
3. Pilih repositori, branch `main`, Main file path `app.py`, lalu **Deploy**.
4. Tautan `https://<nama>.streamlit.app` itulah yang kamu tunjukkan ke dosen.

Catatan: pemuatan pertama sekitar 20 sampai 60 detik (melatih model dan validasi silang), setelah itu di-cache.
Jangan unggah CSV mentah besar ke GitHub (batas 100 MB per berkas); cukup berkas hasil `prepare_data.py`.
