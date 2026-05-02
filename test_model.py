import os
import joblib
import pandas as pd

# 1. Tes Ketersediaan File (Mencegah error 'File Not Found')
def test_file_ketersediaan():
    assert os.path.exists('models/logreg_cancer.joblib'), "warning: File model utama hilang!"
    assert os.path.exists('models/fitur_model.joblib'), "warning: File daftar fitur hilang!"

# 2. Tes Integritas Inferensi (Mencegah input/output mismatch)
def test_prediksi_model():
    # Load model
    pipeline = joblib.load('models/logreg_cancer.joblib')
    features = joblib.load('models/fitur_model.joblib')
    
    # Buat data dummy (1 baris pasien dengan angka 0 di semua fiturnya)
    dummy_data = {feat: [0.0] for feat in features}
    df_dummy = pd.DataFrame(dummy_data)
    
    # Lakukan prediksi
    prediksi = pipeline.predict(df_dummy)
    
    # Validasi output secara matematis
    assert len(prediksi) == 1, "Format output salah: Model harus merespons dengan 1 nilai."
    assert prediksi[0] in [0, 1], "Logika fatal: Output harus bernilai 0 (Malignant) atau 1 (Benign)."

# Catatan untuk presentasi: Jika nanti diganti ke Random Forest, 
# cukup ubah nama file .joblib di atas.