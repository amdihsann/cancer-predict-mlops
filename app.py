import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Predict breast cancer", page_icon="🔬", layout="centered")

@st.cache_resource
def load_model_and_features():
    model_path = os.path.join('models', 'logreg_cancer.joblib')
    features_path = os.path.join('models', 'fitur_model.joblib')
    
    pipeline = joblib.load(model_path)
    features = joblib.load(features_path)
    return pipeline, features

try:
    pipeline_model, feature_names = load_model_and_features()
except FileNotFoundError:
    st.error("🚨 Gagal memuat model.")
    st.stop()

st.title("🔬 Sistem Cerdas Deteksi Tumor")
st.markdown("Sistem ini memprediksi apakah tumor bersifat **Malignant (Ganas)** atau **Benign (Jinak)** berdasarkan data klinis hasil lab.")
st.divider()

st.success("Engine Machine Learning (Logistic Regression) berhasil dimuat dan siap melayani inferensi.")

st.subheader("📋 Input Data Medis")
st.markdown("Silakan masukkan nilai parameter sel tumor yang dianalisis:")


with st.form("prediction_form"):
    # Kita bagi 20 fitur menjadi 4 kolom agar ringkas secara vertikal
    col1, col2, col3, col4 = st.columns(4)
    
    # Inisialisasi dictionary kosong untuk menyimpan input user
    input_data = {}
    
    # Melakukan looping secara pintar untuk merender input secara otomatis
    # daripada menulis st.number_input 20 kali secara manual.
    for i, feature in enumerate(feature_names):
        # Memilih kolom tempat input akan dirender
        if i % 4 == 0:
            target_col = col1
        elif i % 4 == 1:
            target_col = col2
        elif i % 4 == 2:
            target_col = col3
        else:
            target_col = col4
        
        with target_col:
            # Gunakan number_input. Kita set value default ke 0.0
            # format="%.4f" memastikan input bisa menerima desimal kecil.
            input_data[feature] = st.number_input(
                label=feature, 
                value=0.0000, 
                format="%.4f",
                step=0.0100
            )
            
    submit_button = st.form_submit_button(label="🔍 Analisis Risiko Tumor")

if submit_button:
    # 1. Konversi dictionary input menjadi Pandas DataFrame 1 baris
    # Model scikit-learn membutuhkan input berupa dataframe 2D (baris dan kolom)
    input_df = pd.DataFrame([input_data])
    
    # 2. Lakukan Prediksi (Inferensi) menggunakan pipeline (sudah termasuk Scaling dan LogReg)
    st.write("🔄 Menganalisis pola seluler...")
    prediction = pipeline_model.predict(input_df)
    
    # Prediksi biasanya berupa array [0] atau [1]
    hasil_prediksi = prediction[0]
    
    st.divider()
    st.subheader("💡 Hasil Diagnostik Cerdas")
    
    if hasil_prediksi == 0:
        st.error("⚠️ **HASIL: MALIGNANT (TUMOR GANAS)**")
        st.markdown("Sistem mendeteksi pola sel anomali yang agresif. Pasien direkomendasikan untuk segera melakukan tes biopsi lanjutan.")
    else:
        st.success("✅ **HASIL: BENIGN (TUMOR JINAK)**")
        st.markdown("Struktur sel terpantau stabil. Pasien direkomendasikan untuk pemantauan berkala.")