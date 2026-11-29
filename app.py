import streamlit as st
import pandas as pd
import joblib
from config import ACTIVE_MODEL_PATH, FEATURE_MODEL_PATH

st.set_page_config(page_title="Predict breast cancer", page_icon="🔬", layout="centered")

@st.cache_resource
def load_model_and_features():
    pipeline = joblib.load(ACTIVE_MODEL_PATH)
    features = joblib.load(FEATURE_MODEL_PATH)
    return pipeline, features

try:
    pipeline_model, feature_names = load_model_and_features()
except FileNotFoundError:
    st.error("🚨 Gagal memuat model.")
    st.stop() #untuk memberhentikan skrip py secara instan 

st.title("🔬 Sistem Cerdas Deteksi Tumor")
st.markdown("Sistem ini memprediksi apakah tumor bersifat **Malignant (Ganas)** atau **Benign (Jinak)** berdasarkan data klinis hasil lab.")
st.divider() #buat garis horizontal pembatas

st.success(f"Engine Machine Learning {ACTIVE_MODEL_PATH} berhasil dimuat dan siap melayani inferensi.")

st.subheader("📋 Input Data Medis")
st.markdown("Silakan masukkan nilai parameter sel tumor yang dianalisis:")

with st.form("prediction_form"):
    col1, col2, col3, col4 = st.columns(4)
    
    input_data = {}

    for i, feature in enumerate(feature_names):
        if i % 4 == 0:
            target_col = col1
        elif i % 4 == 1:
            target_col = col2
        elif i % 4 == 2:
            target_col = col3
        else:
            target_col = col4
        
        with target_col:
            input_data[feature] = st.number_input(
                label=feature, 
                value=0.0000, 
                format="%.4f",
                step=0.0100
            )
            
    submit_button = st.form_submit_button(label="🔍 Analisis Risiko Tumor")

if submit_button:
    input_df = pd.DataFrame([input_data])
    
    st.write("🔄 Menganalisis pola seluler...")
    prediction = pipeline_model.predict(input_df)
 
    hasil_prediksi = prediction[0]
    
    st.divider()
    st.subheader("💡 Hasil Diagnostik Cerdas")
    
    if hasil_prediksi == 0:
        st.error("⚠️ **HASIL: MALIGNANT (TUMOR GANAS)**")
        st.markdown("Sistem mendeteksi pola sel anomali yang agresif. Pasien direkomendasikan untuk segera melakukan tes biopsi lanjutan.")
    else:
        st.success("✅ **HASIL: BENIGN (TUMOR JINAK)**")
        st.markdown("Struktur sel terpantau stabil. Pasien direkomendasikan untuk pemantauan berkala.")