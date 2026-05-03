import joblib
import pandas as pd
import json
import os

from sklearn.metrics import f1_score
from config import ACTIVE_MODEL_PATH


def test_champion_vs_challenger():
    with open('metrics.json', 'r') as f:
        metrics = json.load(f)
    skor_champion = metrics['champion_f1_score']
    
    assert os.path.exists(ACTIVE_MODEL_PATH), f"🚨 File {ACTIVE_MODEL_PATH} tidak ditemukan!"

    pipeline = joblib.load(ACTIVE_MODEL_PATH)
    
    df_test = pd.read_csv('data/test_data.csv')
    X_test = df_test.drop('target', axis=1)
    y_true = df_test['target']
    
    y_pred = pipeline.predict(X_test)
    skor_challenger = f1_score(y_true, y_pred, average='macro')
    
    print(f"\n🏆 Skor Champion Lama : {skor_champion:.4f}")
    print(f"⚔️ Skor Challenger Baru: {skor_challenger:.4f}")
    
    assert skor_challenger >= skor_champion, (
        f"🚨 DEPLOYMENT DIBATALKAN! "
        f"Model baru ({skor_challenger:.4f}) lebih buruk dari model lama ({skor_champion:.4f})."
    )
    
    metrics['champion_f1_score'] = skor_challenger
    with open('metrics.json', 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print("Challenger Menang! Skor baru berhasil disimpan.")

def test_output_consistency():
    pipeline = joblib.load(ACTIVE_MODEL_PATH)
    sample_data = pd.read_csv('data/test_data.csv').iloc[[0]].drop('target', axis=1)
    prediction = pipeline.predict(sample_data)
    
    assert prediction[0] in [0, 1], "🚨 Output model bukan 0 atau 1!"