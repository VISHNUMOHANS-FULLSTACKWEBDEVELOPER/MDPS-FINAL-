import sys
from pathlib import Path

# Add project root to path
ROOT = Path(r"c:\Users\user\Desktop\PcP\Multi_Disease_Diagnostic_System")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.disease_mapper import predict_all_diseases, get_top_diseases

def test_sample():
    # Sample Input: Age 65, Male, CP 3, Trestbps 160, Chol 250, FBS 1
    sample_data = {
        "age": 65,
        "sex": 1,  # Male
        "cp": 3,   # Asymptomatic/Typical Angina depending on scale, usually 3 is highest
        "trestbps": 160,
        "chol": 250,
        "fbs": 1,
        "restecg": 1,
        "thalach": 120,
        "exang": 1,
        "oldpeak": 2.5,
        "slope": 2,
        "ca": 1,
        "thal": 3
    }
    
    print(f"--- Sample Prediction (Cardiology) ---")
    print(f"Input: {sample_data}")
    
    # Run prediction for Cardiology
    feature_names = list(sample_data.keys())
    predictions = predict_all_diseases(sample_data, "Cardiology", feature_names)
    top_3 = get_top_diseases(predictions, top_k=3)
    
    print("\nTop 3 Predictions:")
    for i, info in enumerate(top_3):
        disease = info.get('disease_name')
        prob = info.get('probability')
        risk = info.get('risk_level', 'Unknown')
        print(f"{i+1}. {disease}: {prob:.1%} (Risk: {risk})")
        print(f"   Symptoms: {', '.join(info.get('symptoms', []))}")

if __name__ == "__main__":
    test_sample()
