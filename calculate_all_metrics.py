import sys
import os
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

# Add project root to path
ROOT = Path(r"c:\Users\user\Desktop\PcP\Multi_Disease_Diagnostic_System")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.data_loader import load_and_preprocess, get_feature_columns

MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

DEPARTMENTS = [
    "Cardiology",
    "Gastroenterology",
    "Oncology",
    "Endocrinology",
    "Neurology",
    "Pulmonology",
]

COMBINED_MAP = {
    "cml": {
        "csv": "combined_cardio_metabolic_liver.csv",
        "targets": {
            "metabolic_syndrome": "target_metabolic_syndrome",
            "multi_morbidity": "target_multi_morbidity",
            "nafld_metabolic": "target_nafld_metabolic",
        },
    },
    "cardio_met": {
        "csv": "combined_cardio_metabolic.csv",
        "targets": {"cardio_metabolic": "target_cardio_metabolic"},
    },
    "cardio_liver": {
        "csv": "combined_cardio_liver.csv",
        "targets": {"cardio_liver": "target_cardio_liver"},
    },
    "resp_met": {
        "csv": "combined_respiratory_metabolic.csv",
        "targets": {"resp_metabolic": "target_resp_metabolic"},
    },
    "cardio_resp": {
        "csv": "combined_cardio_respiratory.csv",
        "targets": {"cardio_respiratory": "target_cardio_respiratory"},
    },
    "cardio_resp_liver": {
        "csv": "combined_cardio_respiratory_liver.csv",
        "targets": {
            "cardio_resp_liver": "target_cardio_resp_liver",
            "multi_morbidity_3": "target_multi_morbidity_3",
        },
    },
    "crml_all": {
        "csv": "combined_all_systems.csv",
        "targets": {
            "multi_system": "target_multi_system",
            "any_condition": "target_any_condition",
        },
    },
}

def get_metrics(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }

def process_departments():
    print("\n--- Department Metrics ---")
    results = {}
    for dept in DEPARTMENTS:
        safe_name = dept.lower().replace(" ", "_")
        model_path = MODELS_DIR / f"{safe_name}_model.joblib"
        scaler_path = MODELS_DIR / f"{safe_name}_scaler.joblib"
        feat_path = MODELS_DIR / f"{safe_name}_features.joblib"
        
        if not all(p.exists() for p in [model_path, scaler_path, feat_path]):
            print(f"[{dept}] Model files missing.")
            continue
            
        df, target = load_and_preprocess(dept)
        if df.empty:
            print(f"[{dept}] Dataset missing.")
            continue
            
        features = joblib.load(feat_path)
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        
        X = df[features]
        y = df[target]
        
        # Use same split as training if possible, or just evaluate on full/test
        # To be safe and consistent with previous output, we evaluate on a 20% test split
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None)
        
        X_test_s = scaler.transform(X_test)
        y_pred = model.predict(X_test_s)
        
        m = get_metrics(y_test, y_pred)
        results[dept] = m
        print(f"{dept:18} | Acc: {m['Accuracy']:.3f} | Prec: {m['Precision']:.3f} | Rec: {m['Recall']:.3f} | F1: {m['F1']:.3f}")
    return results

def process_combined():
    print("\n--- Combined Category Metrics ---")
    results = {}
    for prefix, cfg in COMBINED_MAP.items():
        csv_path = DATA_DIR / cfg["csv"]
        if not csv_path.exists():
            continue
            
        df = pd.read_csv(csv_path).dropna()
        feat_path = MODELS_DIR / f"{prefix}_features.joblib"
        scaler_path = MODELS_DIR / f"{prefix}_scaler.joblib"
        
        if not all(p.exists() for p in [feat_path, scaler_path]):
            continue
            
        features = joblib.load(feat_path)
        scaler = joblib.load(scaler_path)
        
        X = df[features]
        results[prefix] = {}
        
        print(f"\nCategory: {prefix.upper()}")
        for short_name, target_col in cfg["targets"].items():
            model_path = MODELS_DIR / f"{prefix}_model_{short_name}.joblib"
            if not model_path.exists():
                continue
                
            model = joblib.load(model_path)
            y = df[target_col].astype(int)
            
            # Evaluate on full for combined if split isn't easily reproducible
            X_s = scaler.transform(X)
            y_pred = model.predict(X_s)
            
            m = get_metrics(y, y_pred)
            results[prefix][short_name] = m
            print(f"  {short_name:20} | Acc: {m['Accuracy']:.3f} | Prec: {m['Precision']:.3f} | Rec: {m['Recall']:.3f} | F1: {m['F1']:.3f}")
    return results

def shap_example():
    print("\n--- SHAP Example (Cardiology) ---")
    try:
        import shap
        dept = "Cardiology"
        safe_name = dept.lower()
        model = joblib.load(MODELS_DIR / f"{safe_name}_model.joblib")
        scaler = joblib.load(MODELS_DIR / f"{safe_name}_scaler.joblib")
        features = joblib.load(MODELS_DIR / f"{safe_name}_features.joblib")
        
        df, _ = load_and_preprocess(dept)
        sample = df[features].iloc[0:1]
        sample_s = scaler.transform(sample)
        
        # Stacking models might need different explainer, let's try Kernel or Tree if applicable
        # The model is likely a ProbabilityThresholdModel wrapping a StackingModel or a single learner
        base_model = model.base_model if hasattr(model, 'base_model') else model
        
        explainer = shap.Explainer(base_model.predict, scaler.transform(df[features].iloc[:100]))
        shap_values = explainer(sample_s)
        
        importance = dict(zip(features, np.abs(shap_values.values[0])))
        sorted_imp = sorted(importance.items(), key=lambda x: -x[1])[:5]
        
        print(f"Top 5 contributors for Cardiology prediction:")
        for feat, imp in sorted_imp:
            print(f"  {feat:15}: {imp:.4f}")
    except Exception as e:
        print(f"SHAP example failed: {e}")
        # Fallback to feature importance if available
        try:
            dept = "Cardiology"
            safe_name = dept.lower()
            model = joblib.load(MODELS_DIR / f"{safe_name}_model.joblib")
            features = joblib.load(MODELS_DIR / f"{safe_name}_features.joblib")
            base_model = model.base_model if hasattr(model, 'base_model') else model
            if hasattr(base_model, 'feature_importances_'):
                imp = base_model.feature_importances_
                sorted_imp = sorted(zip(features, imp), key=lambda x: -x[1])[:5]
                print(f"Top 5 Feature Importances (RandomForest/GBC) for Cardiology:")
                for f, v in sorted_imp:
                    print(f"  {f:15}: {v:.4f}")
        except:
            print("No feature importance available.")

if __name__ == "__main__":
    process_departments()
    process_combined()
    shap_example()
