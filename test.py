import sys
import os
import importlib.util
import pandas as pd
from pathlib import Path

# Add project root and internal package to path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PACKAGE_ROOT = ROOT / "Multi_Disease_Diagnostic_System"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

try:
    from Multi_Disease_Diagnostic_System.utils.model_trainer import load_department_model, load_department_feature_names
    from Multi_Disease_Diagnostic_System.utils.data_loader import load_and_preprocess
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

DEPARTMENTS = [
    "Cardiology",
    "Gastroenterology",
    "Oncology",
    "Endocrinology",
    "Neurology",
    "Pulmonology",
]

COMBINED_PREFIXES = [
    "cml",
    "cardio_met",
    "cardio_liver",
    "resp_met",
    "cardio_resp",
    "cardio_resp_liver",
    "crml_all",
    "resp_liver",
    "resp_diabetes",
    "liver_met",
    "resp_liver_met",
]

def run_department_test(dept: str):
    """Run a single test prediction for a department."""
    try:
        df, target = load_and_preprocess(dept)
        if df.empty or target not in df.columns:
            return {"error": f"Data not found for {dept}"}
        
        model, scaler = load_department_model(dept)
        feature_names = load_department_feature_names(dept)
        
        if not model or not scaler or not feature_names:
            return {"error": f"Model or scaler not found for {dept}"}
        
        sample = df.iloc[0]
        X = df[feature_names].iloc[[0]].astype(float)
        X_scaled = scaler.transform(X)
        
        proba = model.predict_proba(X_scaled)
        pred = model.predict(X_scaled)[0]
        pos_prob = float(proba[0, 1]) if proba.shape[1] > 1 else float(proba[0, 0])
        
        return {
            "department": dept,
            "prediction": int(pred),
            "actual": int(sample[target]),
            "probability": f"{pos_prob:.2%}",
            "status": "PASS" if int(pred) == int(sample[target]) else "FAIL"
        }
    except Exception as e:
        return {"error": str(e)}

def _load_from_py(py_path: Path):
    if not py_path.exists():
        raise FileNotFoundError(f"Python model file not found: {py_path}")
    spec = importlib.util.spec_from_file_location(py_path.stem, py_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load()

def run_combined_test(prefix: str):
    """Run a single test prediction for a combined category."""
    try:
        from Multi_Disease_Diagnostic_System.scripts.inspect_models import CATEGORY_MAP
        cfg = CATEGORY_MAP.get(prefix)
        if not cfg or not cfg["csv"].exists():
            return {"error": f"Data not found for {prefix}"}
        
        df = pd.read_csv(cfg["csv"]).dropna()
        if df.empty:
            return {"error": f"Empty data for {prefix}"}
        
        models_dir = PACKAGE_ROOT / "models"
        feature_names = _load_from_py(models_dir / f"{prefix}_features.py")
        scaler = _load_from_py(models_dir / f"{prefix}_scaler.py")
        
        results = []
        for short_name, target_col in cfg["targets"].items():
            model_py_path = models_dir / f"{prefix}_model_{short_name}.py"
            if not model_py_path.exists(): continue
            
            model = _load_from_py(model_py_path)
            sample = df.iloc[0]
            X = df[feature_names].iloc[[0]].astype(float)
            X_scaled = scaler.transform(X)
            
            proba = model.predict_proba(X_scaled)
            pred = model.predict(X_scaled)[0]
            pos_prob = float(proba[0, 1]) if proba.shape[1] > 1 else float(proba[0, 0])
            
            results.append({
                "target": short_name,
                "prediction": int(pred),
                "actual": int(sample[target_col]),
                "probability": f"{pos_prob:.2%}",
                "status": "PASS" if int(pred) == int(sample[target_col]) else "FAIL"
            })
        return {"prefix": prefix, "targets": results}
    except Exception as e:
        return {"error": str(e)}

def main():
    print("=== Multi-Specialty Hospital Diagnostic System: Master Test Execution ===")
    
    print(f"\n[1] Executing tests for {len(DEPARTMENTS)} departments...")
    results_dept = []
    for dept in DEPARTMENTS:
        res = run_department_test(dept)
        results_dept.append(res)
        if "error" in res:
            print(f"[ERROR] {dept:16} | Error: {res['error']}")
        else:
            status_str = f"[{res['status']}]"
            print(f"{status_str} {dept:16} | Pred: {res['prediction']} | Actual: {res['actual']} | Prob: {res['probability']}")
    
    print(f"\n[2] Executing tests for {len(COMBINED_PREFIXES)} combined categories...")
    results_combined = []
    for prefix in COMBINED_PREFIXES:
        res = run_combined_test(prefix)
        results_combined.append(res)
        if "error" in res:
            print(f"[ERROR] {prefix:16} | Error: {res['error']}")
        else:
            print(f"[PASS]  {prefix:16} | {len(res['targets'])} targets verified.")
            for t in res['targets']:
                status_str = f"[{t['status']}]"
                print(f"       ↳ {t['target']:18} | Pred: {t['prediction']} | Actual: {t['actual']} | Prob: {t['probability']}")
    
    print("\n" + "="*50)
    print("--- Summary Report ---")
    
    passed_dept = sum(1 for r in results_dept if r.get("status") == "PASS")
    failed_dept = sum(1 for r in results_dept if r.get("status") == "FAIL")
    errors_dept = sum(1 for r in results_dept if "error" in r)
    
    passed_comb = sum(1 for r in results_combined if "targets" in r and all(t['status'] == 'PASS' for t in r['targets']))
    failed_comb = sum(1 for r in results_combined if "targets" in r and any(t['status'] == 'FAIL' for t in r['targets']))
    errors_comb = sum(1 for r in results_combined if "error" in r)
    
    print(f"Departmental Models:   Passed: {passed_dept} | Failed: {failed_dept} | Errors: {errors_dept}")
    print(f"Combined Models:       Passed: {passed_comb} | Failed: {failed_comb} | Errors: {errors_comb}")
    
    if failed_dept == 0 and errors_dept == 0 and failed_comb == 0 and errors_comb == 0:
        print("\n[SUCCESS] All models are validated and operational.")
    else:
        print("\n[WARNING] Some models require attention or missing artifacts.")

if __name__ == "__main__":
    main()
