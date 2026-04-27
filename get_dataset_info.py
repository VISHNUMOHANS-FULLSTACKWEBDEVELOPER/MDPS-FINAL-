import pandas as pd
import os

data_dir = r"c:\Users\user\Desktop\PcP\Multi_Disease_Diagnostic_System\data"
datasets = [
    'heart.csv', 'liver.csv', 'diabetes.csv', 'lung.csv', 
    'parkinsons.csv', 'breast_cancer.csv', 
    'combined_cardio_metabolic_liver.csv', 
    'combined_cardio_metabolic.csv', 
    'combined_cardio_liver.csv', 
    'combined_respiratory_metabolic.csv', 
    'combined_cardio_respiratory.csv'
]

for ds in datasets:
    path = os.path.join(data_dir, ds)
    if os.path.exists(path):
        try:
            df = pd.read_csv(path)
            print(f"{ds}: {df.shape}")
        except Exception as e:
            print(f"{ds}: Error reading file - {e}")
    else:
        print(f"{ds}: File not found")
