import json
import os

criteria_dir = r"c:\Users\user\Desktop\PcP\Multi_Disease_Diagnostic_System\disease_criteria"
files = [
    'cardiologist_diseases.json', 
    'endocrinology_diseases.json', 
    'gastroenterology_diseases.json', 
    'neurology_diseases.json', 
    'oncology_diseases.json', 
    'pulmonology_diseases.json'
]

total = 0
for f in files:
    path = os.path.join(criteria_dir, f)
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f_in:
            data = json.load(f_in)
            count = len(data.get('diseases', []))
            print(f"{f}: {count}")
            total += count

print(f"Total: {total}")
