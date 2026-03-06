import os
import subprocess
import sys

scripts = [
    "01_data_ingestion.py",
    "02_feature_engineering.py",
    "03_data_split.py",
    "04_model_tuning_trees.py",
    "05_model_mlp.py",
    "06_shap_analysis.py",
    "07_stacking.py",
    "08_independent_validation.py"
]

def run_pipeline():
    print("🌟 STARTING SOIL MOISTURE PIPELINE 🌟")
    for script in scripts:
        print(f"\n{'='*60}")
        print(f"🚀 RUNNING: {script}")
        print(f"{'='*60}")
        
        # Execute the script
        result = subprocess.run([sys.executable, script])
        
        if result.returncode != 0:
            print(f"❌ ERROR: Pipeline stopped at {script} due to an error.")
            sys.exit(1)
            
    print("\n✅ ALL STEPS EXECUTED SUCCESSFULLY!")

if __name__ == "__main__":
    run_pipeline()
