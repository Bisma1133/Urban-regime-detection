"""Run this in the SAME environment as the notebooks (e.g. last cell on Kaggle) and paste the output into requirements.txt."""
import sys, importlib
print("python", sys.version.split()[0])
for name in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "ruptures", "xgboost", "tqdm", "joblib", "pyarrow", "torch", "duckdb"]:
    try:
        m = importlib.import_module(name)
        print(name, getattr(m, "__version__", "n/a"))
    except Exception as e:
        print(name, "not installed")
