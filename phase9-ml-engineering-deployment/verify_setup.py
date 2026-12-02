#!/usr/bin/env python3
"""
verify_setup.py - Environment & Dataset Verification for Phase 9
Checks installed libraries, datasets, and containerization prerequisites.
"""
import importlib
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

REQUIRED_PACKAGES = [
    ("fastapi", "FastAPI"),
    ("uvicorn", "Uvicorn (ASGI server)"),
    ("pydantic", "Pydantic v2"),
    ("httpx", "HTTPX (Test client)"),
    ("joblib", "Joblib (Pipeline serialization)"),
    ("numpy", "NumPy"),
    ("scipy", "SciPy (Statistical drift tests)"),
    ("pandas", "Pandas"),
    ("sklearn", "Scikit-Learn"),
    ("matplotlib", "Matplotlib"),
    ("mlflow", "MLflow (Experiment tracking)"),
    ("pytest", "Pytest (Unit & integration tests)"),
    ("streamlit", "Streamlit (Frontend dashboard)")
]

REQUIRED_DATASETS = [
    "nairobi_maize_weekly.csv",
    "national_market_panel.csv",
    "covariates_weather_fuel.csv",
    "production_stream_drift.csv"
]

def check_python():
    v = sys.version_info
    print(f"🐍 Python version: {v.major}.{v.minor}.{v.micro}", end=" ")
    if v.major >= 3 and v.minor >= 9:
        print("✅ [OK]")
        return True
    print("❌ [FAILED: Requires Python >= 3.9]")
    return False

def check_packages():
    print("\n📦 Checking Required Python Packages:")
    missing = []
    for pkg_name, display_name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  ✅ {display_name:<30} v{ver}")
        except ImportError:
            print(f"  ❌ {display_name:<30} NOT INSTALLED")
            missing.append(pkg_name)
    return missing

def check_datasets():
    print("\n📊 Checking Course Datasets:")
    missing_data = []
    for d in REQUIRED_DATASETS:
        p = DATA_DIR / d
        if p.exists():
            size_kb = round(p.stat().st_size / 1024, 1)
            print(f"  ✅ {d:<32} ({size_kb} KB)")
        else:
            print(f"  ❌ {d:<32} MISSING")
            missing_data.append(d)
    return missing_data

def check_docker():
    print("\n🐳 Checking Containerization Infrastructure:")
    docker_bin = shutil.which("docker")
    if not docker_bin:
        print("  ⚠️ Docker binary not found in PATH (Optional for Lessons 0-4, required for Lessons 5-6).")
        return False
    try:
        res = subprocess.run([docker_bin, "--version"], capture_output=True, text=True, timeout=5)
        print(f"  ✅ {res.stdout.strip()}")
        return True
    except Exception as e:
        print(f"  ⚠️ Docker found but daemon unreachable ({e})")
        return False

def main():
    print("=" * 65)
    print("🚀 Phase 9: Machine Learning Engineering & Deployment Setup Check")
    print("=" * 65)

    py_ok = check_python()
    missing_pkgs = check_packages()
    missing_data = check_datasets()
    docker_ok = check_docker()

    print("\n" + "=" * 65)
    if not missing_pkgs and not missing_data and py_ok:
        print("🎉 ENVIRONMENT READY! All course prerequisites and datasets are in place.")
        print("👉 Start with: jupyter lab notebooks/00_welcome_and_setup.ipynb")
    else:
        print("⚠️ ACTION ITEMS:")
        if missing_pkgs:
            print(f"  1. Install missing libraries:\n     pip install -r requirements.txt")
        if missing_data:
            print(f"  2. Generate missing datasets:\n     python generate_data.py")
    print("=" * 65)

if __name__ == "__main__":
    main()
