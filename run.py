"""
run.py — Quick launcher for the Satellite Frame Interpolation Demo
Installs any missing Python dependencies then executes pipeline.py.
"""
import subprocess, sys, importlib

REQUIRED = {
    "numpy":       "numpy",
    "cv2":         "opencv-python-headless",
    "matplotlib":  "matplotlib",
    "skimage":     "scikit-image",
    "requests":    "requests",
    "PIL":         "pillow",
    "tqdm":        "tqdm",
}

def ensure_packages():
    missing = []
    for mod, pkg in REQUIRED.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[SETUP] Installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        print("[SETUP] Done.\n")

ensure_packages()

# Run the pipeline
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).parent / "pipeline.py"), run_name="__main__")
