"""
prepare_dataset.py
------------------
Setup script — run ONCE before training.

Does three things:
  1. Verifies the FER-2013 dataset structure
  2. Downloads haarcascade_frontalface_default.xml into haarcascade/
  3. Prints a summary of image counts per class

Usage:
    python prepare_dataset.py
"""

import os
import sys
import urllib.request
from pathlib import Path

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
TRAIN_DIR   = os.path.join(DATASET_DIR, "train")
TEST_DIR    = os.path.join(DATASET_DIR, "test")
CASCADE_DIR = os.path.join(BASE_DIR, "haarcascade")
CASCADE_XML = os.path.join(CASCADE_DIR, "haarcascade_frontalface_default.xml")

CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/"
    "data/haarcascades/haarcascade_frontalface_default.xml"
)

EXPECTED_EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# ── 1. Verify dataset structure ───────────────────────────────────────
print("=" * 55)
print("  FER-2013 Dataset Verification")
print("=" * 55)

ok = True
for split, split_dir in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
    if not os.path.isdir(split_dir):
        print(f"[ERROR] Missing: {split_dir}")
        ok = False
        continue
    found   = sorted(os.listdir(split_dir))
    missing = set(EXPECTED_EMOTIONS) - set(found)
    if missing:
        print(f"[WARN ] {split}/ -- missing classes: {missing}")
    print(f"\n{split}/")
    for em in EXPECTED_EMOTIONS:
        em_dir = os.path.join(split_dir, em)
        if os.path.isdir(em_dir):
            n   = len([f for f in os.listdir(em_dir)
                       if f.lower().endswith((".png", ".jpg", ".jpeg"))])
            bar = "#" * min(n // 100, 30)
            print(f"  {em:10s}  {n:5d} images  {bar}")
        else:
            print(f"  {em:10s}  [MISSING]")

if ok:
    print("\n[OK] Dataset structure verified.")
else:
    print("\n[WARN] Fix missing directories before training.")

# ── 2. Download Haar Cascade ──────────────────────────────────────────
print("\n" + "=" * 55)
print("  Haar Cascade Setup")
print("=" * 55)

os.makedirs(CASCADE_DIR, exist_ok=True)

if os.path.exists(CASCADE_XML):
    size_kb = os.path.getsize(CASCADE_XML) // 1024
    print(f"[OK] haarcascade already exists ({size_kb} KB)")
else:
    print("[INFO] Downloading haarcascade from OpenCV GitHub ...")
    try:
        urllib.request.urlretrieve(CASCADE_URL, CASCADE_XML)
        size_kb = os.path.getsize(CASCADE_XML) // 1024
        print(f"[OK] Downloaded successfully ({size_kb} KB)")
        print(f"     Saved to: {CASCADE_XML}")
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        print("  Please manually download from:")
        print(f"  {CASCADE_URL}")
        print(f"  and place it in: {CASCADE_DIR}")

# ── 3. Create output directories ──────────────────────────────────────
for d in ["models", "results"]:
    path = os.path.join(BASE_DIR, d)
    os.makedirs(path, exist_ok=True)
    print(f"[OK] Directory ready: {d}/")

print("\n" + "=" * 55)
print("  Setup Complete -- Next Steps")
print("=" * 55)
print("  1. python generate_notebook.py")
print("     -> Creates Emotion_Detection_FER2013.ipynb")
print("  2. Open notebook in Jupyter and run all cells to train")
print("  3. python realtime_emotion.py")
print("     -> Live webcam emotion detection")
print("  4. streamlit run app/streamlit_app.py")
print("     -> Web UI")
