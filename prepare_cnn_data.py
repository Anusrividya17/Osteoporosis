"""
prepare_cnn_data.py
====================
Reads dataset.csv, derives osteoporosis class from T-scores (WHO criteria),
then copies DXA scan images from static/imge/ into the CNN training folder:

  dxa_images/
    train/
      Normal/
      Osteopenia/
      Osteoporosis/
    val/
      Normal/
      Osteopenia/
      Osteoporosis/

Run from the project root:
  python prepare_cnn_data.py
"""

import csv, os, shutil, random, pathlib

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = pathlib.Path(__file__).parent
CSV_PATH    = BASE_DIR / 'dataset.csv'
IMG_SRC     = BASE_DIR / 'flask_app' / 'static' / 'imge'
DATA_DIR    = BASE_DIR / 'dxa_images'
TRAIN_DIR   = DATA_DIR / 'train'
VAL_DIR     = DATA_DIR / 'val'
VAL_SPLIT   = 0.20
CLASSES     = ['Normal', 'Osteopenia', 'Osteoporosis']
random.seed(42)

# ── WHO classification from T-score ──────────────────────────────────────────
def classify(row):
    """Derive class from the minimum T-score across all three sites."""
    try:
        scores = [
            float(row['SPINE_TSCORE']),
            float(row['HIP_TSCORE']),
            float(row['HIPNECK_TSCORE']),
        ]
        t = min(scores)           # WHO uses the lowest site
    except (ValueError, KeyError):
        return None

    if t >= -1.0:
        return 'Normal'
    elif t >= -2.5:
        return 'Osteopenia'
    else:
        return 'Osteoporosis'

# ── Create output folders ─────────────────────────────────────────────────────
for split in [TRAIN_DIR, VAL_DIR]:
    for cls in CLASSES:
        (split / cls).mkdir(parents=True, exist_ok=True)

# ── Read CSV and build ID → class mapping ────────────────────────────────────
id_to_class = {}
with open(CSV_PATH, encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        pid   = row['IDENTIFIER_1'].strip()
        label = classify(row)
        if label:
            id_to_class[pid] = label

print(f"[INFO] Total labelled patients in CSV: {len(id_to_class)}")

# Count distribution
from collections import Counter
dist = Counter(id_to_class.values())
for cls in CLASSES:
    print(f"  {cls}: {dist[cls]}")

# ── Scan image folder and match to patient IDs ────────────────────────────────
copied = Counter()
skipped = 0
all_images = list(IMG_SRC.glob('*.png')) + list(IMG_SRC.glob('*.jpg')) + list(IMG_SRC.glob('*.jpeg'))

print(f"\n[INFO] Total images found: {len(all_images)}")

# Group images by patient ID (filename stem before first hyphen or underscore)
patient_images = {}
for img in all_images:
    stem = img.stem  # e.g. "10002-1" or "10002"
    # Extract patient ID: digits at the start
    pid = stem.split('-')[0].split('_')[0]
    patient_images.setdefault(pid, []).append(img)

matched = 0
for pid, imgs in patient_images.items():
    label = id_to_class.get(pid)
    if label is None:
        skipped += 1
        continue

    # Split images of this patient into train/val
    random.shuffle(imgs)
    n_val = max(1, int(len(imgs) * VAL_SPLIT)) if len(imgs) > 1 else 0

    for i, img in enumerate(imgs):
        split = VAL_DIR if i < n_val else TRAIN_DIR
        dst   = split / label / img.name
        if not dst.exists():
            shutil.copy2(str(img), str(dst))
        copied[label] += 1
        matched += 1

print(f"\n[INFO] Matched patients: {len(patient_images) - skipped}  |  Unmatched (no CSV entry): {skipped}")
print(f"[INFO] Total images copied: {matched}")
print("\n[INFO] Training set distribution:")
for cls in CLASSES:
    n_train = len(list((TRAIN_DIR / cls).glob('*')))
    n_val   = len(list((VAL_DIR   / cls).glob('*')))
    print(f"  {cls}: train={n_train}, val={n_val}")

print("\n[DONE] Images organised. Now run:  python train_cnn.py")
