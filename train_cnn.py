"""
train_cnn.py — CNN Training Script for OsteoScan AI
=====================================================
Trains a MobileNetV2-based CNN on bone X-ray / DXA images to classify:
  • Normal
  • Osteopenia
  • Osteoporosis

Usage
-----
  python train_cnn.py

Expected dataset folder structure
----------------------------------
  dxa_images/
    train/
      Normal/          ← put normal bone scan images here
      Osteopenia/      ← put osteopenia scan images here
      Osteoporosis/    ← put osteoporosis scan images here
    val/               (optional — created automatically if absent)
      Normal/
      Osteopenia/
      Osteoporosis/

Output
------
  cnn_osteoporosis_model.h5   (saved next to this script / in PARENT_DIR)
"""

import os
import pathlib
import shutil
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── TensorFlow / Keras ───────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import (
        ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    )
    print(f"[INFO] TensorFlow version: {tf.__version__}")
except ImportError:
    raise SystemExit(
        "TensorFlow is not installed.\n"
        "Install it with:  pip install tensorflow"
    )

# ── Config ───────────────────────────────────────────────────────────────────
BASE_DIR    = pathlib.Path(__file__).parent
DATA_DIR    = BASE_DIR / 'dxa_images'
TRAIN_DIR   = DATA_DIR / 'train'
VAL_DIR     = DATA_DIR / 'val'
MODEL_OUT   = BASE_DIR / 'cnn_osteoporosis_model.h5'

CLASSES     = ['Normal', 'Osteopenia', 'Osteoporosis']
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 16
EPOCHS_FINE = 20        # fine-tuning epochs
EPOCHS_HEAD = 5         # head-only epochs before fine-tuning
VAL_SPLIT   = 0.20      # fraction if no val/ folder exists


# ── Auto-split train→val if val/ missing ─────────────────────────────────────
def create_val_split(train_dir, val_dir, val_fraction):
    print("[INFO] val/ directory not found — creating from train/ split …")
    for cls in CLASSES:
        src_cls = pathlib.Path(train_dir) / cls
        dst_cls = pathlib.Path(val_dir)   / cls
        dst_cls.mkdir(parents=True, exist_ok=True)

        imgs = list(src_cls.glob('*'))
        imgs = [p for p in imgs if p.suffix.lower() in
                {'.jpg','.jpeg','.png','.bmp','.tiff','.webp'}]
        random.shuffle(imgs)
        n_val = max(1, int(len(imgs) * val_fraction))

        for img in imgs[:n_val]:
            shutil.copy(str(img), str(dst_cls / img.name))
        print(f"  {cls}: {len(imgs)} total → {n_val} val")

if not VAL_DIR.exists():
    if not TRAIN_DIR.exists():
        raise SystemExit(
            f"Training data not found at {TRAIN_DIR}.\n"
            "Please create  dxa_images/train/<class>/  folders and add scan images."
        )
    create_val_split(TRAIN_DIR, VAL_DIR, VAL_SPLIT)


# ── Data generators ──────────────────────────────────────────────────────────
train_gen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    shear_range=0.05,
    zoom_range=0.10,
    horizontal_flip=True,
    brightness_range=[0.85, 1.15],
    fill_mode='nearest'
)

val_gen = ImageDataGenerator(rescale=1./255)

train_ds = train_gen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', classes=CLASSES, shuffle=True
)
val_ds = val_gen.flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
    class_mode='categorical', classes=CLASSES, shuffle=False
)

print(f"[INFO] Train samples: {train_ds.samples}  |  Val samples: {val_ds.samples}")
print(f"[INFO] Class indices: {train_ds.class_indices}")


# ── Model: MobileNetV2 transfer learning ─────────────────────────────────────
base_model = MobileNetV2(
    weights='imagenet', include_top=False,
    input_shape=(*IMG_SIZE, 3)
)
base_model.trainable = False          # freeze backbone initially

inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(CLASSES), activation='softmax')(x)

model = models.Model(inputs, outputs)
model.summary()


# ── Phase 1: train head only ─────────────────────────────────────────────────
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n[PHASE 1] Training classification head …")
model.fit(
    train_ds, epochs=EPOCHS_HEAD, validation_data=val_ds,
    callbacks=[EarlyStopping(patience=3, restore_best_weights=True)]
)


# ── Phase 2: fine-tune last 40 layers of backbone ────────────────────────────
base_model.trainable = True
for layer in base_model.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

callbacks = [
    ModelCheckpoint(str(MODEL_OUT), save_best_only=True,
                    monitor='val_accuracy', verbose=1),
    EarlyStopping(monitor='val_accuracy', patience=6,
                  restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                      patience=3, min_lr=1e-7, verbose=1)
]

print("\n[PHASE 2] Fine-tuning MobileNetV2 …")
history = model.fit(
    train_ds, epochs=EPOCHS_FINE, validation_data=val_ds,
    callbacks=callbacks
)


# ── Evaluate ─────────────────────────────────────────────────────────────────
loss, acc = model.evaluate(val_ds)
print(f"\n[RESULT] Validation accuracy: {acc*100:.2f}%  |  Loss: {loss:.4f}")

model.save(str(MODEL_OUT))
print(f"[INFO] Model saved → {MODEL_OUT}")


# ── Plot training curves ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(history.history['accuracy'],     label='Train Acc')
axes[0].plot(history.history['val_accuracy'], label='Val Acc')
axes[0].set_title('Accuracy'); axes[0].legend()

axes[1].plot(history.history['loss'],     label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Val Loss')
axes[1].set_title('Loss'); axes[1].legend()

plot_path = BASE_DIR / 'cnn_training_curves.png'
plt.tight_layout()
plt.savefig(str(plot_path))
print(f"[INFO] Training curves saved → {plot_path}")
