"""
train_efficientnet.py
=====================
Fine-tune EfficientNetB0 on FER-2013 for emotion classification.

Strategy (from dataset analysis):
  - Phase 1: Freeze base, train head only (10 epochs, lr=1e-3)
  - Phase 2: Unfreeze last 30 layers, fine-tune (25 epochs, lr=1e-5, cosine LR)
  - Class weights capped at 5.0 (disgust raw weight = 9.4)
  - Label smoothing 0.1 (FER-2013 has ~10-20% label noise)
  - Mixup augmentation in Phase 2 only (alpha=0.2)
  - No color jitter (images are grayscale)
  - Early stopping patience=7

Usage:
    python train_efficientnet.py

Expected training time: ~4-6 hours on CPU
Output: models/efficientnet_fer2013.keras
"""

import os
import sys
import json
import math
import numpy as np
import tensorflow as tf
from pathlib import Path

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR    = Path(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = BASE_DIR / "Dataset"
TRAIN_DIR   = DATASET_DIR / "train"
TEST_DIR    = DATASET_DIR / "test"
MODEL_DIR   = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# ── Hyperparameters ────────────────────────────────────────────────────
EMOTIONS        = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES     = 7
IMG_SIZE        = 224           # EfficientNetB0 expects 224x224
BATCH_SIZE      = 32           # CPU-friendly
PHASE1_EPOCHS   = 15           # Frozen base training
PHASE2_EPOCHS   = 30           # Fine-tuning with unfrozen layers
PHASE1_LR       = 1e-3
PHASE2_LR       = 1e-5
LABEL_SMOOTHING = 0.1
MIXUP_ALPHA     = 0.2
MAX_CLASS_WEIGHT = 5.0         # Cap disgust's raw 9.4 weight
UNFREEZE_LAYERS = 30           # Unfreeze last N layers in phase 2
EARLY_STOP_PAT  = 7
SEED            = 42

tf.random.set_seed(SEED)
np.random.seed(SEED)

print("=" * 60)
print("  EfficientNetB0 Fine-Tuning on FER-2013")
print("=" * 60)
print(f"  TensorFlow version : {tf.__version__}")
print(f"  Image size         : {IMG_SIZE}x{IMG_SIZE}")
print(f"  Batch size         : {BATCH_SIZE}")
print(f"  Phase 1            : {PHASE1_EPOCHS} epochs, lr={PHASE1_LR}")
print(f"  Phase 2            : {PHASE2_EPOCHS} epochs, lr={PHASE2_LR}")
print(f"  Label smoothing    : {LABEL_SMOOTHING}")
print(f"  Mixup alpha        : {MIXUP_ALPHA} (Phase 2 only)")
print(f"  Max class weight   : {MAX_CLASS_WEIGHT}")
print(f"  Unfreeze layers    : {UNFREEZE_LAYERS}")


# ======================================================================
# 1. DATA LOADING
# ======================================================================
print("\n[1/6] Loading dataset...")

# Load as grayscale, resize to 224x224
# NOTE: image_dataset_from_directory returns pixels in [0, 255] float32 range
train_ds_raw = tf.keras.utils.image_dataset_from_directory(
    str(TRAIN_DIR),
    labels="inferred",
    label_mode="int",
    color_mode="grayscale",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED,
    class_names=EMOTIONS,
)

val_ds_raw = tf.keras.utils.image_dataset_from_directory(
    str(TEST_DIR),
    labels="inferred",
    label_mode="int",
    color_mode="grayscale",
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    shuffle=False,
    seed=SEED,
    class_names=EMOTIONS,
)

print(f"  Training batches   : {len(train_ds_raw)}")
print(f"  Validation batches : {len(val_ds_raw)}")


# ======================================================================
# 2. PREPROCESSING & AUGMENTATION
# ======================================================================
print("\n[2/6] Setting up preprocessing & augmentation...")

def preprocess(image, label):
    """
    Replicate grayscale -> 3-channel and apply EfficientNet preprocessing.
    
    CRITICAL: EfficientNet expects raw [0,255] pixels and applies its own
    normalization (scaling to [-1, 1]). Do NOT divide by 255 manually!
    """
    image = tf.cast(image, tf.float32)
    # Replicate grayscale to 3 channels for EfficientNet
    image = tf.repeat(image, 3, axis=-1)
    # Apply EfficientNet's built-in preprocessing (scales to [-1, 1])
    image = tf.keras.applications.efficientnet.preprocess_input(image)
    return image, label

# Data augmentation (no color jitter -- images are grayscale)
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.042),       # ~15 degrees
    tf.keras.layers.RandomZoom((-0.1, 0.1)),     # 10% zoom
    tf.keras.layers.RandomTranslation(0.05, 0.05),
], name="data_augmentation")


def augment_only(images, labels):
    """Apply spatial augmentation (no mixup)."""
    images = data_augmentation(images, training=True)
    return images, labels


def mixup_batch(images, labels, alpha=MIXUP_ALPHA):
    """
    Proper mixup augmentation using Beta distribution.
    Blends pairs of images and one-hot labels.
    """
    batch_size = tf.shape(images)[0]
    
    # Sample lambda from Beta(alpha, alpha) via Gamma distributions
    # Beta(a,b) = Gamma(a)/(Gamma(a)+Gamma(b))
    gamma_1 = tf.random.gamma(shape=[batch_size], alpha=alpha)
    gamma_2 = tf.random.gamma(shape=[batch_size], alpha=alpha)
    lam = gamma_1 / (gamma_1 + gamma_2 + 1e-8)
    
    # Ensure lambda >= 0.5 so the original sample dominates
    lam = tf.maximum(lam, 1.0 - lam)
    
    lam_img = tf.reshape(lam, [-1, 1, 1, 1])
    lam_lbl = tf.reshape(lam, [-1, 1])
    
    # Shuffle for pairing
    indices = tf.random.shuffle(tf.range(batch_size))
    images_shuffled = tf.gather(images, indices)
    labels_shuffled = tf.gather(labels, indices)
    
    # Mix
    mixed_images = lam_img * images + (1.0 - lam_img) * images_shuffled
    mixed_labels = lam_lbl * labels + (1.0 - lam_lbl) * labels_shuffled
    
    return mixed_images, mixed_labels


def augment_and_mixup(images, labels):
    """Apply augmentation then mixup. Labels must already be one-hot."""
    images = data_augmentation(images, training=True)
    images, labels = mixup_batch(images, labels)
    return images, labels


# Build preprocessed datasets
train_ds = train_ds_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
val_ds   = val_ds_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)

# Phase 1: augmentation only (no mixup), integer labels, use class_weight dict
train_ds_p1 = train_ds.map(augment_only, num_parallel_calls=tf.data.AUTOTUNE)
train_ds_p1 = train_ds_p1.prefetch(tf.data.AUTOTUNE)

# Cache & prefetch val
val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)


# ======================================================================
# 3. CLASS WEIGHTS
# ======================================================================
print("\n[3/6] Computing class weights...")

train_counts = {
    "angry": 3995, "disgust": 436, "fear": 4097, "happy": 7215,
    "neutral": 4965, "sad": 4830, "surprise": 3171
}
total = sum(train_counts.values())
n_classes = len(train_counts)

class_weights = {}
for i, emotion in enumerate(EMOTIONS):
    raw_weight = total / (n_classes * train_counts[emotion])
    capped_weight = min(raw_weight, MAX_CLASS_WEIGHT)
    class_weights[i] = round(capped_weight, 4)
    marker = f" (capped from {raw_weight:.2f})" if raw_weight > MAX_CLASS_WEIGHT else ""
    print(f"  {emotion:<12} weight={capped_weight:.4f}{marker}")


# ======================================================================
# 4. BUILD MODEL
# ======================================================================
print("\n[4/6] Building EfficientNetB0 model...")

# Load EfficientNetB0 with ImageNet weights
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
)
base_model.trainable = False  # Phase 1: freeze all

# Build classification head
inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = base_model(inputs, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.BatchNormalization()(x)
x = tf.keras.layers.Dropout(0.3)(x)
x = tf.keras.layers.Dense(256, activation="relu",
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = tf.keras.layers.Dropout(0.3)(x)
outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = tf.keras.Model(inputs, outputs)

total_params = model.count_params()
trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
print(f"  Total params     : {total_params:,}")
print(f"  Trainable params : {trainable_params:,} (Phase 1 -- head only)")
print(f"  Base model layers: {len(base_model.layers)}")


# ======================================================================
# 5. TRAINING
# ======================================================================

# ── Callbacks ──────────────────────────────────────────────────────────
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    str(MODEL_DIR / "efficientnet_fer2013_best.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

early_stop_cb = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=EARLY_STOP_PAT,
    restore_best_weights=True,
    verbose=1,
)

# Custom callback for per-epoch progress
class ProgressCallback(tf.keras.callbacks.Callback):
    def __init__(self, phase_name):
        self.phase_name = phase_name
    
    def on_epoch_end(self, epoch, logs=None):
        acc = logs.get("accuracy", 0)
        val_acc = logs.get("val_accuracy", 0)
        loss = logs.get("loss", 0)
        val_loss = logs.get("val_loss", 0)
        print(f"  [{self.phase_name}] Epoch {epoch+1}: "
              f"acc={acc:.4f} val_acc={val_acc:.4f} "
              f"loss={loss:.4f} val_loss={val_loss:.4f}")


# ── Phase 1: Train head only (no mixup, clean labels) ─────────────────
print(f"\n[5/6] PHASE 1 -- Training head ({PHASE1_EPOCHS} epochs, lr={PHASE1_LR})...")
print("  (Base EfficientNetB0 is FROZEN, no mixup)")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=PHASE1_LR),
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    metrics=["accuracy"],
)

history_phase1 = model.fit(
    train_ds_p1,
    validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    class_weight=class_weights,
    callbacks=[checkpoint_cb, early_stop_cb, ProgressCallback("P1")],
    verbose=0,
)

phase1_best = max(history_phase1.history.get("val_accuracy", [0]))
print(f"\n  Phase 1 best val_accuracy: {phase1_best:.4f}")


# ── Phase 2: Unfreeze last N layers + mixup + cosine LR ───────────────
print(f"\n[5/6] PHASE 2 -- Fine-tuning last {UNFREEZE_LAYERS} layers "
      f"({PHASE2_EPOCHS} epochs, lr={PHASE2_LR})...")

# Unfreeze last N layers of base model
base_model.trainable = True
for layer in base_model.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False

trainable_now = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
print(f"  Trainable params now: {trainable_now:,}")

# Cosine annealing LR schedule
steps_per_epoch = len(train_ds_raw)
total_steps = PHASE2_EPOCHS * steps_per_epoch

class CosineAnnealingSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, initial_lr, total_steps, warmup_steps=0, min_lr=1e-7):
        super().__init__()
        self.initial_lr = initial_lr
        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr = min_lr
    
    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        if self.warmup_steps > 0:
            warmup = self.initial_lr * (step / float(self.warmup_steps))
            cosine_step = step - float(self.warmup_steps)
        else:
            warmup = self.initial_lr
            cosine_step = step
        
        cosine_decay = 0.5 * (1.0 + tf.math.cos(
            math.pi * cosine_step / float(max(self.total_steps - self.warmup_steps, 1))
        ))
        lr = self.min_lr + (self.initial_lr - self.min_lr) * cosine_decay
        
        if self.warmup_steps > 0:
            return tf.where(step < float(self.warmup_steps), warmup, lr)
        return lr
    
    def get_config(self):
        return {
            "initial_lr": self.initial_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
        }

cosine_lr = CosineAnnealingSchedule(
    initial_lr=PHASE2_LR,
    total_steps=total_steps,
    warmup_steps=steps_per_epoch,  # 1 epoch warmup
)

# Phase 2: Convert labels to one-hot for mixup compatibility
train_ds_oh = train_ds.map(
    lambda x, y: (x, tf.one_hot(y, NUM_CLASSES)),
    num_parallel_calls=tf.data.AUTOTUNE
)
train_ds_p2 = train_ds_oh.map(augment_and_mixup, num_parallel_calls=tf.data.AUTOTUNE)

# Add sample weights for class balancing (needed because mixup uses one-hot labels)
def add_sample_weights(images, labels):
    """Convert class weights to per-sample weights for mixup compatibility."""
    dominant_class = tf.argmax(labels, axis=1)
    weights_tensor = tf.constant([class_weights[i] for i in range(NUM_CLASSES)], dtype=tf.float32)
    sample_weights = tf.gather(weights_tensor, dominant_class)
    return images, labels, sample_weights

train_ds_p2 = train_ds_p2.map(add_sample_weights, num_parallel_calls=tf.data.AUTOTUNE)
train_ds_p2 = train_ds_p2.prefetch(tf.data.AUTOTUNE)

# Validation with one-hot labels for CategoricalCrossentropy
val_ds_oh = val_ds_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
val_ds_oh = val_ds_oh.map(
    lambda x, y: (x, tf.one_hot(y, NUM_CLASSES)),
    num_parallel_calls=tf.data.AUTOTUNE
).cache().prefetch(tf.data.AUTOTUNE)

# Update checkpoint for phase 2
checkpoint_cb_p2 = tf.keras.callbacks.ModelCheckpoint(
    str(MODEL_DIR / "efficientnet_fer2013_best.keras"),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1,
)

early_stop_cb_p2 = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=EARLY_STOP_PAT,
    restore_best_weights=True,
    verbose=1,
)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=cosine_lr),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=LABEL_SMOOTHING),
    metrics=["accuracy"],
)

history_phase2 = model.fit(
    train_ds_p2,
    validation_data=val_ds_oh,
    epochs=PHASE2_EPOCHS,
    callbacks=[checkpoint_cb_p2, early_stop_cb_p2, ProgressCallback("P2")],
    verbose=0,
)

phase2_best = max(history_phase2.history.get("val_accuracy", [0]))
print(f"\n  Phase 2 best val_accuracy: {phase2_best:.4f}")


# ======================================================================
# 6. SAVE & EVALUATE
# ======================================================================
print("\n[6/6] Saving model & evaluating...")

# Save final model in native Keras format
final_model_path = str(MODEL_DIR / "efficientnet_fer2013.keras")
model.save(final_model_path)
print(f"  Model saved: {final_model_path}")

# Also save as .h5 for broader compatibility
try:
    h5_path = str(MODEL_DIR / "efficientnet_fer2013.h5")
    model.save(h5_path)
    print(f"  H5 backup saved: {h5_path}")
except Exception as e:
    print(f"  [WARN] H5 save failed (not critical): {e}")

# Evaluate on test set
print("\n  Evaluating on test set...")
val_ds_eval = val_ds_raw.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
val_ds_eval = val_ds_eval.cache().prefetch(tf.data.AUTOTUNE)

# Get predictions
all_preds = []
all_labels = []
for images, labels in val_ds_eval:
    preds = model.predict(images, verbose=0)
    all_preds.extend(np.argmax(preds, axis=1))
    all_labels.extend(labels.numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)
accuracy = np.mean(all_preds == all_labels) * 100

print(f"\n  === FINAL TEST ACCURACY: {accuracy:.2f}% ===")

# Classification report
from sklearn.metrics import classification_report, confusion_matrix
report = classification_report(all_labels, all_preds, target_names=EMOTIONS)
print(f"\n{report}")

# Save classification report
report_path = RESULTS_DIR / "efficientnet_classification_report.txt"
with open(report_path, "w") as f:
    f.write(f"EfficientNetB0 Fine-tuned on FER-2013\n")
    f.write(f"{'='*55}\n")
    f.write(f"Phase 1: {PHASE1_EPOCHS} epochs (frozen base, no mixup)\n")
    f.write(f"Phase 2: {PHASE2_EPOCHS} epochs (unfrozen last {UNFREEZE_LAYERS} layers, mixup)\n")
    f.write(f"Label smoothing: {LABEL_SMOOTHING} (Phase 2 only)\n")
    f.write(f"Mixup alpha: {MIXUP_ALPHA} (Phase 2 only)\n")
    f.write(f"Class weights: capped at {MAX_CLASS_WEIGHT}\n\n")
    f.write(report)
print(f"  Report saved: {report_path}")

# Save confusion matrix
cm = confusion_matrix(all_labels, all_preds)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"EfficientNetB0 Confusion Matrix (Acc: {accuracy:.1f}%)")
    plt.tight_layout()
    cm_path = RESULTS_DIR / "efficientnet_confusion_matrix.png"
    fig.savefig(str(cm_path), dpi=150)
    plt.close()
    print(f"  Confusion matrix saved: {cm_path}")
except Exception as e:
    print(f"  [WARN] Could not save confusion matrix plot: {e}")

# Save training history
history_combined = {
    "phase1": history_phase1.history,
    "phase2": history_phase2.history,
    "final_accuracy": float(accuracy),
    "phase1_best_val_acc": float(phase1_best),
    "phase2_best_val_acc": float(phase2_best),
}
history_path = RESULTS_DIR / "efficientnet_training_history.json"
with open(history_path, "w") as f:
    json.dump(history_combined, f, indent=2, default=str)
print(f"  History saved: {history_path}")

# Save training curves
try:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Combine histories
    p1_acc = history_phase1.history.get("accuracy", [])
    p1_val = history_phase1.history.get("val_accuracy", [])
    p2_acc = history_phase2.history.get("accuracy", [])
    p2_val = history_phase2.history.get("val_accuracy", [])
    
    all_acc = p1_acc + p2_acc
    all_val = p1_val + p2_val
    epochs_range = range(1, len(all_acc) + 1)
    
    # Accuracy plot
    axes[0].plot(epochs_range, all_acc, 'b-', label='Train Accuracy')
    axes[0].plot(epochs_range, all_val, 'r-', label='Val Accuracy')
    axes[0].axvline(x=len(p1_acc), color='gray', linestyle='--', alpha=0.7, label='Phase 2 Start')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    p1_loss = history_phase1.history.get("loss", [])
    p1_vloss = history_phase1.history.get("val_loss", [])
    p2_loss = history_phase2.history.get("loss", [])
    p2_vloss = history_phase2.history.get("val_loss", [])
    
    all_loss = p1_loss + p2_loss
    all_vloss = p1_vloss + p2_vloss
    
    axes[1].plot(range(1, len(all_loss)+1), all_loss, 'b-', label='Train Loss')
    axes[1].plot(range(1, len(all_vloss)+1), all_vloss, 'r-', label='Val Loss')
    axes[1].axvline(x=len(p1_loss), color='gray', linestyle='--', alpha=0.7, label='Phase 2 Start')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(f'EfficientNetB0 Training History (Final: {accuracy:.1f}%)', fontsize=14)
    plt.tight_layout()
    curves_path = RESULTS_DIR / "efficientnet_training_curves.png"
    fig.savefig(str(curves_path), dpi=150)
    plt.close()
    print(f"  Training curves saved: {curves_path}")
except Exception as e:
    print(f"  [WARN] Could not save training curves: {e}")

print("\n" + "=" * 60)
print(f"  TRAINING COMPLETE")
print(f"  Final test accuracy: {accuracy:.2f}%")
print(f"  Model: {final_model_path}")
print(f"  Next: python ensemble_predictor.py --evaluate")
print("=" * 60)
