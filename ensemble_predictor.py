"""
ensemble_predictor.py
=====================
Ensemble inference: DeepFace + fine-tuned EfficientNetB0.

Strategy:
  final = DEEPFACE_WEIGHT * deepface_softmax + EFFNET_WEIGHT * efficientnet_softmax

Usage:
  # As a module (imported by realtime_emotion.py / streamlit_app.py):
    from ensemble_predictor import EnsemblePredictor
    predictor = EnsemblePredictor()
    emotion, scores = predictor.predict(image_bgr)

  # Standalone evaluation on FER-2013 test set:
    python ensemble_predictor.py --evaluate
"""

import os
import sys
import numpy as np
from pathlib import Path

# Force UTF-8 output on Windows
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))

EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Ensemble weights (40% DeepFace, 60% fine-tuned EfficientNet)
DEEPFACE_WEIGHT = 0.4
EFFNET_WEIGHT   = 0.6

# Model paths (try .keras first, then .h5 fallback)
EFFNET_MODEL_PATH_KERAS = BASE_DIR / "models" / "efficientnet_fer2013.keras"
EFFNET_MODEL_PATH_H5    = BASE_DIR / "models" / "efficientnet_fer2013.h5"
IMG_SIZE = 224


class EnsemblePredictor:
    """
    Ensemble predictor combining DeepFace and fine-tuned EfficientNetB0.
    
    If the EfficientNet model is not found, falls back to DeepFace only.
    """
    
    def __init__(self, model_path=None, deepface_weight=DEEPFACE_WEIGHT,
                 effnet_weight=EFFNET_WEIGHT):
        self.deepface_weight = deepface_weight
        self.effnet_weight = effnet_weight
        self.effnet_model = None
        self.mode = "deepface_only"  # Will upgrade to "ensemble" if model loads
        
        # Resolve model path: try .keras first, then .h5
        if model_path is None:
            if EFFNET_MODEL_PATH_KERAS.exists():
                model_path = EFFNET_MODEL_PATH_KERAS
            else:
                model_path = EFFNET_MODEL_PATH_H5
        
        # Try to load EfficientNet model
        if Path(model_path).exists():
            try:
                import tensorflow as tf
                # Suppress TF warnings during load
                tf.get_logger().setLevel('ERROR')
                self.effnet_model = tf.keras.models.load_model(
                    str(model_path), compile=False
                )
                self.mode = "ensemble"
                print(f"[EnsemblePredictor] Loaded EfficientNet from {model_path}")
                print(f"[EnsemblePredictor] Mode: ENSEMBLE "
                      f"(DeepFace={deepface_weight:.0%}, EfficientNet={effnet_weight:.0%})")
            except Exception as e:
                print(f"[EnsemblePredictor] Failed to load EfficientNet: {e}")
                print(f"[EnsemblePredictor] Falling back to DeepFace only")
        else:
            print(f"[EnsemblePredictor] EfficientNet model not found at {model_path}")
            print(f"[EnsemblePredictor] Mode: DEEPFACE ONLY (run train_efficientnet.py first)")
    
    def _deepface_predict(self, img_bgr, detector_backend="skip"):
        """Get softmax scores from DeepFace."""
        try:
            from deepface import DeepFace
            result = DeepFace.analyze(
                img_bgr,
                actions=["emotion"],
                detector_backend=detector_backend,
                enforce_detection=False,
                silent=True,
            )
            scores = {k.lower(): v for k, v in result[0]["emotion"].items()}
            # Normalize to sum to 1.0 (DeepFace returns percentages)
            total = sum(scores.values())
            if total > 0:
                scores = {k: v / total for k, v in scores.items()}
            return scores
        except Exception:
            return {e: 1.0 / len(EMOTIONS) for e in EMOTIONS}
    
    def _effnet_predict(self, img_bgr):
        """Get softmax scores from EfficientNetB0."""
        import tensorflow as tf
        import cv2
        
        # Preprocess: resize, grayscale -> 3ch, apply EfficientNet preprocessing
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if len(img_bgr.shape) == 3 else img_bgr
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        
        # Keep in [0, 255] range, replicate to 3 channels
        img = resized.astype(np.float32)
        img = np.stack([img, img, img], axis=-1)  # Gray -> 3-channel
        # Apply EfficientNet's built-in preprocessing (scales to [-1, 1])
        img = tf.keras.applications.efficientnet.preprocess_input(img)
        img = np.expand_dims(img, axis=0)           # Add batch dim
        
        # Predict
        preds = self.effnet_model.predict(img, verbose=0)[0]
        
        scores = {EMOTIONS[i]: float(preds[i]) for i in range(len(EMOTIONS))}
        return scores
    
    def predict(self, img_bgr, detector_backend="skip"):
        """
        Run ensemble prediction on a BGR image.
        
        Args:
            img_bgr: OpenCV BGR image (numpy array)
            detector_backend: DeepFace detector backend
                              'skip' for pre-cropped faces (evaluation)
                              'opencv' for full webcam frames (real-time)
        
        Returns:
            (dominant_emotion, scores_dict)
            scores_dict values are percentages (0-100)
        """
        # Get DeepFace scores (normalized to sum=1)
        df_scores = self._deepface_predict(img_bgr, detector_backend=detector_backend)
        
        if self.mode == "ensemble" and self.effnet_model is not None:
            # Get EfficientNet scores
            eff_scores = self._effnet_predict(img_bgr)
            
            # Weighted average
            ensemble_scores = {}
            for em in EMOTIONS:
                df_val = df_scores.get(em, 0)
                eff_val = eff_scores.get(em, 0)
                ensemble_scores[em] = (
                    self.deepface_weight * df_val +
                    self.effnet_weight * eff_val
                )
            
            # Normalize
            total = sum(ensemble_scores.values())
            if total > 0:
                ensemble_scores = {k: v / total for k, v in ensemble_scores.items()}
        else:
            ensemble_scores = df_scores
        
        # Convert to percentages
        scores_pct = {k: v * 100 for k, v in ensemble_scores.items()}
        
        # Get dominant emotion
        dominant = max(scores_pct, key=scores_pct.get)
        
        return dominant, scores_pct
    
    def predict_frame(self, img_bgr):
        """
        Predict on a full webcam frame (uses opencv detector for DeepFace).
        Returns (dominant_emotion, scores_dict, region_dict)
        """
        # For real-time, we use opencv detector for face detection
        region = {}
        
        try:
            from deepface import DeepFace
            result = DeepFace.analyze(
                img_bgr,
                actions=["emotion"],
                detector_backend="opencv",
                enforce_detection=False,
                silent=True,
            )
            df_scores_raw = {k.lower(): v for k, v in result[0]["emotion"].items()}
            total = sum(df_scores_raw.values())
            df_scores = {k: v / total if total > 0 else 1.0/7 for k, v in df_scores_raw.items()}
            region = result[0].get("region", {})
        except Exception:
            df_scores = {e: 1.0 / len(EMOTIONS) for e in EMOTIONS}
        
        if self.mode == "ensemble" and self.effnet_model is not None:
            # Crop face region for EfficientNet if available
            if region and region.get("w", 0) > 0:
                x, y, w, h = region["x"], region["y"], region["w"], region["h"]
                # Clamp to image bounds
                y1 = max(0, y)
                y2 = min(img_bgr.shape[0], y + h)
                x1 = max(0, x)
                x2 = min(img_bgr.shape[1], x + w)
                face_crop = img_bgr[y1:y2, x1:x2]
                if face_crop.size > 0:
                    eff_scores = self._effnet_predict(face_crop)
                else:
                    eff_scores = self._effnet_predict(img_bgr)
            else:
                eff_scores = self._effnet_predict(img_bgr)
            
            # Weighted average
            ensemble_scores = {}
            for em in EMOTIONS:
                ensemble_scores[em] = (
                    self.deepface_weight * df_scores.get(em, 0) +
                    self.effnet_weight * eff_scores.get(em, 0)
                )
            total = sum(ensemble_scores.values())
            if total > 0:
                ensemble_scores = {k: v / total for k, v in ensemble_scores.items()}
        else:
            ensemble_scores = df_scores
        
        # To percentages
        scores_pct = {k: v * 100 for k, v in ensemble_scores.items()}
        dominant = max(scores_pct, key=scores_pct.get)
        
        return dominant, scores_pct, region


# ══════════════════════════════════════════════════════════════════════
# Standalone evaluation
# ══════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate", action="store_true",
                        help="Evaluate ensemble on FER-2013 test set")
    parser.add_argument("--deepface-weight", type=float, default=DEEPFACE_WEIGHT)
    parser.add_argument("--effnet-weight", type=float, default=EFFNET_WEIGHT)
    parser.add_argument("--sample-size", type=int, default=200,
                        help="Samples per class for evaluation (default: 200)")
    args = parser.parse_args()
    
    if not args.evaluate:
        print("Usage: python ensemble_predictor.py --evaluate")
        print("       python ensemble_predictor.py --evaluate --sample-size 500")
        sys.exit(0)
    
    import cv2
    from sklearn.metrics import classification_report, confusion_matrix
    from tqdm import tqdm
    
    TEST_DIR = BASE_DIR / "Dataset" / "test"
    RESULTS_DIR = BASE_DIR / "results"
    RESULTS_DIR.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("  Ensemble Evaluation on FER-2013 Test Set")
    print("=" * 60)
    
    predictor = EnsemblePredictor(
        deepface_weight=args.deepface_weight,
        effnet_weight=args.effnet_weight,
    )
    
    all_preds = []
    all_labels = []
    
    for class_idx, emotion in enumerate(EMOTIONS):
        emotion_dir = TEST_DIR / emotion
        if not emotion_dir.exists():
            print(f"  [WARN] Missing test dir: {emotion_dir}")
            continue
        
        files = sorted([f for f in emotion_dir.iterdir()
                       if f.suffix.lower() in [".jpg", ".jpeg", ".png"]])
        files = files[:args.sample_size]
        
        print(f"\n  Evaluating {emotion} ({len(files)} images)...")
        
        for f in tqdm(files, desc=f"  {emotion}", ncols=60):
            img = cv2.imread(str(f))
            if img is None:
                continue
            
            pred_emotion, scores = predictor.predict(img, detector_backend="skip")
            pred_idx = EMOTIONS.index(pred_emotion)
            
            all_preds.append(pred_idx)
            all_labels.append(class_idx)
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = np.mean(all_preds == all_labels) * 100
    
    print(f"\n{'='*60}")
    print(f"  ENSEMBLE ACCURACY: {accuracy:.2f}%")
    print(f"  Mode: {predictor.mode}")
    print(f"  Weights: DeepFace={args.deepface_weight}, EfficientNet={args.effnet_weight}")
    print(f"{'='*60}")
    
    report = classification_report(all_labels, all_preds, target_names=EMOTIONS)
    print(f"\n{report}")
    
    # Save report
    report_path = RESULTS_DIR / "ensemble_classification_report.txt"
    with open(report_path, "w") as f:
        f.write(f"Ensemble: DeepFace ({args.deepface_weight}) + "
                f"EfficientNetB0 ({args.effnet_weight})\n")
        f.write(f"{'='*55}\n")
        f.write(f"Mode: {predictor.mode}\n")
        f.write(f"Test accuracy: {accuracy:.2f}%\n")
        f.write(f"Samples per class: {args.sample_size}\n\n")
        f.write(report)
    print(f"  Report saved: {report_path}")
    
    # Save confusion matrix
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        cm = confusion_matrix(all_labels, all_preds)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                    xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Ensemble Confusion Matrix (Acc: {accuracy:.1f}%)")
        plt.tight_layout()
        cm_path = RESULTS_DIR / "ensemble_confusion_matrix.png"
        fig.savefig(str(cm_path), dpi=150)
        plt.close()
        print(f"  Confusion matrix saved: {cm_path}")
    except Exception as e:
        print(f"  [WARN] Could not save confusion matrix: {e}")
