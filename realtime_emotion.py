"""
realtime_emotion.py  (Ensemble: DeepFace + EfficientNetB0)
-----------------------------------------------------------
Real-time emotion detection using ensemble of DeepFace and
fine-tuned EfficientNetB0.

Falls back to DeepFace-only if EfficientNet model not found.

Usage:  python realtime_emotion.py
Press Q to quit.
"""

import cv2
import numpy as np
import threading
from collections import deque, Counter

# Import ensemble predictor
from ensemble_predictor import EnsemblePredictor

# ── Config ─────────────────────────────────────────────────────────────
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOTION_COLORS = {
    "angry":    (0,   0,   220),
    "disgust":  (0,   140,   0),
    "fear":     (150,   0, 150),
    "happy":    (0,   200, 255),
    "neutral":  (180, 180, 180),
    "sad":      (220, 100,   0),
    "surprise": (0,   220, 220),
}
EMOTION_EMOJI = {
    "angry":"angry","disgust":"disgust","fear":"fear","happy":"happy",
    "neutral":"neutral","sad":"sad","surprise":"surprise"
}

# ── Smoothing config ────────────────────────────────────────────────────
VOTE_WINDOW          = 7     # Rolling window for majority vote
CONFIDENCE_THRESHOLD = 35.0  # Min % confidence to commit to a label

# ── Initialize ensemble predictor ──────────────────────────────────────
predictor = EnsemblePredictor()

# ── State shared between prediction thread and display thread ──────────
_state = {
    "emotion":    "neutral",   # raw last prediction
    "disp_label": "neutral",   # smoothed label shown on screen
    "scores":     {e: 0.0 for e in EMOTIONS},
    "busy":       False,
    "vote_buf":   deque(maxlen=VOTE_WINDOW),
}


def _compute_vote():
    buf  = _state["vote_buf"]
    if not buf:
        return _state["emotion"], _state["emotion"]
    winner = Counter(buf).most_common(1)[0][0]
    conf   = _state["scores"].get(winner, 0.0)
    label  = winner if conf >= CONFIDENCE_THRESHOLD else "uncertain"
    return winner, label


def predict_async(frame_bgr):
    """Run ensemble prediction in background thread with majority-vote smoothing."""
    if _state["busy"]:
        return
    _state["busy"] = True

    def _run():
        try:
            # Use ensemble predictor (falls back to DeepFace if model not found)
            em, scores, region = predictor.predict_frame(frame_bgr)
        except Exception:
            em     = "neutral"
            scores = {e: 0.0 for e in EMOTIONS}

        # Update raw state
        _state["emotion"] = em
        _state["scores"]  = scores
        # Add to vote buffer and compute smoothed label
        _state["vote_buf"].append(em)
        _, label = _compute_vote()
        _state["disp_label"] = label
        _state["busy"] = False

    threading.Thread(target=_run, daemon=True).start()


def draw_overlay(frame, faces, emotion, scores, display_label=None):
    """Draw bounding boxes, smoothed emotion label, and probability bars."""
    color      = EMOTION_COLORS.get(emotion, (0, 255, 0))
    label_text = (display_label or emotion).upper()
    show_conf  = display_label != "uncertain"

    # Face boxes
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        conf_str = f"  {scores.get(emotion, 0):.1f}%" if show_conf else ""
        cv2.rectangle(frame, (x, y-28), (x+w, y), color, -1)
        cv2.putText(frame, label_text + conf_str, (x+4, y-8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

    # Side probability bars
    for i, em in enumerate(EMOTIONS):
        p   = scores.get(em, 0.0)
        ry  = 10 + i * 24
        bar = int(p * 1.3)
        cv2.rectangle(frame, (10, ry), (140, ry+16), (50,50,50), -1)
        col = color if em == emotion else (100,100,100)
        cv2.rectangle(frame, (10, ry), (10+bar, ry+16), col, -1)
        cv2.putText(frame, f"{em[:4]:4s} {p:5.1f}%",
                    (144, ry+13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220,220,220), 1)


def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise IOError("Cannot open webcam.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Haar cascade for face box drawing only
    cascade_path = "haarcascade/haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)

    frame_idx = 0
    PREDICT_EVERY = 5   # run prediction every N frames to maintain ~10 FPS on CPU

    mode_str = f"Ensemble" if predictor.mode == "ensemble" else "DeepFace"
    print(f"[INFO] Webcam started ({mode_str} mode) -- press Q to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # ── Face detection for bounding box ───────────────────────
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(48,48)) \
                if not cascade.empty() else []

        # ── Trigger async prediction every N frames ────────────────
        if frame_idx % PREDICT_EVERY == 0:
            predict_async(frame.copy())
        frame_idx += 1

        # Draw using SMOOTHED state
        draw_overlay(frame, faces, _state["emotion"], _state["scores"],
                     display_label=_state["disp_label"])

        # HUD
        cv2.putText(frame, f"{mode_str}  |  Vote:{VOTE_WINDOW}f  Conf>={CONFIDENCE_THRESHOLD:.0f}%  |  Q to quit",
                    (10, frame.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

        cv2.imshow(f"Real-Time Emotion Detection -- {mode_str}", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Done.")


if __name__ == "__main__":
    run()
