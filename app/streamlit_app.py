"""
app/streamlit_app.py  (Ensemble: DeepFace + EfficientNetB0 + streamlit-webrtc)
Run: streamlit run app/streamlit_app.py
"""

import sys, os, threading
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import av

# Import ensemble predictor
from ensemble_predictor import EnsemblePredictor

# streamlit-webrtc for real-time webcam
try:
    from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
    WEBRTC_AVAILABLE = True
except ImportError:
    WEBRTC_AVAILABLE = False

# ── Constants ──────────────────────────────────────────────────────────
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOJI    = {"angry": "\U0001f620", "disgust": "\U0001f922", "fear": "\U0001f628", "happy": "\U0001f60a",
            "neutral": "\U0001f610", "sad": "\U0001f622", "surprise": "\U0001f632"}
COLORS   = ["#ef4444", "#f97316", "#eab308", "#22c55e", "#94a3b8", "#3b82f6", "#a855f7"]
BGR_COLORS = {
    "angry":    (0,   0,   220),
    "disgust":  (0,   140,  0 ),
    "fear":     (150,  0,  150),
    "happy":    (0,   200, 255),
    "neutral":  (180, 180, 180),
    "sad":      (220, 100,   0),
    "surprise": (0,   220, 220),
}

# WebRTC STUN server (required for browser <-> server negotiation)
RTC_CONFIG = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
) if WEBRTC_AVAILABLE else None

# Haarcascade path
CASCADE_PATH = os.path.join(os.path.dirname(__file__), "..",
                            "haarcascade", "haarcascade_frontalface_default.xml")

# ── Initialize ensemble predictor (cached) ─────────────────────────────
@st.cache_resource
def get_predictor():
    return EnsemblePredictor()

predictor = get_predictor()

# ── Page config ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Detector -- Ensemble",
    page_icon="\U0001f3ad",
    layout="wide",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"]{background:#0f0f1a;}
[data-testid="stSidebar"]{background:#1a1a2e;}
h1,h2,h3{color:#a78bfa;}
.stTabs [data-baseweb="tab"]{color:#a78bfa;font-weight:600;}
.emotion-card{
    background:linear-gradient(135deg,#1e1b4b,#2d1b69);
    border:1px solid #7c3aed;border-radius:12px;
    padding:20px;text-align:center;margin:10px 0;}
.emotion-emoji{font-size:3.5rem;}
.emotion-name{font-size:2rem;font-weight:800;color:#f5f3ff;}
.emotion-conf{font-size:1.3rem;color:#a78bfa;}
.info-box{
    background:#1e1b4b;border-left:4px solid #7c3aed;
    padding:10px 14px;border-radius:6px;margin:6px 0;
    color:#e2e8f0;font-size:.88rem;}
.rt-status{
    background:#0d1117;border:1px solid #30363d;
    border-radius:8px;padding:10px 14px;
    font-family:monospace;font-size:.85rem;color:#7ee787;}
.ensemble-badge{
    display:inline-block;background:#7c3aed;color:white;
    padding:3px 10px;border-radius:12px;font-size:.75rem;
    font-weight:700;margin-left:8px;}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════
# Helper functions
# ══════════════════════════════════════════════════════════════════════

def analyze_image(img_input):
    """Run ensemble prediction on a numpy BGR array."""
    emotion, scores = predictor.predict(img_input, detector_backend="skip")
    return emotion, scores


def analyze_frame(img_bgr):
    """Run ensemble prediction on a full webcam frame (with face detection)."""
    emotion, scores, region = predictor.predict_frame(img_bgr)
    return emotion, scores, region


def confidence_chart(scores):
    """Horizontal bar chart of confidence scores."""
    fig, ax = plt.subplots(figsize=(5, 3))
    fig.patch.set_facecolor("#1e1b4b")
    ax.set_facecolor("#1e1b4b")
    vals = [scores.get(e, 0) for e in EMOTIONS]
    bars = ax.barh(EMOTIONS, vals, color=COLORS, edgecolor="none", height=0.6)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Confidence (%)", color="#a78bfa", fontsize=9)
    ax.tick_params(colors="#e2e8f0", labelsize=9)
    for sp in ax.spines.values():
        sp.set_edgecolor("#3b0764")
    ax.bar_label(bars, fmt="%.1f%%", color="#e2e8f0", fontsize=8, padding=3)
    plt.tight_layout()
    return fig


def draw_on_frame(frame_bgr, emotion, scores, region=None, display_label=None):
    """Draw face box + emotion label + side probability bars on a frame.

    display_label: the text shown in the bounding box. If None, uses emotion.
                   Pass 'uncertain' when confidence is below threshold.
    """
    color = BGR_COLORS.get(emotion, (139, 92, 246))
    label_text = (display_label or emotion).upper()

    # Draw bounding box from DeepFace region OR Haar cascade
    if region and region.get("w", 0) > 0:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        cv2.rectangle(frame_bgr, (x, y), (x+w, y+h), color, 2)
        conf_str = f"  {scores.get(emotion, 0):.1f}%" if display_label != "uncertain" else ""
        cv2.rectangle(frame_bgr, (x, y-28), (x+w, y), color, -1)
        cv2.putText(frame_bgr, label_text + conf_str, (x+4, y-8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        # Fallback: Haar cascade
        cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if not cascade.empty():
            gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
            for (x, y, w, h) in faces:
                cv2.rectangle(frame_bgr, (x, y), (x+w, y+h), color, 2)
                conf_str = f"  {scores.get(emotion, 0):.1f}%" if display_label != "uncertain" else ""
                cv2.rectangle(frame_bgr, (x, y-28), (x+w, y), color, -1)
                cv2.putText(frame_bgr, label_text + conf_str, (x+4, y-8),
                            cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    # Side probability bars
    for i, em in enumerate(EMOTIONS):
        p   = scores.get(em, 0.0)
        ry  = 10 + i * 22
        bar = int(p * 1.2)
        cv2.rectangle(frame_bgr, (10, ry), (145, ry+15), (40, 40, 40), -1)
        col = color if em == emotion else (80, 80, 80)
        cv2.rectangle(frame_bgr, (10, ry), (10+bar, ry+15), col, -1)
        cv2.putText(frame_bgr, f"{em[:4]:4s} {p:5.1f}%",
                    (149, ry+12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)

    return frame_bgr


def draw_box_only(frame_bgr, emotion, scores, region=None):
    """Draw ONLY the face bounding box + label on a static image.

    No side probability bars — used for Upload Image and Snapshot tabs
    where a separate confidence chart is already shown.
    """
    color      = BGR_COLORS.get(emotion, (139, 92, 246))
    label_text = emotion.upper()
    conf_str   = f"  {scores.get(emotion, 0):.1f}%"

    if region and region.get("w", 0) > 0:
        x, y, w, h = region["x"], region["y"], region["w"], region["h"]
        cv2.rectangle(frame_bgr, (x, y), (x+w, y+h), color, 2)
        cv2.rectangle(frame_bgr, (x, y-30), (x+w, y), color, -1)
        cv2.putText(frame_bgr, label_text + conf_str, (x+4, y-8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    else:
        # Fallback: Haar cascade
        cascade = cv2.CascadeClassifier(CASCADE_PATH)
        if not cascade.empty():
            gray  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(48, 48))
            for (x, y, w, h) in faces:
                cv2.rectangle(frame_bgr, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(frame_bgr, (x, y-30), (x+w, y), color, -1)
                cv2.putText(frame_bgr, label_text + conf_str, (x+4, y-8),
                            cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

    return frame_bgr




# ══════════════════════════════════════════════════════════════════════
# Real-Time Video Processor (streamlit-webrtc)
# ══════════════════════════════════════════════════════════════════════

class EmotionProcessor(VideoProcessorBase):
    """
    Processes webcam frames in real-time using ensemble predictor.

    Stability features:
      - Prediction runs every PREDICT_EVERY frames in a background thread
        so the video display never blocks.
      - Rolling majority vote over VOTE_WINDOW predictions smooths out
        single-frame misclassifications (e.g. angry/sad flicker).
      - If winning emotion confidence < CONFIDENCE_THRESHOLD, display
        'uncertain' instead of a potentially wrong label.
    """
    PREDICT_EVERY        = 12    # Run prediction every N frames
    VOTE_WINDOW          = 7     # Rolling window for majority vote
    CONFIDENCE_THRESHOLD = 35.0  # Min % to commit to a label

    def __init__(self):
        from collections import deque
        self._lock          = threading.Lock()
        self._emotion       = "neutral"
        self._scores        = {e: 0.0 for e in EMOTIONS}
        self._region        = {}
        self._frame_idx     = 0
        self._predicting    = False
        self._vote_buffer   = deque(maxlen=self.VOTE_WINDOW)
        # Smoothed display state
        self._disp_emotion  = "neutral"
        self._disp_label    = "neutral"   # may be 'uncertain'
        self._disp_scores   = {e: 0.0 for e in EMOTIONS}

    def _compute_vote(self):
        """Return (winner_emotion, display_label) from the vote buffer."""
        from collections import Counter
        if not self._vote_buffer:
            return self._emotion, self._emotion
        winner = Counter(self._vote_buffer).most_common(1)[0][0]
        conf   = self._scores.get(winner, 0.0)
        label  = winner if conf >= self.CONFIDENCE_THRESHOLD else "uncertain"
        return winner, label

    def _predict_async(self, frame_bgr):
        """Ensemble inference in background thread, updates smoothed state."""
        try:
            em, scores, region = analyze_frame(frame_bgr)
            with self._lock:
                self._emotion = em
                self._scores  = scores
                self._region  = region
                self._vote_buffer.append(em)
                winner, label      = self._compute_vote()
                self._disp_emotion = winner
                self._disp_label   = label
                self._disp_scores  = scores
        except Exception:
            pass
        finally:
            self._predicting = False

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        self._frame_idx += 1

        # Trigger async prediction every N frames
        if self._frame_idx % self.PREDICT_EVERY == 0 and not self._predicting:
            self._predicting = True
            threading.Thread(
                target=self._predict_async, args=(img.copy(),), daemon=True
            ).start()

        # Draw using SMOOTHED state -- not raw per-frame prediction
        with self._lock:
            emotion = self._disp_emotion
            label   = self._disp_label
            scores  = self._disp_scores
            region  = self._region

        annotated = draw_on_frame(img, emotion, scores, region, display_label=label)

        # HUD -- show smoothing info
        mode_tag = "Ensemble" if predictor.mode == "ensemble" else "DeepFace"
        cv2.putText(annotated, f"{mode_tag} | Smoothed ({self.VOTE_WINDOW}-frame vote) | Stop to end",
                    (10, annotated.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")




# ══════════════════════════════════════════════════════════════════════
# UI Layout
# ══════════════════════════════════════════════════════════════════════

mode_badge = "ENSEMBLE" if predictor.mode == "ensemble" else "DEEPFACE"
mode_color = "#22c55e" if predictor.mode == "ensemble" else "#eab308"

st.markdown(f"# \U0001f3ad Real-Time Emotion Detection")
st.markdown(f'**Powered by DeepFace + EfficientNetB0 Ensemble** '
            f'<span class="ensemble-badge" style="background:{mode_color}">{mode_badge}</span>',
            unsafe_allow_html=True)
st.divider()

# ── Sidebar ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Info")
    if predictor.mode == "ensemble":
        st.success("Ensemble mode active")
    else:
        st.warning("DeepFace only (train EfficientNet for ensemble)")

    st.markdown(f"""
    <div class="info-box">
    <b>Mode:</b> {predictor.mode.upper()}<br>
    <b>DeepFace:</b> mini-Xception CNN<br>
    <b>EfficientNet:</b> {'Loaded' if predictor.mode == 'ensemble' else 'Not trained'}<br>
    <b>Weights:</b> DF={predictor.deepface_weight:.0%} / EN={predictor.effnet_weight:.0%}<br>
    <b>Device:</b> CPU
    </div>""", unsafe_allow_html=True)

    st.markdown("### 7 Emotion Classes")
    for em in EMOTIONS:
        st.markdown(f"{EMOJI[em]} `{em}`")

    st.markdown("---")
    st.markdown("### Performance Tips")
    st.markdown("""
    <div class="info-box">
    Real-time runs prediction every <b>12 frames</b>
    in a background thread.<br><br>
    If video is laggy, close other apps
    to free up CPU.
    </div>""", unsafe_allow_html=True)


# ── Tabs ───────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "\U0001f3a5 Real-Time Webcam",
    "\U0001f4f7 Upload Image",
    "\U0001f4f8 Webcam Snapshot",
])


# == Tab 1: Real-Time Webcam ============================================
with tab1:
    st.markdown("### Live Webcam -- Real-Time Emotion Detection")

    if not WEBRTC_AVAILABLE:
        st.error("**streamlit-webrtc** is not installed.")
        st.code("pip install streamlit-webrtc aiortc", language="bash")
        st.info("After installing, restart Streamlit.")
    else:
        st.markdown(f"""
        <div class="info-box">
        <b>How it works:</b> Your webcam stream is processed frame-by-frame.
        {'Ensemble (DeepFace + EfficientNetB0)' if predictor.mode == 'ensemble' else 'DeepFace'}
        runs in a background thread every 12 frames to keep video smooth.
        Click <b>START</b> to begin. Allow browser camera access when prompted.
        </div>""", unsafe_allow_html=True)

        col_stream, col_info = st.columns([2, 1])

        with col_stream:
            ctx = webrtc_streamer(
                key            = "emotion-detector",
                video_processor_factory = EmotionProcessor,
                rtc_configuration       = RTC_CONFIG,
                media_stream_constraints = {
                    "video": {"width": 640, "height": 480},
                    "audio": False,
                },
                async_processing = True,
            )

        with col_info:
            st.markdown("#### Status")
            if ctx.state.playing:
                st.markdown(f"""
                <div class="rt-status">
                &#9679; LIVE -- analysing emotions<br>
                Mode: {predictor.mode.upper()}<br>
                Predictions: every 12 frames<br>
                Face detector: OpenCV<br>
                Smoothing: 7-frame majority vote
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="rt-status" style="color:#6e7681;">
                &#9675; STOPPED<br>Click START to begin
                </div>""", unsafe_allow_html=True)

            st.markdown("#### Emotion Legend")
            for em in EMOTIONS:
                st.markdown(f"{EMOJI[em]} **{em.capitalize()}**")


# == Tab 2: Upload Image ================================================
with tab2:
    st.markdown("### Upload a face image")
    uploaded = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        img_rgb = np.array(pil_img)
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        with st.spinner("Analysing with ensemble..."):
            emotion, scores = analyze_image(img_bgr)

        # Use draw_box_only — no probability bars on the image (shown separately as chart)
        annotated = draw_box_only(img_bgr.copy(), emotion, scores)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("**Annotated Image**")
            st.image(annotated_rgb, use_container_width=True)

        with col2:
            emoji = EMOJI.get(emotion, "\U0001f642")
            st.markdown(f"""
            <div class="emotion-card">
                <div class="emotion-emoji">{emoji}</div>
                <div class="emotion-name">{emotion.upper()}</div>
                <div class="emotion-conf">Confidence: {scores.get(emotion, 0):.1f}%</div>
            </div>""", unsafe_allow_html=True)

            st.markdown("**Confidence Scores**")
            fig = confidence_chart(scores)
            st.pyplot(fig)
            plt.close(fig)

            st.markdown("**Raw Scores**")
            st.table({e: f"{scores.get(e, 0):.2f}%" for e in EMOTIONS})


# == Tab 3: Webcam Snapshot ==============================================

# Initialise session state keys for snapshot tab
if "snap_frame_bgr" not in st.session_state:
    st.session_state.snap_frame_bgr = None
if "snap_analysed" not in st.session_state:
    st.session_state.snap_analysed = False

with tab3:
    st.markdown("### Webcam Snapshot")
    st.markdown("""
    <div class="info-box">
    <b>Step 1:</b> Click <b>📸 Capture Frame</b> to grab a photo from your webcam.<br>
    <b>Step 2:</b> Click <b>🔍 Analyse Emotion</b> to run the ensemble model on the captured frame.<br>
    Use <b>Retake</b> to discard and capture again.
    </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Step 1: Capture button ──────────────────────────────────────────
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 4])
    with col_btn1:
        if st.button("📸 Capture Frame", type="primary", use_container_width=True):
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("❌ Cannot open webcam. Make sure it is connected.")
            else:
                # Warm up the camera (discard first few dark frames)
                for _ in range(3):
                    cap.read()
                ret, frame = cap.read()
                cap.release()
                if ret:
                    st.session_state.snap_frame_bgr = frame
                    st.session_state.snap_analysed  = False   # reset analysis
                    st.success("✅ Frame captured! Click **Analyse Emotion** to proceed.")
                else:
                    st.error("❌ Failed to read frame from webcam.")

    with col_btn2:
        retake_disabled = st.session_state.snap_frame_bgr is None
        if st.button("🔄 Retake", disabled=retake_disabled, use_container_width=True):
            st.session_state.snap_frame_bgr = None
            st.session_state.snap_analysed  = False
            st.rerun()

    # ── Preview captured frame ──────────────────────────────────────────
    if st.session_state.snap_frame_bgr is not None:
        frame = st.session_state.snap_frame_bgr
        preview_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        st.markdown("#### 📷 Captured Frame Preview")
        col_prev, col_gap = st.columns([1, 1])
        with col_prev:
            st.image(preview_rgb, caption="Raw Captured Frame", use_container_width=True)

        # ── Step 2: Analyse button ──────────────────────────────────────
        st.markdown("---")
        if st.button("🔍 Analyse Emotion", type="primary"):
            with st.spinner("Running ensemble model on captured frame..."):
                emotion, scores = analyze_image(frame.copy())
            st.session_state.snap_emotion = emotion
            st.session_state.snap_scores  = scores
            st.session_state.snap_analysed = True

    # ── Show analysis results ───────────────────────────────────────────
    if st.session_state.snap_analysed:
        frame   = st.session_state.snap_frame_bgr
        emotion = st.session_state.snap_emotion
        scores  = st.session_state.snap_scores

        annotated     = draw_box_only(frame.copy(), emotion, scores)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        st.markdown("#### 🎯 Analysis Result")
        col1, col2 = st.columns([1, 1])
        with col1:
            st.image(annotated_rgb, caption="Annotated Frame", use_container_width=True)
        with col2:
            emoji = EMOJI.get(emotion, "\U0001f642")
            st.markdown(f"""
            <div class="emotion-card">
                <div class="emotion-emoji">{emoji}</div>
                <div class="emotion-name">{emotion.upper()}</div>
                <div class="emotion-conf">Confidence: {scores.get(emotion, 0):.1f}%</div>
            </div>""", unsafe_allow_html=True)
            st.markdown("**Confidence Scores**")
            fig = confidence_chart(scores)
            st.pyplot(fig)
            plt.close(fig)
            st.markdown("**Raw Scores**")
            st.table({e: f"{scores.get(e, 0):.2f}%" for e in EMOTIONS})
