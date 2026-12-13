import sys
import time
import threading
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import webrtc_streamer, WebRtcMode

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMG_HEIGHT, IMG_WIDTH
from src.model_binary import build_binary_cnn
from src.drowsiness_engine import DrowsinessEngine


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DriverGuard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Theme-neutral styling: no hard-coded text colors, so it stays readable
# in both light and dark mode. Cards use translucent backgrounds.
st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    .dashboard-title {
        font-size: 2rem;
        font-weight: 750;
        line-height: 1.2;
        margin-bottom: 0;
    }

    .dashboard-subtitle {
        opacity: 0.65;
        margin-bottom: 1rem;
    }

    /* Status banner */
    .status-banner {
        display: flex;
        align-items: center;
        gap: 16px;
        padding: 16px 22px;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1rem;
    }

    .status-banner .status-icon {
        font-size: 2rem;
        line-height: 1;
    }

    .status-banner .status-label {
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: 0.04em;
        line-height: 1.1;
    }

    .status-banner .status-message {
        font-size: 0.92rem;
        opacity: 0.92;
        margin-top: 2px;
    }

    .status-normal  { background: linear-gradient(135deg, #16a34a, #22c55e); }
    .status-warning { background: linear-gradient(135deg, #d97706, #f59e0b); }
    .status-drowsy  {
        background: linear-gradient(135deg, #b91c1c, #ef4444);
        animation: pulse 1.2s ease-in-out infinite;
    }
    .status-idle    { background: linear-gradient(135deg, #475569, #64748b); }

    @keyframes pulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.55); }
        50%      { box-shadow: 0 0 0 12px rgba(239, 68, 68, 0); }
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.07);
        border: 1px solid rgba(128, 128, 128, 0.22);
        padding: 12px 14px;
        border-radius: 12px;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 14px;
    }

    .section-title {
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        opacity: 0.6;
        margin-bottom: 0.4rem;
    }

    [data-testid="stExpander"] {
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_models():

    eye_model = build_binary_cnn("driverguard_eye")
    yawn_model = build_binary_cnn("driverguard_yawn")

    eye_weights = PROJECT_ROOT / "models" / "driverguard_eye.weights.h5"
    yawn_weights = PROJECT_ROOT / "models" / "driverguard_yawn.weights.h5"

    if not eye_weights.exists():
        raise FileNotFoundError(
            f"Eye model not found: {eye_weights}"
        )

    if not yawn_weights.exists():
        raise FileNotFoundError(
            f"Yawn model not found: {yawn_weights}"
        )

    eye_model.load_weights(str(eye_weights))
    yawn_model.load_weights(str(yawn_weights))

    return eye_model, yawn_model


try:
    eye_model, yawn_model = load_models()
except Exception as error:
    st.error(f"Could not load models: {error}")
    st.stop()


# --------------------------------------------------
# MODEL PREDICTION
# --------------------------------------------------

def prepare_image(image):

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(
        image,
        (IMG_WIDTH, IMG_HEIGHT)
    )

    image = image.astype("float32") / 255.0

    return np.expand_dims(image, axis=0)


def predict_probability(model, image):

    prepared = prepare_image(image)

    prediction = model(
        prepared,
        training=False
    ).numpy()

    return float(prediction[0][0])


# --------------------------------------------------
# WEBCAM PROCESSOR
# --------------------------------------------------

class DriverGuardProcessor:

    def __init__(self, eye_model, yawn_model):

        self.eye_model = eye_model
        self.yawn_model = yawn_model

        self.engine = DrowsinessEngine(
            perclos_window=60.0,
            sample_interval=0.2,
            warning_eye_seconds=1.5,
            drowsy_eye_seconds=3.0,
            warning_yawn_seconds=1.0,
            warning_perclos=0.20,
            drowsy_perclos=0.40
        )

        self.eye_threshold = 0.65
        self.yawn_threshold = 0.40

        self.data_lock = threading.Lock()

        self.latest_data = {
            "face_detected": False,
            "eye_state": "Waiting...",
            "yawn_state": "Waiting...",
            "eye_probability": None,
            "yawn_probability": None,
            "perclos": 0.0,
            "eye_closed_duration": 0.0,
            "yawn_duration": 0.0,
            "yawn_count": 0,
            "status": "NORMAL",
            "message": "Waiting for camera..."
        }

        cascade_dir = cv2.data.haarcascades

        self.face_detector = cv2.CascadeClassifier(
            cascade_dir + "haarcascade_frontalface_default.xml"
        )

        self.eye_detector = cv2.CascadeClassifier(
            cascade_dir + "haarcascade_eye_tree_eyeglasses.xml"
        )

    # ----------------------------------------------
    # PROCESS EACH FRAME
    # ----------------------------------------------

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        # Mirror webcam
        image = cv2.flip(image, 1)

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        faces = self.face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )

        eye_closed = None
        yawning = False

        eye_probability = None
        yawn_probability = None

        eye_state = "Not detected"
        yawn_state = "Not detected"

        face_detected = len(faces) > 0

        if face_detected:

            # Use the largest detected face
            x, y, w, h = max(
                faces,
                key=lambda face: face[2] * face[3]
            )

            face_color = image[y:y+h, x:x+w]
            face_gray = gray[y:y+h, x:x+w]

            # Face rectangle
            cv2.rectangle(
                image,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # --------------------------------------
            # YAWN DETECTION
            # --------------------------------------

            try:
                yawn_probability = predict_probability(
                    self.yawn_model,
                    face_color
                )

                yawning = (
                    yawn_probability >= self.yawn_threshold
                )

                yawn_state = (
                    "YAWNING" if yawning else "NO YAWN"
                )

            except Exception:
                yawn_probability = None

            # --------------------------------------
            # EYE DETECTION
            # --------------------------------------

            upper_face_gray = face_gray[:int(h * 0.65), :]

            eyes = self.eye_detector.detectMultiScale(
                upper_face_gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(15, 15)
            )

            # Keep the two largest eye detections
            eyes = sorted(
                eyes,
                key=lambda eye: eye[2] * eye[3],
                reverse=True
            )[:2]

            eye_probabilities = []

            for ex, ey, ew, eh in eyes:

                eye_crop = face_color[
                    ey:ey+eh,
                    ex:ex+ew
                ]

                if eye_crop.size == 0:
                    continue

                try:
                    probability = predict_probability(
                        self.eye_model,
                        eye_crop
                    )

                    eye_probabilities.append(probability)

                    # Eye rectangle
                    cv2.rectangle(
                        image,
                        (x+ex, y+ey),
                        (x+ex+ew, y+ey+eh),
                        (255, 180, 0),
                        2
                    )

                except Exception:
                    continue

            if eye_probabilities:

                eye_probability = float(
                    np.mean(eye_probabilities)
                )

                eye_closed = (
                    eye_probability < self.eye_threshold
                )

                eye_state = (
                    "CLOSED" if eye_closed else "OPEN"
                )

        # ------------------------------------------
        # UPDATE DROWSINESS ENGINE
        # ------------------------------------------

        result = self.engine.update(
            eye_closed=eye_closed,
            yawning=yawning,
            timestamp=time.monotonic()
        )

        # ------------------------------------------
        # SAVE LIVE DATA FOR STREAMLIT
        # ------------------------------------------

        new_data = {
            "face_detected": face_detected,
            "eye_state": eye_state,
            "yawn_state": yawn_state,
            "eye_probability": eye_probability,
            "yawn_probability": yawn_probability,
            "perclos": result["perclos"],
            "eye_closed_duration": result["eye_closed_duration"],
            "yawn_duration": result["yawn_duration"],
            "yawn_count": result["yawn_count"],
            "status": result["status"],
            "message": result["message"]
        }

        with self.data_lock:
            self.latest_data = new_data

        # Return processed webcam frame
        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# --------------------------------------------------
# UI HELPERS
# --------------------------------------------------

def get_live_data(ctx):
    """Return the latest processor data, or None if the camera is off."""

    processor = ctx.video_processor

    if processor is None or not ctx.state.playing:
        return None

    with processor.data_lock:
        return processor.latest_data.copy()


def format_probability(value):
    return f"{value:.0%}" if value is not None else "N/A"


def clamp01(value):
    return max(0.0, min(1.0, value))


STATUS_STYLES = {
    "NORMAL":  ("status-normal",  "🟢", "NORMAL"),
    "WARNING": ("status-warning", "🟡", "WARNING"),
    "DROWSY":  ("status-drowsy",  "🔴", "DROWSY - TAKE A BREAK"),
}


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("How it works")

    st.markdown("""
    1. **Face** is found with an OpenCV Haar cascade.
    2. **Eyes** are cropped and classified open/closed by a CNN.
    3. **Yawns** are classified from the face crop by a second CNN.
    4. A **drowsiness engine** combines both signals over time.
    """)

    st.divider()

    st.subheader("Alert rules")

    st.markdown("""
    - **Warning:** eyes closed for 1.5 s, a yawn lasting 1 s, or PERCLOS above 20%
    - **Drowsy:** eyes closed for 3 s, or PERCLOS above 40%
    - PERCLOS is measured over a 60 s window
    """)

    st.divider()

    st.subheader("Tips")

    st.markdown("""
    - Face the camera in good, even lighting
    - Keep your whole face in frame
    - Glasses glare can reduce eye accuracy
    """)


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.markdown(
    '<div class="dashboard-title">🚗 DriverGuard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="dashboard-subtitle">'
    'Real-time driver drowsiness monitoring'
    '</div>',
    unsafe_allow_html=True
)

# Slot for the status banner (filled in after the camera is created)
banner_slot = st.container()


# --------------------------------------------------
# MAIN DASHBOARD LAYOUT
# --------------------------------------------------

camera_col, data_col = st.columns(
    [1.6, 1],
    gap="large"
)


# --------------------------------------------------
# CAMERA COLUMN
# --------------------------------------------------

with camera_col:

    st.markdown(
        '<div class="section-title">Live camera</div>',
        unsafe_allow_html=True
    )

    ctx = webrtc_streamer(
        key="driverguard-camera",
        mode=WebRtcMode.SENDRECV,

        video_processor_factory=lambda: DriverGuardProcessor(
            eye_model,
            yawn_model
        ),

        rtc_configuration={
            "iceServers": [
                {"urls": ["stun:stun.l.google.com:19302"]}
            ]
        },

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        async_processing=True
    )

    st.caption(
        "Click START and allow browser camera access to begin monitoring."
    )


# --------------------------------------------------
# STATUS BANNER
# --------------------------------------------------

@st.fragment(run_every="500ms")
def status_banner():

    data = get_live_data(ctx)

    if data is None:
        css_class = "status-idle"
        icon = "📷"
        label = "CAMERA OFF"
        message = "Start the camera to begin monitoring."
    else:
        css_class, icon, label = STATUS_STYLES.get(
            data["status"],
            STATUS_STYLES["NORMAL"]
        )
        message = data["message"]

    st.markdown(
        f"""
        <div class="status-banner {css_class}">
            <div class="status-icon">{icon}</div>
            <div>
                <div class="status-label">{label}</div>
                <div class="status-message">{message}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


with banner_slot:
    status_banner()


# --------------------------------------------------
# LIVE MONITORING PANEL
# --------------------------------------------------

with data_col:

    st.markdown(
        '<div class="section-title">Monitoring overview</div>',
        unsafe_allow_html=True
    )

    @st.fragment(run_every="500ms")
    def monitoring_panel():

        data = get_live_data(ctx)

        if data is None:

            st.info(
                "Camera is not active. Start monitoring to see live results."
            )

            return

        # ------------------------------------------
        # FACE DETECTION
        # ------------------------------------------

        if data["face_detected"]:
            st.success("Face detected", icon="✅")
        else:
            st.warning("No face detected. Face the camera.", icon="⚠️")

        # ------------------------------------------
        # EYES
        # ------------------------------------------

        with st.container(border=True):

            st.markdown("**👁️ Eyes**")

            eye_col1, eye_col2 = st.columns(2)

            eye_col1.metric("State", data["eye_state"])
            eye_col2.metric(
                "Open probability",
                format_probability(data["eye_probability"])
            )

            if data["eye_probability"] is not None:
                st.progress(clamp01(data["eye_probability"]))

        # ------------------------------------------
        # YAWNS
        # ------------------------------------------

        with st.container(border=True):

            st.markdown("**😮 Yawning**")

            yawn_col1, yawn_col2 = st.columns(2)

            yawn_col1.metric("State", data["yawn_state"])
            yawn_col2.metric(
                "Yawn probability",
                format_probability(data["yawn_probability"])
            )

            if data["yawn_probability"] is not None:
                st.progress(clamp01(data["yawn_probability"]))

        # ------------------------------------------
        # DROWSINESS METRICS
        # ------------------------------------------

        with st.container(border=True):

            st.markdown("**📊 Drowsiness metrics**")

            st.metric("PERCLOS (60 s)", f"{data['perclos']:.1%}")
            st.progress(clamp01(data["perclos"]))

            m1, m2, m3 = st.columns(3)

            m1.metric(
                "Eyes closed",
                f"{data['eye_closed_duration']:.1f}s"
            )
            m2.metric(
                "Yawn length",
                f"{data['yawn_duration']:.1f}s"
            )
            m3.metric("Yawns", data["yawn_count"])


    monitoring_panel()


# --------------------------------------------------
# SYSTEM INFORMATION
# --------------------------------------------------

st.divider()

with st.expander("System information"):

    info_col1, info_col2 = st.columns(2)

    with info_col1:

        st.markdown("""
        **Deep learning models**

        - Eye CNN: Loaded
        - Yawn CNN: Loaded
        - Framework: TensorFlow / Keras
        """)

    with info_col2:

        st.markdown("""
        **Computer vision**

        - Face detection: OpenCV Haar Cascade
        - Eye threshold: 0.65
        - Yawn threshold: 0.40
        """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.caption(
    "DriverGuard | Deep Learning Project | "
    "Computer Vision and Real-Time Monitoring  \n"
    "Experimental prototype. Not a certified driving-safety system."
)