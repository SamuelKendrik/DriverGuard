import sys
import time
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------
# PROJECT PATH
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import IMG_HEIGHT, IMG_WIDTH
from src.model_binary import build_binary_cnn
from src.drowsiness_engine import DrowsinessEngine


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

EYE_THRESHOLD = 0.65
YAWN_THRESHOLD = 0.40

CAMERA_INDEX = 0

MODEL_DIR = PROJECT_ROOT / "models"

EYE_MODEL_PATH = MODEL_DIR / "driverguard_eye.weights.h5"
YAWN_MODEL_PATH = MODEL_DIR / "driverguard_yawn.weights.h5"


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

def load_model(model_name, weights_path):

    if not weights_path.exists():
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}"
        )

    model = build_binary_cnn(model_name)
    model.load_weights(weights_path)

    return model


print("Loading DriverGuard models...")

eye_model = load_model(
    "DriverGuard_eye",
    EYE_MODEL_PATH
)

yawn_model = load_model(
    "DriverGuard_yawn",
    YAWN_MODEL_PATH
)

print("Models loaded successfully.")


# --------------------------------------------------
# LOAD OPENCV DETECTORS
# --------------------------------------------------

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

eye_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_eye.xml"
)

if face_detector.empty() or eye_detector.empty():
    raise RuntimeError("Could not load OpenCV Haar cascades.")


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def prepare_image(image):

    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (IMG_WIDTH, IMG_HEIGHT)
    )

    image = image.astype("float32") / 255.0

    return np.expand_dims(image, axis=0)


def predict_probability(model, image):

    prepared = prepare_image(image)

    probability = model.predict(
        prepared,
        verbose=0
    )[0][0]

    return float(probability)


# --------------------------------------------------
# INITIALIZE ENGINE AND CAMERA
# --------------------------------------------------

engine = DrowsinessEngine()

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():
    raise RuntimeError(
        "Could not open webcam. Check camera permissions."
    )

print("\nDriverGuard started.")
print("Press Q to quit.")


# --------------------------------------------------
# DISPLAY SETTINGS
# --------------------------------------------------

STATUS_COLORS = {
    "NORMAL": (0, 200, 0),
    "WARNING": (0, 165, 255),
    "DROWSY": (0, 0, 255),
    "NO FACE": (150, 150, 150)
}


def draw_text(frame, text, position, color=(255, 255, 255), scale=0.6):

    cv2.putText(
        frame,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2
    )


# --------------------------------------------------
# MAIN WEBCAM LOOP
# --------------------------------------------------

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Could not read webcam frame.")
            break

        frame = cv2.flip(frame, 1)

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=5,
            minSize=(80, 80)
        )

        eye_closed = None
        yawning = None

        eye_probability = None
        yawn_probability = None

        # ------------------------------------------
        # FACE DETECTION
        # ------------------------------------------

        if len(faces) > 0:

            # Select the largest detected face.
            x, y, w, h = max(
                faces,
                key=lambda face: face[2] * face[3]
            )

            face_gray = gray[y:y + h, x:x + w]
            face_color = frame[y:y + h, x:x + w]

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # --------------------------------------
            # YAWN PREDICTION
            # --------------------------------------

            yawn_probability = predict_probability(
                yawn_model,
                face_color
            )

            yawning = (
                yawn_probability >= YAWN_THRESHOLD
            )

            # --------------------------------------
            # EYE DETECTION
            # --------------------------------------

            upper_face_gray = face_gray[
                :int(h * 0.65), :
            ]

            detected_eyes = eye_detector.detectMultiScale(
                upper_face_gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(20, 15)
            )

            detected_eyes = sorted(
                detected_eyes,
                key=lambda eye: eye[2] * eye[3],
                reverse=True
            )[:2]

            detected_eyes = sorted(
                detected_eyes,
                key=lambda eye: eye[0]
            )

            eye_probabilities = []

            for ex, ey, ew, eh in detected_eyes:

                margin_x = int(ew * 0.15)
                margin_y = int(eh * 0.25)

                x1 = max(0, ex - margin_x)
                y1 = max(0, ey - margin_y)

                x2 = min(
                    face_color.shape[1],
                    ex + ew + margin_x
                )

                y2 = min(
                    face_color.shape[0],
                    ey + eh + margin_y
                )

                eye_crop = face_color[y1:y2, x1:x2]

                if eye_crop.size == 0:
                    continue

                probability = predict_probability(
                    eye_model,
                    eye_crop
                )

                eye_probabilities.append(probability)

                cv2.rectangle(
                    frame,
                    (x + x1, y + y1),
                    (x + x2, y + y2),
                    (255, 200, 0),
                    2
                )

            if eye_probabilities:

                eye_probability = float(
                    np.mean(eye_probabilities)
                )

                # Eye model predicts probability of OPEN.
                eye_closed = (
                    eye_probability < EYE_THRESHOLD
                )

        # ------------------------------------------
        # UPDATE DROWSINESS ENGINE
        # ------------------------------------------

        result = engine.update(
            eye_closed=eye_closed,
            yawning=yawning
        )

        status = result["status"]

        status_color = STATUS_COLORS.get(
            status,
            (255, 255, 255)
        )

        # ------------------------------------------
        # DISPLAY PREDICTIONS
        # ------------------------------------------

        draw_text(
            frame,
            "DriverGuard - Real-Time Monitoring",
            (20, 35),
            scale=0.7
        )

        eye_text = (
            f"Eye open probability: {eye_probability:.2f}"
            if eye_probability is not None
            else "Eye: Not detected"
        )

        yawn_text = (
            f"Yawn probability: {yawn_probability:.2f}"
            if yawn_probability is not None
            else "Yawn: Not detected"
        )

        draw_text(frame, eye_text, (20, 75))
        draw_text(frame, yawn_text, (20, 110))

        draw_text(
            frame,
            f"PERCLOS: {result['perclos'] * 100:.1f}%",
            (20, 145)
        )

        draw_text(
            frame,
            f"Eye closure: {result['eye_closed_duration']:.1f}s",
            (20, 180)
        )

        draw_text(
            frame,
            f"Yawns (last 60s): {result['yawn_count']}",
            (20, 215)
        )

        # ------------------------------------------
        # DISPLAY ALERT STATUS
        # ------------------------------------------

        cv2.rectangle(
            frame,
            (10, 245),
            (frame.shape[1] - 10, 300),
            status_color,
            -1
        )

        cv2.putText(
            frame,
            f"STATUS: {status}",
            (25, 282),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        if status in ["WARNING", "DROWSY"]:

            cv2.putText(
                frame,
                result["message"],
                (20, 340),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

        elif status == "NO FACE":

            draw_text(
                frame,
                "Please position your face in the camera",
                (20, 340),
                (200, 200, 200)
            )

        # ------------------------------------------
        # SHOW WEBCAM
        # ------------------------------------------

        cv2.imshow(
            "DriverGuard - Drowsiness Monitoring",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nDriverGuard monitoring stopped.")