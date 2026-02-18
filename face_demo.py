import cv2
import numpy as np
import mediapipe as mp
import math

# ---------- MediaPipe Tasks ----------
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model_path = "face_landmarker.task"

BaseOptions = python.BaseOptions
FaceLandmarker = vision.FaceLandmarker
FaceLandmarkerOptions = vision.FaceLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

landmarker = FaceLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

# ---------- Landmark indices ----------
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]

# ---------- Blink system ----------
blink_total = 0
blink_counter = 0

baseline_samples = []
baseline_ear = 0.3  # fallback

CALIBRATION_FRAMES = 60

def eye_aspect_ratio(landmarks, eye_points, w, h):
    p = []
    for point in eye_points:
        x = int(landmarks[point].x * w)
        y = int(landmarks[point].y * h)
        p.append((x, y))

    A = math.dist(p[1], p[5])
    B = math.dist(p[2], p[4])
    C = math.dist(p[0], p[3])

    return (A + B) / (2.0 * C)

print("🧠 Attention Engine — Robust Blink Mode")

frame_ts = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, _ = frame.shape

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    frame_ts += 1

    result = landmarker.detect_for_video(mp_image, frame_ts)

    gaze_text = "UNKNOWN"
    attention = "OFF_SCREEN"

    if result.face_landmarks:

        attention = "ON_SCREEN"
        landmarks = result.face_landmarks[0]

        # ---------- EAR PER EYE ----------
        left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
        right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)

        # Use better visible eye
        ear = max(left_ear, right_ear)

        # ---------- Calibration ----------
        if len(baseline_samples) < CALIBRATION_FRAMES:
            baseline_samples.append(ear)
            baseline_ear = np.mean(baseline_samples)

        dynamic_thresh = baseline_ear * 0.75

        # ---------- Blink detection ----------
        if ear < dynamic_thresh:
            blink_counter += 1
        else:
            if blink_counter >= 2:
                blink_total += 1
            blink_counter = 0

        # ---------- Gaze ----------
        def iris_position(points):
            xs = [int(landmarks[p].x * w) for p in points]
            return sum(xs) / len(xs)

        left_pos = iris_position(LEFT_IRIS)
        right_pos = iris_position(RIGHT_IRIS)
        avg_pos = (left_pos + right_pos) / 2

        if avg_pos < w * 0.4:
            gaze_text = "LOOKING RIGHT"
        elif avg_pos > w * 0.6:
            gaze_text = "LOOKING LEFT"
        else:
            gaze_text = "CENTER"

        if gaze_text == "CENTER":
            attention = "FOCUSED"
        else:
            attention = "DISTRACTED"

    # ---------- UI ----------
    cv2.putText(frame, f"Gaze: {gaze_text}", (30, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.putText(frame, f"Attention: {attention}", (30, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.putText(frame, f"Blinks: {blink_total}", (30, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Robust Attention Engine", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
