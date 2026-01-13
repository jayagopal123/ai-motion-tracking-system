import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import math
import winsound  # For sound alerts on Windows

# ===================== HAND LANDMARKER SETUP =====================
model_path = "hand_landmarker.task"

BaseOptions = python.BaseOptions
HandLandmarker = vision.HandLandmarker
HandLandmarkerOptions = vision.HandLandmarkerOptions
VisionRunningMode = vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

landmarker = HandLandmarker.create_from_options(options)

# Hand connections
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20)
]

# ===================== WEBCAM =====================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cv2.namedWindow("AI Hand Tracking + Motion + Speed", cv2.WINDOW_NORMAL)

frame_id = 0
prev_gray = None

# Speed tracking
prev_pos = {}
prev_time = {}


# Track previous motion state for edge detection
prev_motion = False

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # ===================== MOTION DETECTION =====================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    motion_detected = False
    if prev_gray is not None:
        diff = cv2.absdiff(prev_gray, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        motion_pixels = np.sum(thresh)
        if motion_pixels > 200000:
            motion_detected = True

    # Play sound only when motion starts (rising edge)
    if motion_detected and not prev_motion:
        winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)

    prev_motion = motion_detected
    prev_gray = gray

    status = "MOTION DETECTED" if motion_detected else "No Motion"
    color = (0, 0, 255) if motion_detected else (0, 255, 0)
    cv2.putText(frame, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # ===================== HAND TRACKING + SPEED =====================
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    current_time = time.time()
    result = landmarker.detect_for_video(mp_image, frame_id)
    frame_id += 1

    if result.hand_landmarks:
        for hand_id, hand_landmarks in enumerate(result.hand_landmarks):

            points = []
            for lm in hand_landmarks:
                x = int(lm.x * w)
                y = int(lm.y * h)
                points.append((x, y))
                cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)

            for start, end in HAND_CONNECTIONS:
                cv2.line(frame, points[start], points[end], (0, 255, 255), 2)

            # ===== SPEED CALC (Index Finger Tip) =====
            tip_x, tip_y = points[8]

            if hand_id in prev_pos:
                px, py = prev_pos[hand_id]
                dt = current_time - prev_time[hand_id]

                if dt > 0:
                    distance = math.sqrt((tip_x - px)**2 + (tip_y - py)**2)
                    speed = distance / dt  # pixels per second

                    cv2.putText(
                        frame,
                        f"Hand {hand_id+1} Speed: {int(speed)} px/s",
                        (20, 80 + hand_id * 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

            prev_pos[hand_id] = (tip_x, tip_y)
            prev_time[hand_id] = current_time

    # ===================== DISPLAY =====================
    cv2.imshow("AI Hand Tracking + Motion + Speed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
