
import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time
import os
import urllib.request

# Download the hand landmark model automatically
MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading hand detection model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# Screen settings
screen_width, screen_height = pyautogui.size()
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.02

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=1
)

# Hand skeleton connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def distance(point1, point2):
    return math.hypot(
        point1[0] - point2[0],
        point1[1] - point2[1]
    )


def finger_is_up(landmarks, tip, pip):
    return landmarks[tip].y < landmarks[pip].y


def main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Webcam could not be opened.")
        return

    smooth_x, smooth_y = screen_width // 2, screen_height // 2
    smoothing = 0.25

    last_click_time = 0
    last_double_time = 0
    click_cooldown = 0.7
    double_cooldown = 1.0

    previous_scroll_y = None
    previous_timestamp = -1
    start_time = time.monotonic()

    print("Virtual Mouse Started. Press Q to quit.")

    try:
        with HandLandmarker.create_from_options(options) as landmarker:

            while True:
                success, frame = camera.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)
                height, width, _ = frame.shape

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp = int(
                    (time.monotonic() - start_time) * 1000
                )
                timestamp = max(timestamp, previous_timestamp + 1)
                previous_timestamp = timestamp

                result = landmarker.detect_for_video(
                    mp_image, timestamp
                )

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]

                    points = [
                        (int(lm.x * width), int(lm.y * height))
                        for lm in landmarks
                    ]

                    # Draw hand landmarks and skeleton
                    for start, end in HAND_CONNECTIONS:
                        cv2.line(
                            frame, points[start], points[end],
                            (255, 255, 0), 2
                        )

                    for point in points:
                        cv2.circle(
                            frame, point, 4, (0, 255, 0), -1
                        )

                    index_up = finger_is_up(landmarks, 8, 6)
                    middle_up = finger_is_up(landmarks, 12, 10)
                    ring_up = finger_is_up(landmarks, 16, 14)
                    pinky_up = finger_is_up(landmarks, 20, 18)

                    thumb_index = distance(points[4], points[8])
                    thumb_middle = distance(points[4], points[12])

                    pinch_limit = width * 0.045
                    current_time = time.monotonic()

                    # Gesture 1: Move cursor with index finger
                    if (index_up and not middle_up and
                            not ring_up and not pinky_up and
                            thumb_index > pinch_limit):

                        target_x = np.interp(
                            landmarks[8].x,
                            [0.05, 0.95],
                            [0, screen_width]
                        )

                        target_y = np.interp(
                            landmarks[8].y,
                            [0.05, 0.95],
                            [0, screen_height]
                        )

                        smooth_x += (
                            target_x - smooth_x
                        ) * smoothing

                        smooth_y += (
                            target_y - smooth_y
                        ) * smoothing

                        pyautogui.moveTo(
                            int(smooth_x), int(smooth_y)
                        )

                        cv2.putText(
                            frame, "CURSOR MOVING",
                            (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 0), 2
                        )

                    # Gesture 2: Thumb and index pinch = left click
                    if thumb_index < pinch_limit:
                        if current_time - last_click_time > click_cooldown:
                            pyautogui.click()
                            last_click_time = current_time

                        cv2.putText(
                            frame, "LEFT CLICK",
                            (10, 75),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2
                        )

                    # Gesture 3: Thumb and middle pinch = double click
                    elif thumb_middle < pinch_limit:
                        if current_time - last_double_time > double_cooldown:
                            pyautogui.doubleClick()
                            last_double_time = current_time

                        cv2.putText(
                            frame, "DOUBLE CLICK",
                            (10, 75),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 0, 255), 2
                        )

                    # Gesture 4: Index + middle fingers = scrolling
                    if index_up and middle_up and not ring_up and not pinky_up:
                        current_y = landmarks[8].y

                        if previous_scroll_y is not None:
                            change = previous_scroll_y - current_y

                            if abs(change) > 0.015:
                                scroll_amount = 1 if change > 0 else -1
                                pyautogui.scroll(scroll_amount)

                        previous_scroll_y = current_y

                        cv2.putText(
                            frame, "SCROLL MODE",
                            (10, 110),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (255, 255, 0), 2
                        )
                    else:
                        previous_scroll_y = None

                else:
                    previous_scroll_y = None

                cv2.putText(
                    frame,
                    "Virtual Mouse | Press Q to Quit",
                    (10, height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2
                )

                cv2.imshow("Virtual Mouse", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    except pyautogui.FailSafeException:
        print("PyAutoGUI safety stop activated.")

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
