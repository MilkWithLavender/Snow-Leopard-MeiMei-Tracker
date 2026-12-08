import subprocess
from pathlib import Path
from threading import Lock
from time import monotonic_ns

import cv2
import mediapipe as mp
import numpy as np

BaseOptions = mp.tasks.BaseOptions
GestureRecognizer = mp.tasks.vision.GestureRecognizer
GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

# Hand skeleton connections (21 landmarks per hand).
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm
]

# The recognizer runs asynchronously; the callback stores the newest result here.
latest_result = None
result_lock = Lock()


def on_result(result, _output_image: mp.Image, _timestamp_ms: int):
    global latest_result
    with result_lock:
        latest_result = result


def draw_result(frame, result):
    height, width = frame.shape[:2]
    for i, landmarks in enumerate(result.hand_landmarks):
        points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame, point, 4, (0, 0, 255), -1)

        label = "None"
        if i < len(result.gestures) and result.gestures[i]:
            top = result.gestures[i][0]
            label = f"{top.category_name} ({top.score:.0%})"
        if i < len(result.handedness) and result.handedness[i]:
            label = f"{result.handedness[i][0].category_name}: {label}"

        x = min(p[0] for p in points)
        y = max(min(p[1] for p in points) - 10, 20)
        cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2, cv2.LINE_AA)


def has_open_palm(result):
    return any(
        gestures and gestures[0].category_name == "Open_Palm"
        for gestures in result.gestures
    )


class SongPlayer:
    """Plays an audio file with macOS's afplay while the snow leopard is shown.

    Detection can drop out for a frame or two, so the song only stops after the
    leopard has been gone for `grace_s` seconds.
    """

    def __init__(self, path, grace_s=0.5):
        self.path = path
        self.grace_ns = int(grace_s * 1e9)
        self.process = None
        self.last_seen_ns = 0

    def update(self, showing):
        now = monotonic_ns()
        if showing:
            self.last_seen_ns = now
            # Start (or restart once the song ends) while the leopard is visible.
            if self.process is None or self.process.poll() is not None:
                self.process = subprocess.Popen(["afplay", str(self.path)])
        elif self.process is not None and now - self.last_seen_ns > self.grace_ns:
            self.stop()

    def stop(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                self.process.wait()
            self.process = None


def scale_to_height(image, height):
    """Resize image to the given height, keeping its aspect ratio (no padding)."""
    width = round(image.shape[1] * height / image.shape[0])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def main():
    leopard_path = Path(__file__).with_name("snow_leopard.webp")
    leopard_image = cv2.imread(str(leopard_path))
    if leopard_image is None:
        raise FileNotFoundError(f"Could not load image: {leopard_path}")
    leopard_panel = None  # sized to match the camera frame once we have one
    empty_panel = None

    song_path = Path(__file__).with_name("Nova Charisma - Stolen From Each Other.mp3")
    if not song_path.is_file():
        raise FileNotFoundError(f"Song not found: {song_path}")
    player = SongPlayer(song_path)

    model_path = Path(__file__).with_name("gesture_recognizer.task")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Gesture model not found: {model_path}. "
            "Place gesture_recognizer.task next to this script."
        )

    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_hands=2,
        result_callback=on_result,
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Could not open camera 0. Check that a camera is connected and "
            "that this app has camera permission."
        )

    start_time_ns = monotonic_ns()
    last_timestamp_ms = -1
    try:
        with GestureRecognizer.create_from_options(options) as recognizer:
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the camera.")

                # Mirror so it behaves like a selfie view.
                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # LIVE_STREAM mode requires strictly increasing timestamps.
                timestamp_ms = (monotonic_ns() - start_time_ns) // 1_000_000
                if timestamp_ms <= last_timestamp_ms:
                    timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = timestamp_ms
                recognizer.recognize_async(mp_image, timestamp_ms)

                with result_lock:
                    result = latest_result
                if result is not None:
                    draw_result(frame, result)

                height = frame.shape[0]
                if leopard_panel is None or leopard_panel.shape[0] != height:
                    leopard_panel = scale_to_height(leopard_image, height)
                    empty_panel = np.zeros_like(leopard_panel)

                show_leopard = result is not None and has_open_palm(result)
                player.update(show_leopard)
                right_panel = leopard_panel if show_leopard else empty_panel
                canvas = np.hstack((frame, right_panel))

                cv2.imshow("Gesture Recognizer (press q to quit)", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        player.stop()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
