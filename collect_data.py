import os
import csv
import time
import math
import cv2
import numpy as np

# ----------------------------
# Config
# ----------------------------
K = 8  # number of sectors/notes
SAVE_FPS = 10  # how many labeled frames per second to save when recording
WINDOW_NAME = "Data Collector (Two-Hand Note Wheel)"

NOTE_NAMES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]

# Left labels: 1..8 = sectors, 0 = NONE
LEFT_KEYS = {ord(str(i + 1)): i for i in range(K)}  # '1'->0 ... '8'->7
LEFT_NONE_KEY = ord('0')

# Right labels: q..i = sectors, p = NONE
RIGHT_KEY_CHARS = ['q', 'w', 'e', 'r', 't', 'y', 'u', 'i']
RIGHT_KEYS = {ord(RIGHT_KEY_CHARS[i]): i for i in range(K)}
RIGHT_NONE_KEY = ord('p')

# Recording toggle
TOGGLE_RECORD_KEY = ord('o')   # press 'o' to start/stop recording
QUIT_KEY = 27                  # ESC

# Output locations
DATA_DIR = "data"
IMG_DIR = os.path.join(DATA_DIR, "images")
CSV_PATH = os.path.join(DATA_DIR, "labels.csv")
# ----------------------------


def ensure_dirs():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)


def draw_wheel(frame: np.ndarray, cx: int, cy: int, R: int, R0: int,
               left_sector: int | None, right_sector: int | None):
    """Draw wheel + sector labels + highlights for left/right current labels."""
    h, w = frame.shape[:2]

    # Base wheel
    cv2.circle(frame, (cx, cy), R, (255, 255, 255), 2)
    cv2.circle(frame, (cx, cy), R0, (255, 255, 255), 2)
    cv2.putText(frame, "NONE", (cx - 30, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Sector lines + labels
    for i in range(K):
        angle = (2 * math.pi * i) / K
        x2 = int(cx + R * math.cos(angle))
        y2 = int(cy + R * math.sin(angle))
        cv2.line(frame, (cx, cy), (x2, y2), (180, 180, 180), 1)

        mid_angle = (2 * math.pi * (i + 0.5)) / K
        lx = int(cx + (R * 0.78) * math.cos(mid_angle))
        ly = int(cy + (R * 0.78) * math.sin(mid_angle))
        cv2.putText(frame, NOTE_NAMES[i], (lx - 18, ly + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Highlight sectors with transparent overlay
    overlay = frame.copy()

    def fill_sector(sector_idx: int, color_bgr: tuple[int, int, int]):
        start_deg = (360.0 * sector_idx) / K
        end_deg = (360.0 * (sector_idx + 1)) / K

        cv2.ellipse(
            overlay,
            (cx, cy),
            (R, R),
            0,
            start_deg,
            end_deg,
            color_bgr,
            thickness=-1
        )
        # Punch out center NONE region
        cv2.circle(overlay, (cx, cy), R0, (0, 0, 0), thickness=-1)

    # left highlight (blue), right highlight (green)
    if left_sector is not None:
        fill_sector(left_sector, (200, 120, 30))
    if right_sector is not None:
        fill_sector(right_sector, (60, 200, 60))

    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # Instructions
    cv2.putText(frame, "Left: 1-8 sectors, 0 NONE | Right: q-i sectors, p NONE",
                (10, h - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(frame, "Press 'o' to START/STOP recording | ESC quit",
                (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def sector_to_label(sector: int | None) -> int:
    """CSV label format: 0 = NONE, 1..8 = sector index+1"""
    return 0 if sector is None else (sector + 1)


def main():
    ensure_dirs()

    # Create CSV if none exists
    new_csv = not os.path.exists(CSV_PATH)
    csv_file = open(CSV_PATH, "a", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    if new_csv:
        writer.writerow(["frame", "left_label", "right_label", "timestamp"])

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (VideoCapture(0)).")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 1140)

    left_sector = None
    right_sector = None
    recording = False
    last_save_time = 0.0
    frame_idx = 0

    while True:
        ok, raw_frame = cap.read()
        if not ok:
            break

        raw_frame = cv2.flip(raw_frame, 1)
        h, w = raw_frame.shape[:2]
        cx, cy = w // 2, h // 2
        R = int(min(w, h) * 0.5)
        R0 = int(R * 0.38)

        # Separate copy for the UI
        display_frame = raw_frame.copy()

        draw_wheel(display_frame, cx, cy, R, R0, left_sector, right_sector)

        # Recording status overlay
        status = "REC ON" if recording else "REC OFF"
        color = (0, 255, 0) if recording else (0, 0, 255)
        cv2.putText(display_frame, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Current labels overlay
        left_text = "NONE" if left_sector is None else NOTE_NAMES[left_sector]
        right_text = "NONE" if right_sector is None else NOTE_NAMES[right_sector]
        cv2.putText(display_frame, f"Left:  {left_text}", (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Right: {right_text}", (10, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow(WINDOW_NAME, display_frame)

        # Handle key input
        key = cv2.waitKey(1) & 0xFF
        if key == QUIT_KEY:
            break

        if key == TOGGLE_RECORD_KEY:
            recording = not recording
            print("Recording:", "ON" if recording else "OFF")

        # Update left label
        if key in LEFT_KEYS:
            left_sector = LEFT_KEYS[key]
        elif key == LEFT_NONE_KEY:
            left_sector = None

        # Update right label
        if key in RIGHT_KEYS:
            right_sector = RIGHT_KEYS[key]
        elif key == RIGHT_NONE_KEY:
            right_sector = None

        # Save frame at SAVE_FPS when recording
        now = time.time()
        if recording and (now - last_save_time) >= (1.0 / SAVE_FPS):
            frame_idx += 1
            filename = f"frame_{frame_idx:06d}.jpg"
            path = os.path.join(IMG_DIR, filename)

            # Save raw unedited frame
            cv2.imwrite(path, raw_frame)

            writer.writerow([os.path.join("images", filename),
                             sector_to_label(left_sector),
                             sector_to_label(right_sector),
                             now])
            csv_file.flush()
            last_save_time = now

    cap.release()
    cv2.destroyAllWindows()
    csv_file.close()


if __name__ == "__main__":
    main()