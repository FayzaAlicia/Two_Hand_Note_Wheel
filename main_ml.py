import os
import time
import math

import cv2
import numpy as np
import pygame
import mediapipe as mp

# ----------------------------
# Config
# ----------------------------
WINDOW_NAME = "Two-Hand Note Wheel (MediaPipe)"
K = 8
NOTE_NAMES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]  # sectors 0..7

# Audio
WAV_DIR = os.path.join("assets", "wav")
SAMPLE_RATE = 44100
AUDIO_CHANNEL_LEFT = 0
AUDIO_CHANNEL_RIGHT = 1
VOLUME_LEFT = 0.7
VOLUME_RIGHT = 0.7
SUSTAIN_LOOP = False
COOLDOWN_MS = 80

# MediaPipe Setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
# ----------------------------

def load_wav(note_name: str):
    path = os.path.join(WAV_DIR, f"{note_name}.wav")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing WAV: {path}")
    return pygame.mixer.Sound(path)

class HandNoteState:
    def __init__(self, channel, sounds, volume):
        self.channel = channel
        self.sounds = sounds
        self.volume = volume
        self.current_sector = None
        self.last_trigger_time = 0.0

    def set_sector(self, new_sector):
        now = time.time()
        if (now - self.last_trigger_time) * 1000.0 < COOLDOWN_MS:
            return

        if new_sector == self.current_sector:
            return

        if self.current_sector is not None:
            self.channel.stop()

        self.current_sector = new_sector

        if new_sector is not None:
            snd = self.sounds[new_sector]
            self.channel.set_volume(self.volume)
            loops = -1 if SUSTAIN_LOOP else 0
            self.channel.play(snd, loops=loops)

        self.last_trigger_time = now

def draw_wheel(frame, cx, cy, R, R0, left_sector, right_sector):
    h, w = frame.shape[:2]
    cv2.circle(frame, (cx, cy), R, (255, 255, 255), 2)
    cv2.circle(frame, (cx, cy), R0, (255, 255, 255), 2)
    cv2.putText(frame, "NONE", (cx - 30, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    for i in range(K):
        angle = (2 * math.pi * i) / K
        x2 = int(cx + R * math.cos(angle))
        y2 = int(cy + R * math.sin(angle))
        cv2.line(frame, (cx, cy), (x2, y2), (180, 180, 180), 1)

        mid_angle = (2 * math.pi * (i + 0.5)) / K
        lx = int(cx + (R * 0.70) * math.cos(mid_angle))
        ly = int(cy + (R * 0.70) * math.sin(mid_angle))
        cv2.putText(frame, NOTE_NAMES[i], (lx - 18, ly + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    overlay = frame.copy()

    def fill_sector(sector_idx, color_bgr):
        start_deg = (360.0 * sector_idx) / K
        end_deg = (360.0 * (sector_idx + 1)) / K
        cv2.ellipse(overlay, (cx, cy), (R, R), 0, start_deg, end_deg, color_bgr, thickness=-1)
        cv2.circle(overlay, (cx, cy), R0, (0, 0, 0), thickness=-1)

    if left_sector is not None:
        fill_sector(left_sector, (200, 120, 30))
    if right_sector is not None:
        fill_sector(right_sector, (60, 200, 60))

    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    ltxt = "NONE" if left_sector is None else NOTE_NAMES[left_sector]
    rtxt = "NONE" if right_sector is None else NOTE_NAMES[right_sector]
    cv2.putText(frame, f"Left:  {ltxt}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Right: {rtxt}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "ESC quit", (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

def main():
    # Audio Init
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)
    pygame.init()
    pygame.mixer.init()

    sounds = [load_wav(n) for n in NOTE_NAMES]
    left_hand_audio = HandNoteState(pygame.mixer.Channel(AUDIO_CHANNEL_LEFT), sounds, VOLUME_LEFT)
    right_hand_audio = HandNoteState(pygame.mixer.Channel(AUDIO_CHANNEL_RIGHT), sounds, VOLUME_RIGHT)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 720)

    # Initialize MediaPipe Hands
    with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
    ) as hands:

        while True:
            frame_count = 0
            fps_start_time = time.time()
            avg_fps = 0.0

            ok, frame = cap.read()

            frame_count += 1
            elapsed = time.time() - fps_start_time
            if elapsed > 0:
                avg_fps = frame_count / elapsed

            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            cx, cy = w // 2, h // 2
            R = int(min(w, h) * 0.50)
            R0 = int(R * 0.28)

            # Convert BGR to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            left_sector = None
            right_sector = None

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw the skeleton on the hands
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    # Get coordinates for the Index Finger Tip (Landmark 8) and Wrist (Landmark 0)
                    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    wrist = hand_landmarks.landmark[mp_hands.HandLandmark.WRIST]

                    # Convert normalized coordinates (0.0 to 1.0) to pixel coordinates
                    px, py = int(index_tip.x * w), int(index_tip.y * h)
                    wx = int(wrist.x * w)

                    # Calculate distance from finger tip to center of wheel
                    dist = math.hypot(px - cx, py - cy)


                    sector = None
                    # If finger is inside the active ring area
                    if R0 <= dist <= R:
                        # Calculate angle in radians
                        angle = math.atan2(py - cy, px - cx)
                        if angle < 0:
                            angle += 2 * math.pi

                        # Convert angle to sector index (0 to 7)
                        sector = int((angle / (2 * math.pi)) * K) % K

                    # Assign to left or right audio channel based on which side of the screen the wrist is on
                    if wx < cx:
                        left_sector = sector
                    else:
                        right_sector = sector

            # Trigger audio
            left_hand_audio.set_sector(left_sector)
            right_hand_audio.set_sector(right_sector)

            # Draw UI
            draw_wheel(frame, cx, cy, R, R0, left_sector, right_sector)
            cv2.putText(frame, f"FPS: {avg_fps:.2f}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()

if __name__ == "__main__":
    main()