import os
import time
import math
import cv2
import numpy as np
import pygame

# ----------------------------
# Config
# ----------------------------
K = 8  # number of note sectors
WINDOW_NAME = "Two-Hand Note Wheel (keyboard-controlled MVP)"

# Note name
NOTE_NAMES = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"]

# Left hand controls: 1..8 = sectors, 0 = NONE
LEFT_KEYS = {ord(str(i + 1)): i for i in range(K)}  # '1'->0 ... '8'->7
LEFT_NONE_KEY = ord('0')

# Right hand controls: q..i = sectors, p = NONE
RIGHT_KEY_CHARS = ['q', 'w', 'e', 'r', 't', 'y', 'u', 'i']  # 8 keys
RIGHT_KEYS = {ord(RIGHT_KEY_CHARS[i]): i for i in range(K)}
RIGHT_NONE_KEY = ord('p')

# Audio
WAV_DIR = os.path.join("assets", "wav")
SAMPLE_RATE = 44100
AUDIO_CHANNEL_LEFT = 0
AUDIO_CHANNEL_RIGHT = 1
VOLUME_LEFT = 0.9
VOLUME_RIGHT = 0.9

# Playability
COOLDOWN_MS = 150  # prevent rapid retrigger spamming
# ----------------------------


def load_wav(note_name: str):
    path = os.path.join(WAV_DIR, f"{note_name}.wav")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing WAV: {path}")
    return pygame.mixer.Sound(path)


def draw_wheel(frame: np.ndarray, cx: int, cy: int, R: int, R0: int,
               left_sector: int | None, right_sector: int | None):
    """Draws the wheel + highlights active sectors."""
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

        # label at mid-angle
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
        # Fill outer sector ring area using ellipse arc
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
        # Punch out center NONE circle so only ring remains
        cv2.circle(overlay, (cx, cy), R0, (0, 0, 0), thickness=-1)

    # left = blue, right = green
    if left_sector is not None:
        fill_sector(left_sector, (200, 120, 30))
    if right_sector is not None:
        fill_sector(right_sector, (60, 200, 60))

    # Blend overlay into frame
    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # Instructions
    cv2.putText(frame, "Left: 1-8 sectors, 0 NONE | Right: q-i sectors, p NONE | ESC quit",
                (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


class HandNoteState:
    """Keeps current sector and triggers audio note-on/off cleanly."""
    def __init__(self, channel: pygame.mixer.Channel, sounds: list[pygame.mixer.Sound], volume: float):
        self.channel = channel
        self.sounds = sounds
        self.volume = volume
        self.current_sector: int | None = None
        self.last_trigger_time = 0.0

    def set_sector(self, new_sector: int | None):
        now = time.time()
        if (now - self.last_trigger_time) * 1000.0 < COOLDOWN_MS:
            return  # cooldown

        if new_sector == self.current_sector:
            return

        # Stop previous
        if self.current_sector is not None:
            self.channel.stop()

        self.current_sector = new_sector

        # Start new
        if new_sector is not None:
            snd = self.sounds[new_sector]
            self.channel.set_volume(self.volume)
            # Loop so the note sustains while "held"
            # If your WAV is not loop-friendly, replace with: self.channel.play(snd)
            self.channel.play(snd, loops=-1)

        self.last_trigger_time = now


def main():
    # Init audio
    pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, 512)
    pygame.init()
    pygame.mixer.init()

    # Load note WAVs
    sounds = [load_wav(n) for n in NOTE_NAMES]

    left_channel = pygame.mixer.Channel(AUDIO_CHANNEL_LEFT)
    right_channel = pygame.mixer.Channel(AUDIO_CHANNEL_RIGHT)

    left_hand = HandNoteState(left_channel, sounds, VOLUME_LEFT)
    right_hand = HandNoteState(right_channel, sounds, VOLUME_RIGHT)

    # Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (VideoCapture(0)).")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, 1280, 1140)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # mirror feels more natural
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        R = int(min(w, h) * 0.5)
        R0 = int(R * 0.38)

        # Draw UI
        draw_wheel(frame, cx, cy, R, R0, left_hand.current_sector, right_hand.current_sector)

        cv2.imshow(WINDOW_NAME, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

        # Left hand keyboard control
        if key in LEFT_KEYS:
            left_hand.set_sector(LEFT_KEYS[key])
        elif key == LEFT_NONE_KEY:
            left_hand.set_sector(None)

        # Right hand keyboard control
        if key in RIGHT_KEYS:
            right_hand.set_sector(RIGHT_KEYS[key])
        elif key == RIGHT_NONE_KEY:
            right_hand.set_sector(None)

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()


if __name__ == "__main__":
    main()