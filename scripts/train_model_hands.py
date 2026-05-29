import os
import random
import time
import cv2
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import mediapipe as mp
from mediapipe.python.solutions import hands as mp_hands
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report


# ----------------------------
# Config
# ----------------------------
CSV_PATH = os.path.join("../data", "labels.csv")
IMG_ROOT = "data"  # csv stores paths like "images/frame_000001.jpg"

CROPS_DIR = os.path.join("../data", "hand_crops")
CROPS_CSV = os.path.join("../data", "hand_crops_labels.csv")

OUT_MODEL = os.path.join("../models", "note_wheel_cnn_hands.pt")

K = 8
NUM_CLASSES = K + 1  # 0=NONE, 1..8 sectors
IMG_SIZE = 128

BATCH_SIZE = 64
EPOCHS = 12
LR = 1e-3
SEED = 42

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# MediaPipe settings
MIN_DET_CONF = 0.6
MIN_TRK_CONF = 0.6
MODEL_COMPLEXITY = 0  # faster
# ----------------------------


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def swap_handedness(label: str) -> str:
    """
    Because your webcam feed is flipped (mirror), MediaPipe handedness is swapped.
    Swap it so 'Left'/'Right' align with your real left/right.
    """
    return "Right" if label == "Left" else "Left"


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class SmallCNN(nn.Module):
    # Must match your original training architecture
    def __init__(self, num_classes: int, img_size: int):
        super().__init__()
        s = img_size // 16
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(128 * s * s, 256), nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def make_hand_crops():
    """
    Reads data/labels.csv and data/images/*.
    Uses MediaPipe to crop each detected hand, and produces:
      - data/hand_crops/*.jpg
      - data/hand_crops_labels.csv with columns: crop,label,source_frame,handedness
    """
    os.makedirs(CROPS_DIR, exist_ok=True)

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError("Missing data/labels.csv. Run collect_data.py first.")

    df = pd.read_csv(CSV_PATH)
    needed = {"frame", "left_label", "right_label"}
    if not needed.issubset(set(df.columns)):
        raise ValueError("labels.csv must contain: frame,left_label,right_label,timestamp")

    # Filter rows with missing image files
    def exists_frame(rel_path: str) -> bool:
        return os.path.exists(os.path.join(IMG_ROOT, rel_path))

    before = len(df)
    df = df[df["frame"].apply(exists_frame)].copy()
    after = len(df)
    print(f"[CROPS] Frames in CSV: {before} | Found on disk: {after} | Dropped: {before-after}")

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        model_complexity=MODEL_COMPLEXITY,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRK_CONF
    )

    rows = []
    t0 = time.time()

    for i, row in df.iterrows():
        frame_rel = row["frame"]
        img_path = os.path.join(IMG_ROOT, frame_rel)
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue

        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        res = hands.process(img_rgb)

        if not res.multi_hand_landmarks or not res.multi_handedness:
            continue

        # Build detections
        dets = []
        for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
            raw_hand = hd.classification[0].label  # 'Left'/'Right' but swapped due to mirror
            hand = swap_handedness(raw_hand)
            score = float(hd.classification[0].score)

            xs = [p.x for p in lm.landmark]
            ys = [p.y for p in lm.landmark]

            x0 = int(min(xs) * w); x1 = int(max(xs) * w)
            y0 = int(min(ys) * h); y1 = int(max(ys) * h)

            # pad bbox
            pad_x = int(0.20 * (x1 - x0 + 1))
            pad_y = int(0.25 * (y1 - y0 + 1))
            x0 = clamp(x0 - pad_x, 0, w - 1)
            x1 = clamp(x1 + pad_x, 0, w - 1)
            y0 = clamp(y0 - pad_y, 0, h - 1)
            y1 = clamp(y1 + pad_y, 0, h - 1)

            if (x1 - x0) < 40 or (y1 - y0) < 40:
                continue

            dets.append((hand, score, (x0, y0, x1, y1)))

        if not dets:
            continue

        # If MediaPipe outputs duplicate handedness, resolve by x-position
        # leftmost -> Left, rightmost -> Right
        hands_present = [d[0] for d in dets]
        if hands_present.count("Left") > 1 or hands_present.count("Right") > 1:
            dets_sorted = sorted(dets, key=lambda d: (d[2][0] + d[2][2]) / 2.0)
            if len(dets_sorted) >= 1:
                dets_sorted[0] = ("Left", dets_sorted[0][1], dets_sorted[0][2])
            if len(dets_sorted) >= 2:
                dets_sorted[1] = ("Right", dets_sorted[1][1], dets_sorted[1][2])
            dets = dets_sorted[:2]

        # Save crops for each detected hand
        for hand, score, (x0, y0, x1, y1) in dets:
            label = int(row["left_label"]) if hand == "Left" else int(row["right_label"])
            if label < 0 or label > K:
                continue

            crop = img_bgr[y0:y1, x0:x1]
            if crop.size == 0:
                continue

            base = os.path.splitext(os.path.basename(frame_rel))[0]
            crop_name = f"{base}_{hand}_{i:06d}.jpg"
            crop_path = os.path.join(CROPS_DIR, crop_name)
            cv2.imwrite(crop_path, crop)

            rows.append({
                "crop": os.path.join("hand_crops", crop_name),
                "label": label,
                "source_frame": frame_rel,
                "handedness": hand,
                "score": score
            })

        if (i + 1) % 200 == 0:
            print(f"[CROPS] processed {i+1}/{len(df)} frames...")

    hands.close()

    crops_df = pd.DataFrame(rows)
    crops_df.to_csv(CROPS_CSV, index=False)
    print(f"[CROPS] wrote {len(crops_df)} crops to {CROPS_CSV} in {time.time()-t0:.1f}s")

    if len(crops_df) < 500:
        raise RuntimeError("Too few crops were generated. Ensure hands are visible in recordings.")


class CropsDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join("../data", row["crop"])
        img = Image.open(img_path).convert("RGB")
        x = self.transform(img)
        y = torch.tensor(int(row["label"]), dtype=torch.long)
        return x, y


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_true = []
    correct = 0
    total = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.numel()
        all_preds.extend(preds.cpu().tolist())
        all_true.extend(y.cpu().tolist())
    return correct / max(1, total), np.array(all_true), np.array(all_preds)


def main():
    set_seed(SEED)
    os.makedirs("../models", exist_ok=True)

    # Build crops if not present
    if not os.path.exists(CROPS_CSV):
        print("[INFO] No hand crop CSV found. Generating crops with MediaPipe...")
        make_hand_crops()

    crops_df = pd.read_csv(CROPS_CSV)
    crops_df = crops_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    n = len(crops_df)
    n_train = int(n * TRAIN_SPLIT)
    n_val = int(n * VAL_SPLIT)

    train_df = crops_df.iloc[:n_train]
    val_df = crops_df.iloc[n_train:n_train + n_val]
    test_df = crops_df.iloc[n_train + n_val:]

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.92, 1.08)),
        transforms.ToTensor(),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
    ])

    train_ds = CropsDataset(train_df, train_tf)
    val_ds = CropsDataset(val_df, eval_tf)
    test_ds = CropsDataset(test_df, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    model = SmallCNN(NUM_CLASSES, IMG_SIZE).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()

    best_val = -1.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()

            running_loss += loss.item() * y.size(0)
            preds = torch.argmax(logits, dim=1)
            running_correct += (preds == y).sum().item()
            running_total += y.numel()

        train_loss = running_loss / max(1, running_total)
        train_acc = running_correct / max(1, running_total)
        val_acc, _, _ = evaluate(model, val_loader, device)

        print(f"Epoch {epoch:02d} | train loss {train_loss:.4f} acc {train_acc:.4f} | val acc {val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "k": K,
                "img_size": IMG_SIZE,
                "trained_on": "mediapipe_hand_crops",
            }, OUT_MODEL)

    print("\nSaved best model to:", OUT_MODEL)

    ckpt = torch.load(OUT_MODEL, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    test_acc, y_true, y_pred = evaluate(model, test_loader, device)
    print("\nTEST ACC:", test_acc)
    print("\nConfusion Matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred, digits=4))


if __name__ == "__main__":
    main()
