import os
import random
import pandas as pd
import numpy as np
from PIL import Image
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.metrics import confusion_matrix, classification_report

# ----------------------------
# Config
# ----------------------------
CSV_PATH = os.path.join("data", "labels.csv")
IMG_ROOT = os.path.join("data")
OUT_MODEL = os.path.join("models", "note_wheel_cnn.pt")

K = 8
NUM_CLASSES = K + 1
IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 15
LR = 1e-4
SEED = 42

TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

LEFT_CROP_X = (0.00, 0.55)
RIGHT_CROP_X = (0.45, 1.00)
# ----------------------------


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_frame(frame_rel_path: str) -> Image.Image:
    path = os.path.join(IMG_ROOT, frame_rel_path)
    img = Image.open(path).convert("RGB")
    return img


def crop_half(img: Image.Image, side: str) -> Image.Image:
    w, h = img.size
    if side == "left":
        x0 = int(w * LEFT_CROP_X[0])
        x1 = int(w * LEFT_CROP_X[1])
    else:
        x0 = int(w * RIGHT_CROP_X[0])
        x1 = int(w * RIGHT_CROP_X[1])
    return img.crop((x0, 0, x1, h))


class TwoHandWheelDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df) * 2

    def __getitem__(self, idx):
        row_idx = idx // 2
        is_left = (idx % 2 == 0)

        row = self.df.iloc[row_idx]
        img = load_frame(row["frame"])

        if is_left:
            crop = crop_half(img, "left")
            label = int(row["left_label"])
        else:
            crop = crop_half(img, "right")
            label = int(row["right_label"])

        x = self.transform(crop)
        y = torch.tensor(label, dtype=torch.long)
        return x, y


def get_pretrained_model(num_classes: int):
    weights = models.MobileNet_V2_Weights.DEFAULT
    model = models.mobilenet_v2(weights=weights)

    # 1. Freeze first 70% of the feature extractor.
    # Leave the last few layers unfrozen to learn the hands.
    for param in model.features[:-6].parameters():
        param.requires_grad = False

    # 2. Increase dropout to 50% to prevent memorization
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, num_classes)
    )

    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_true = []
    total = 0
    correct = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1)
        total += y.numel()
        correct += (preds == y).sum().item()
        all_preds.extend(preds.cpu().tolist())
        all_true.extend(y.cpu().tolist())

    acc = correct / max(1, total)
    return acc, np.array(all_true), np.array(all_preds)


def main():
    set_seed(SEED)
    os.makedirs("models", exist_ok=True)

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Missing {CSV_PATH}. Run collect_data.py first.")

    df = pd.read_csv(CSV_PATH)

    def exists_frame(rel_path: str) -> bool:
        return os.path.exists(os.path.join(IMG_ROOT, rel_path))

    before = len(df)
    df = df[df["frame"].apply(exists_frame)].copy()
    after = len(df)
    print(f"Frames in CSV: {before} | Found on disk: {after} | Dropped: {before - after}")

    if after < 50:
        raise RuntimeError("Too few valid frames after filtering. Re-record data with collect_data.py.")

    for col in ["frame", "left_label", "right_label"]:
        if col not in df.columns:
            raise ValueError(f"labels.csv must contain columns: frame,left_label,right_label,timestamp")

    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n = len(df)
    n_train = int(n * TRAIN_SPLIT)
    n_val = int(n * VAL_SPLIT)
    train_df = df.iloc[:n_train]
    val_df = df.iloc[n_train:n_train + n_val]
    test_df = df.iloc[n_train + n_val:]

    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_ds = TwoHandWheelDataset(train_df, train_tf)
    val_ds = TwoHandWheelDataset(val_df, eval_tf)
    test_ds = TwoHandWheelDataset(test_df, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    print("Calculating class weights...")
    train_labels = []
    for i in range(len(train_ds)):
        _, y = train_ds[i]
        train_labels.append(y.item())

    counts = Counter(train_labels)
    total_samples = sum(counts.values())
    weights = [total_samples / (NUM_CLASSES * counts.get(i, 1)) for i in range(NUM_CLASSES)]
    class_weights = torch.FloatTensor(weights).to(device)
    print(f"Weights applied: {np.round(weights, 2)}")

    model = get_pretrained_model(NUM_CLASSES).to(device)

    # 3. Add an L2 penalty to the optimizer to stop weights from exploding
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)

    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=2)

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

        scheduler.step(val_acc)
        current_lr = opt.param_groups[0]['lr']

        print(f"Epoch {epoch:02d} | LR: {current_lr:.1e} | train loss {train_loss:.4f} acc {train_acc:.4f} | val acc {val_acc:.4f}")

        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "k": K,
                "img_size": IMG_SIZE,
                "left_crop_x": LEFT_CROP_X,
                "right_crop_x": RIGHT_CROP_X,
            }, OUT_MODEL)

    print("\nSaved best model to:", OUT_MODEL)

    ckpt = torch.load(OUT_MODEL, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])

    test_acc, y_true, y_pred = evaluate(model, test_loader, device)
    print("\nTEST ACC:", test_acc)
    print("\nConfusion Matrix (labels 0..8):\n", confusion_matrix(y_true, y_pred))
    print("\nClassification Report:\n", classification_report(y_true, y_pred, digits=4))


if __name__ == "__main__":
    main()