
from pathlib import Path
import io
import json
import random

import cv2
import lmdb
import numpy as np
from PIL import Image

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# Project and dataset locations
ROOT = Path(r"D:\Mini Project\project")
DB_PATH = Path(r"D:\Mini Project\dataset\DocTamperV1-TrainingSet")
OUT_DIR = ROOT / "models" / "doctamper"
REPORT_DIR = ROOT / "reports" / "dataset"

# Initial experiment settings for an RTX 3050 with 6 GB VRAM
IMAGE_SIZE = 256
MAX_SAMPLES = 1000
VAL_FRACTION = 0.2
EPOCHS = 5
BATCH_SIZE = 8
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


class SmallUNet(nn.Module):
    """Small U-Net for pixel-level tampering mask prediction."""

    def __init__(self):
        super().__init__()

        def block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.ReLU(inplace=True),
            )

        self.enc1 = block(3, 16)
        self.enc2 = block(16, 32)
        self.enc3 = block(32, 64)
        self.pool = nn.MaxPool2d(2)

        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        d2 = self.up2(e3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.out(d1)


def load_samples():
    db_file = DB_PATH / "data.mdb"

    if not db_file.exists():
        raise FileNotFoundError(
            f"Cannot find {db_file}. Check DB_PATH and dataset extraction."
        )

    env = lmdb.open(
        str(DB_PATH),
        readonly=True,
        lock=False,
        readahead=False,
        max_readers=1,
    )

    images, masks = [], []
    skipped = 0

    try:
        with env.begin() as txn:
            indices = []

            for key, _ in txn.cursor():
                if key.startswith(b"image-"):
                    try:
                        indices.append(int(key[6:]))
                    except ValueError:
                        continue

            indices.sort()
            random.shuffle(indices)
            indices = indices[:MAX_SAMPLES]

            for index in indices:
                suffix = f"{index:09d}"
                image_bytes = txn.get(f"image-{suffix}".encode())
                label_bytes = txn.get(f"label-{suffix}".encode())

                if not image_bytes or not label_bytes:
                    skipped += 1
                    continue

                try:
                    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    image = image.resize(
                        (IMAGE_SIZE, IMAGE_SIZE),
                        Image.Resampling.BILINEAR,
                    )
                    image = np.asarray(image, dtype=np.float32) / 255.0

                    mask = cv2.imdecode(
                        np.frombuffer(label_bytes, dtype=np.uint8),
                        cv2.IMREAD_GRAYSCALE,
                    )

                    if mask is None:
                        skipped += 1
                        continue

                    mask = cv2.resize(
                        mask,
                        (IMAGE_SIZE, IMAGE_SIZE),
                        interpolation=cv2.INTER_NEAREST,
                    )

                    # Binary foreground mask; verify mask semantics separately.
                    mask = (mask > 0).astype(np.float32)

                    images.append(image.transpose(2, 0, 1))
                    masks.append(mask[None, :, :])

                except Exception as exc:
                    skipped += 1
                    print(f"Skipped sample {index}: {exc}")

    finally:
        env.close()

    if len(images) < 10:
        raise RuntimeError(
            f"Only {len(images)} valid pairs were loaded; "
            "at least 10 are required for this experiment."
        )

    x = torch.tensor(np.asarray(images), dtype=torch.float32)
    y = torch.tensor(np.asarray(masks), dtype=torch.float32)

    print(f"Loaded image-mask pairs: {len(x)}")
    print(f"Skipped records: {skipped}")
    print(f"Positive mask pixel fraction: {y.mean().item():.6f}")

    return x, y


def dice_score(probabilities, targets):
    predictions = (probabilities >= 0.5).float()
    intersection = (predictions * targets).sum(dim=(1, 2, 3))
    total = predictions.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    score = (2 * intersection + 1e-7) / (total + 1e-7)
    return score.mean().item()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Check the CUDA-enabled PyTorch installation "
            "before starting GPU training."
        )

    device = torch.device("cuda")
    print("Training device:", device)
    print("GPU:", torch.cuda.get_device_name(0))

    x, y = load_samples()

    order = torch.randperm(
        len(x),
        generator=torch.Generator().manual_seed(SEED),
    )
    split = max(1, int(len(order) * (1 - VAL_FRACTION)))
    train_ids, val_ids = order[:split], order[split:]

    train_ds = TensorDataset(x[train_ids], y[train_ids])
    val_ds = TensorDataset(x[val_ids], y[val_ids])

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    model = SmallUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    best_dice = -1.0
    history = []

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item() * len(xb)

        model.eval()
        total_val_loss = 0.0
        val_dice = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)

                logits = model(xb)
                total_val_loss += loss_fn(logits, yb).item() * len(xb)
                val_dice.append(dice_score(torch.sigmoid(logits), yb))

        train_loss = total_train_loss / len(train_ds)
        val_loss = total_val_loss / max(1, len(val_ds))
        mean_dice = float(np.mean(val_dice)) if val_dice else 0.0

        result = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_dice": mean_dice,
        }
        history.append(result)
        print(result, flush=True)

        if mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "image_size": IMAGE_SIZE,
                    "architecture": "SmallUNet",
                    "threshold": 0.5,
                },
                OUT_DIR / "doctamper_unet.pth",
            )

    report = {
        "dataset": str(DB_PATH),
        "usable_samples": len(x),
        "training_samples": len(train_ds),
        "validation_samples": len(val_ds),
        "epochs": EPOCHS,
        "image_size": IMAGE_SIZE,
        "device": str(device),
        "best_validation_dice": best_dice,
        "history": history,
        "note": (
            "Initial subset experiment. Validation uses a random split of "
            "the training database. Evaluate on the separate official test "
            "set before drawing conclusions about generalization."
        ),
    }

    report_path = REPORT_DIR / "doctamper_training.json"
    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\nModel saved:", OUT_DIR / "doctamper_unet.pth")
    print("Report saved:", report_path)


if __name__ == "__main__":
    main()
