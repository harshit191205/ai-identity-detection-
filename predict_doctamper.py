
from pathlib import Path
import argparse

import numpy as np
import torch
from torch import nn
from PIL import Image
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "doctamper" / "doctamper_unet.pth"
OUTPUT_PATH = ROOT / "reports" / "dataset" / "prediction_result.png"


class SmallUNet(nn.Module):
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)

    model = SmallUNet().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    size = int(checkpoint["image_size"])
    original = Image.open(image_path).convert("RGB")
    resized = original.resize((size, size), Image.Resampling.BILINEAR)

    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).to(device)

    with torch.no_grad():
        probabilities = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()

    mask = (probabilities >= args.threshold).astype(np.uint8)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    axes[0].imshow(original)
    axes[0].set_title("Input document")
    axes[1].imshow(probabilities, cmap="hot", vmin=0, vmax=1)
    axes[1].set_title("Predicted score map")
    axes[2].imshow(resized)
    axes[2].imshow(mask, cmap="Reds", alpha=0.45)
    axes[2].set_title("Predicted regions (red)")
    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(OUTPUT_PATH, dpi=150)
    plt.close(fig)

    print("Device:", device)
    print("Input:", image_path)
    print("Predicted positive-pixel fraction:", float(mask.mean()))
    print("Visualization saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
