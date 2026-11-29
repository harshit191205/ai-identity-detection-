
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = (
    PROJECT_ROOT / "models" / "doctamper" / "doctamper_unet.pth"
)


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


_model = None
_device = None
_image_size = None


def load_doctamper_model():
    global _model, _device, _image_size

    if _model is not None:
        return _model, _device, _image_size

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"DocTamper model not found: {MODEL_PATH}"
        )

    _device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    try:
        checkpoint = torch.load(
            MODEL_PATH,
            map_location=_device,
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(MODEL_PATH, map_location=_device)

    _image_size = int(checkpoint["image_size"])
    _model = SmallUNet().to(_device)
    _model.load_state_dict(checkpoint["model_state_dict"])
    _model.eval()

    return _model, _device, _image_size


def predict_tampering(image):
    """
    Predict a pixel-level score map for a PIL image.
    Returns the resized RGB image and a float score map in [0, 1].
    """
    model, device, image_size = load_doctamper_model()

    original = image.convert("RGB")
    resized = original.resize(
        (image_size, image_size),
        Image.Resampling.BILINEAR,
    )

    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(
        array.transpose(2, 0, 1)
    ).unsqueeze(0).to(device)

    with torch.no_grad():
        scores = torch.sigmoid(model(tensor))[0, 0]
        score_map = scores.cpu().numpy()

    return resized, score_map, str(device)
