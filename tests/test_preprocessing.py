
from io import BytesIO

import numpy as np
from PIL import Image

from src.preprocessing import preprocess_image


def test_preprocessing_returns_expected_values():
    pixels = np.full((300, 400, 3), 255, dtype=np.uint8)
    image = Image.fromarray(pixels)

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    original, enhanced, quality = preprocess_image(buffer)

    assert original.size == (400, 300)
    assert enhanced.shape == (300, 400)
    assert quality["width"] == 400
    assert quality["height"] == 300
    assert 0 <= quality["brightness"] <= 255
