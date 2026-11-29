
import cv2
import numpy as np
from PIL import Image, ImageOps


def preprocess_image(uploaded_file):
    """
    Read an uploaded image, correct its orientation,
    convert it to grayscale, and calculate quality features.
    """

    image = Image.open(uploaded_file).convert("RGB")
    image = ImageOps.exif_transpose(image)
    image.thumbnail((1600, 1600))

    rgb_image = np.array(image)

    gray_image = cv2.cvtColor(
        rgb_image,
        cv2.COLOR_RGB2GRAY,
    )

    quality = {
        "width": image.width,
        "height": image.height,
        "brightness": round(
            float(np.mean(gray_image)), 2
        ),
        "contrast": round(
            float(np.std(gray_image)), 2
        ),
        "blur_score": round(
            float(
                cv2.Laplacian(
                    gray_image,
                    cv2.CV_64F,
                ).var()
            ),
            2,
        ),
    }

    enhanced_image = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    ).apply(gray_image)

    return image, enhanced_image, quality
