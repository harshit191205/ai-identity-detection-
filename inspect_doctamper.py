
import lmdb
import cv2
import numpy as np
from pathlib import Path

DATASET_ROOT = Path(r"D:\Mini Project\dataset")

FOLDERS = [
    "DocTamperV1-TrainingSet",
    "DocTamperV1-TestingSet",
    "DocTamperV1-FCD",
    "DocTamperV1-SCD",
]

for folder in FOLDERS:
    db_path = DATASET_ROOT / folder

    print("\n" + "=" * 60)
    print("DATASET:", folder)
    print("=" * 60)

    try:
        env = lmdb.open(
            str(db_path),
            readonly=True,
            lock=False,
            readahead=False,
            max_readers=1
        )

        image_keys = []
        label_keys = []

        with env.begin() as txn:
            cursor = txn.cursor()

            for key, value in cursor:
                key_text = key.decode("utf-8", errors="ignore")

                if key_text.startswith("image-"):
                    image_keys.append(key)

                elif key_text.startswith("label-"):
                    label_keys.append(key)

            print("Total image records:", len(image_keys))
            print("Total label records:", len(label_keys))

            for key in image_keys[:3]:
                image_bytes = txn.get(key)

                image_array = np.frombuffer(
                    image_bytes, dtype=np.uint8
                )

                image = cv2.imdecode(
                    image_array, cv2.IMREAD_COLOR
                )

                print(
                    "Image:",
                    key.decode(),
                    "Shape:",
                    image.shape if image is not None else None
                )

            for key in label_keys[:3]:
                mask_bytes = txn.get(key)

                mask_array = np.frombuffer(
                    mask_bytes, dtype=np.uint8
                )

                mask = cv2.imdecode(
                    mask_array, cv2.IMREAD_GRAYSCALE
                )

                if mask is not None:
                    values, counts = np.unique(
                        mask, return_counts=True
                    )

                    print(
                        "Mask:",
                        key.decode(),
                        "Shape:",
                        mask.shape,
                        "Values:",
                        list(zip(
                            values[:20].tolist(),
                            counts[:20].tolist()
                        ))
                    )

        env.close()

    except Exception as error:
        print("ERROR:", error)

print("\nInspection complete.")
