
"""
Evaluate and train the demonstration screening model.

CAUTION:
The dataset is synthetic. Metrics measure performance on these
artificial examples, not real-world document fraud detection.
"""

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.screening_model import (
    FEATURE_NAMES,
    train_screening_model,
    save_model,
)


def generate_demo_dataset(samples_per_class=300, seed=42):
    """Create artificial examples for demonstrating model evaluation."""
    import numpy as np

    rng = np.random.default_rng(seed)
    features = []
    labels = []

    # Artificial examples with generally stronger image/OCR signals.
    for _ in range(samples_per_class):
        features.append({
            "width": int(rng.integers(700, 1601)),
            "height": int(rng.integers(500, 1201)),
            "brightness": float(rng.uniform(80, 190)),
            "contrast": float(rng.uniform(25, 85)),
            "blur_score": float(rng.uniform(80, 500)),
            "ocr_confidence": float(rng.uniform(0.70, 1.00)),
            "name_found": 1,
            "dob_found": 1,
            "document_id_found": 1,
        })
        labels.append("demo_clear")

    # Artificial examples with generally weaker image/OCR signals.
    for _ in range(samples_per_class):
        features.append({
            "width": int(rng.integers(200, 1001)),
            "height": int(rng.integers(150, 801)),
            "brightness": float(rng.uniform(10, 100)),
            "contrast": float(rng.uniform(2, 40)),
            "blur_score": float(rng.uniform(0, 100)),
            "ocr_confidence": float(rng.uniform(0.00, 0.55)),
            "name_found": int(rng.integers(0, 2)),
            "dob_found": int(rng.integers(0, 2)),
            "document_id_found": int(rng.integers(0, 2)),
        })
        labels.append("demo_review")

    return features, labels


def to_numeric_rows(examples):
    """Convert feature dictionaries to ordered numeric rows."""
    return [
        [float(example[name]) for name in FEATURE_NAMES]
        for example in examples
    ]


def main():
    print("Generating synthetic demonstration dataset...")
    features, labels = generate_demo_dataset()

    # Keep a separate test set for evaluation.
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    print(f"Total examples: {len(features)}")
    print(f"Training examples: {len(x_train)}")
    print(f"Testing examples: {len(x_test)}")
    print(f"Features per example: {len(FEATURE_NAMES)}")

    # Train only on the training split.
    evaluation_model = train_screening_model(x_train, y_train)

    # Evaluate on examples excluded from training.
    predictions = evaluation_model.predict(to_numeric_rows(x_test))

    accuracy = accuracy_score(y_test, predictions)

    print("\n=== HELD-OUT TEST RESULTS ===")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=["demo_clear", "demo_review"],
        zero_division=0,
    ))

    print("Confusion matrix (rows=actual, columns=predicted):")
    print("Class order: demo_clear, demo_review")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=["demo_clear", "demo_review"],
    ))

    # Retrain on all available synthetic examples for the saved demo model.
    print("\nTraining final demonstration model on all examples...")
    final_model = train_screening_model(features, labels)

    model_path = save_model(
        final_model,
        "models/screening_model.joblib",
    )

    print(f"Saved model to: {model_path}")
    print(
        "\nLIMITATION: These metrics describe synthetic examples only. "
        "They do not measure real-world fraud detection accuracy."
    )


if __name__ == "__main__":
    main()
