
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier


FEATURE_NAMES = [
    "width",
    "height",
    "brightness",
    "contrast",
    "blur_score",
    "ocr_confidence",
    "name_found",
    "dob_found",
    "document_id_found",
]


def _convert_features(features):
    """Convert feature dictionaries or numerical rows into numeric rows."""

    if not features:
        raise ValueError("Features cannot be empty.")

    if isinstance(features[0], dict):
        rows = []

        for index, item in enumerate(features):
            missing = [
                name for name in FEATURE_NAMES
                if name not in item
            ]

            if missing:
                raise ValueError(
                    f"Example {index} is missing features: "
                    f"{', '.join(missing)}"
                )

            rows.append([
                float(item[name]) for name in FEATURE_NAMES
            ])

        return rows

    rows = []

    for index, row in enumerate(features):
        if len(row) != len(FEATURE_NAMES):
            raise ValueError(
                f"Example {index} must contain "
                f"{len(FEATURE_NAMES)} numerical features."
            )

        rows.append([float(value) for value in row])

    return rows


def train_screening_model(features, labels):
    """
    Train a Random Forest classifier on labelled demo examples.

    Synthetic training data is for demonstrating the ML workflow only.
    It does not establish real-world document fraud detection ability.
    """

    if len(features) != len(labels):
        raise ValueError(
            "Features and labels must have equal lengths."
        )

    if len(features) < 2:
        raise ValueError(
            "Provide at least two training examples."
        )

    if len(set(labels)) < 2:
        raise ValueError(
            "Training data must contain at least two classes."
        )

    numerical_rows = _convert_features(features)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
    )

    model.fit(numerical_rows, labels)

    return model


def save_model(
    model,
    file_path="models/screening_model.joblib",
):
    """Save the trained model to a file."""

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, path)

    return path


def load_model(
    file_path="models/screening_model.joblib",
):
    """Load a previously saved model."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Model not found at '{path}'. "
            "Train and save the model first."
        )

    return joblib.load(path)


def predict_screening(model, features):
    """
    Predict a demo class from one feature dictionary.

    The result is a demonstration classification, not proof of
    document authenticity or fraud.
    """

    if not isinstance(features, dict):
        raise ValueError(
            "Prediction features must be a dictionary."
        )

    missing = [
        name for name in FEATURE_NAMES
        if name not in features
    ]

    if missing:
        raise ValueError(
            f"Missing features: {', '.join(missing)}"
        )

    try:
        row = [[
            float(features[name]) for name in FEATURE_NAMES
        ]]
    except (TypeError, ValueError) as error:
        raise ValueError(
            "All feature values must be numerical."
        ) from error

    prediction = model.predict(row)[0]
    probabilities = model.predict_proba(row)[0]

    class_probabilities = {
        str(label): round(float(probability), 4)
        for label, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    return {
        "demo_prediction": str(prediction),
        "class_probabilities": class_probabilities,
        "warning": (
            "Synthetic-demo model only. This result does not "
            "establish whether a document is genuine or fraudulent."
        ),
    }
