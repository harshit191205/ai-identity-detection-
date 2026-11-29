
import pytest

from src.screening_model import (
    FEATURE_NAMES,
    train_screening_model,
    predict_screening,
)


def make_features(width, height, brightness, contrast, blur,
                  confidence, name, dob, document_id):
    values = [
        width, height, brightness, contrast, blur,
        confidence, name, dob, document_id,
    ]
    return dict(zip(FEATURE_NAMES, values))


def test_model_trains_and_predicts():
    training_features = [
        make_features(800, 600, 125, 45, 120, 0.90, 1, 1, 1),
        make_features(900, 700, 130, 40, 100, 0.85, 1, 1, 1),
        make_features(300, 200, 20, 5, 2, 0.10, 0, 0, 0),
        make_features(250, 150, 15, 3, 1, 0.05, 0, 0, 0),
    ]

    # These labels are synthetic teaching labels, not real fraud labels.
    labels = ["demo_clear", "demo_clear", "demo_review", "demo_review"]

    model = train_screening_model(training_features, labels)

    result = predict_screening(model, training_features[0])

    assert result["demo_prediction"] in labels
    assert "class_probabilities" in result
    assert "warning" in result


def test_model_rejects_missing_features():
    training_features = [
        [800, 600, 125, 45, 120, 0.90, 1, 1, 1],
        [300, 200, 20, 5, 2, 0.10, 0, 0, 0],
    ]

    model = train_screening_model(
        training_features,
        ["demo_clear", "demo_review"],
    )

    with pytest.raises(ValueError, match="Missing features"):
        predict_screening(model, {"width": 800})
