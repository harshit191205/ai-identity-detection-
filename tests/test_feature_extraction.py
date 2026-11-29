
from src.feature_extraction import extract_features


def test_feature_extraction_returns_expected_values():
    quality = {
        "width": 800,
        "height": 600,
        "brightness": 125.5,
        "contrast": 45.2,
        "blur_score": 120.0,
    }

    ocr_result = {
        "text": "Name: Asha Demo",
        "confidence": 85.0,
    }

    extracted_fields = {
        "name": "Asha Demo",
        "dob": None,
        "document_id": "DEMO-12345",
    }

    features = extract_features(
        quality,
        ocr_result,
        extracted_fields,
    )

    assert features["width"] == 800
    assert features["height"] == 600
    assert features["ocr_confidence"] == 0.85
    assert features["name_found"] == 1
    assert features["dob_found"] == 0
    assert features["document_id_found"] == 1


def test_empty_inputs_use_safe_defaults():
    features = extract_features({}, {})

    assert features["width"] == 0
    assert features["ocr_confidence"] == 0.0
    assert features["name_found"] == 0
