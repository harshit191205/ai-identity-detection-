
def extract_features(quality, ocr_result, extracted_fields=None):
    """
    Convert image quality and OCR information into model features.

    quality: dictionary returned by preprocess_image()
    ocr_result: dictionary returned by extract_text()
    extracted_fields: optional dictionary returned by
                      extract_labeled_fields()
    """

    extracted_fields = extracted_fields or {}

    # Convert OCR confidence from 0-100 to 0-1.
    ocr_confidence = float(ocr_result.get("confidence", 0))
    ocr_confidence = max(0.0, min(100.0, ocr_confidence)) / 100.0

    # Check whether labelled fields were extracted.
    name_found = int(bool(extracted_fields.get("name")))
    dob_found = int(bool(extracted_fields.get("dob")))
    document_id_found = int(bool(extracted_fields.get("document_id")))

    features = {
        "width": int(quality.get("width", 0)),
        "height": int(quality.get("height", 0)),
        "brightness": float(quality.get("brightness", 0)),
        "contrast": float(quality.get("contrast", 0)),
        "blur_score": float(quality.get("blur_score", 0)),
        "ocr_confidence": ocr_confidence,
        "name_found": name_found,
        "dob_found": dob_found,
        "document_id_found": document_id_found,
    }

    return features
