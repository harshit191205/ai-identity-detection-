
def assess_document(validation, quality, ocr_confidence, tamper_fraction=None):
    """
    Produce a conservative document-review recommendation.

    This is a rule-based triage system, not a validated fake-document
    classifier. A review flag is not proof of fraud.
    """
    findings = []
    review_required = False

    # 1. Check fields against the values entered by the user.
    for field, result in validation.items():
        status = str(result.get("status", "")).upper()
        label = field.replace("_", " ").title()

        if status == "REVIEW MISMATCH":
            findings.append(
                f"{label}: entered value differs from extracted value."
            )
            review_required = True

        elif status == "NOT EXTRACTED":
            findings.append(
                f"{label}: could not be reliably extracted."
            )
            review_required = True

        elif status == "NOT PROVIDED":
            findings.append(
                f"{label}: no comparison value was provided."
            )

    # 2. Check whether OCR quality may limit reliable comparison.
    try:
        confidence = float(ocr_confidence)
        if confidence < 50:
            findings.append(
                "Low OCR confidence: field comparisons may be unreliable."
            )
            review_required = True
    except (TypeError, ValueError):
        findings.append("OCR confidence is unavailable.")
        review_required = True

    # 3. Check basic image quality.
    try:
        width = int(quality.get("width", 0))
        height = int(quality.get("height", 0))

        if width < 500 or height < 300:
            findings.append(
                "Low image resolution may limit document inspection."
            )
            review_required = True
    except (TypeError, ValueError):
        findings.append("Image dimensions are unavailable.")
        review_required = True

    # 4. Report the experimental tampering model separately.
    # Its output threshold has not been calibrated, so do not use
    # the predicted pixel fraction as proof or a fraud verdict.
    if tamper_fraction is not None:
        findings.append(
            "Experimental tampering-model output is available. "
            "Review its heatmap; no validated decision threshold is set."
        )

    if not findings:
        findings.append(
            "No issues were identified by these basic checks. "
            "This does not establish document authenticity."
        )

    if review_required:
        status = "REVIEW REQUIRED"
    else:
        status = "NO BASIC CHECKS FLAGGED"

    return {
        "status": status,
        "findings": findings,
        "is_authenticity_verified": False,
    }
