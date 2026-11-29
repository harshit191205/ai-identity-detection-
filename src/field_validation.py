
import re
from datetime import datetime


def normalize_text(value):
    """Normalize text for case-insensitive comparison."""
    if not value:
        return ""

    return " ".join(value.casefold().split())


def normalize_date(value):
    """Convert common date formats to YYYY-MM-DD."""
    if not value:
        return ""

    value = value.strip()

    formats = [
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y-%m-%d",
        "%d/%m/%y",
        "%d-%m-%y",
    ]

    for date_format in formats:
        try:
            parsed = datetime.strptime(value, date_format)
            return parsed.strftime("%Y-%m-%d")
        except ValueError:
            continue

    return normalize_text(value)


def clean_value(value):
    """Remove common OCR punctuation around extracted values."""
    if not value:
        return None

    value = value.strip()
    value = re.sub(r"^[^A-Za-z0-9]+", "", value)
    value = re.sub(r"[^A-Za-z0-9]+$", "", value)

    return value if value else None


def extract_labeled_fields(ocr_text):
    """
    Extract fields from OCR text.

    Supports both separate-line and combined-line formats.
    Name extraction before a DOB label is a heuristic and
    should be manually reviewed.
    """

    fields = {
        "name": None,
        "dob": None,
        "document_id": None,
    }

    if not ocr_text:
        return fields

    text = " ".join(ocr_text.split())

    # 1. Extract date of birth, even if it appears mid-line.
    date_pattern = (
        r"\b(?:DOB|D\.O\.B\.|Date\s+of\s+Birth)"
        r"\s*[:\-]?\s*"
        r"(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
        r"|\d{4}-\d{2}-\d{2})"
    )

    dob_match = re.search(
        date_pattern, text, re.IGNORECASE
    )

    if dob_match:
        fields["dob"] = dob_match.group(1).strip()

    # 2. Extract explicitly labelled names.
    name_patterns = [
        r"\bName\s*[:\-]\s*(.+?)"
        r"(?=\s+\b(?:DOB|D\.O\.B\.|Date\s+of\s+Birth)\b|$)",

        r"\bName\s+(.+?)"
        r"(?=\s+\b(?:DOB|D\.O\.B\.|Date\s+of\s+Birth)\b|$)",
    ]

    for pattern in name_patterns:
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            candidate = clean_value(match.group(1))

            if candidate:
                fields["name"] = candidate
                break

    # 3. If no Name label exists, try a cautious fallback:
    # Find capitalized name-like words before the DOB label.
    if not fields["name"] and dob_match:
        text_before_dob = text[:dob_match.start()]

        name_candidates = re.findall(
            r"\b[A-Z][a-z]{1,}"
            r"(?:\s+[A-Z][a-z]{1,}){1,3}\b",
            text_before_dob
        )

        if name_candidates:
            fields["name"] = name_candidates[-1].strip()

    # 4. Extract explicitly labelled document IDs.
    id_pattern = (
        r"\b(?:Sample\s+ID|Document\s+ID|ID\s+No\.?)"
        r"\s*[:\-]\s*([A-Za-z0-9/-]+)"
    )

    id_match = re.search(
        id_pattern, text, re.IGNORECASE
    )

    if id_match:
        fields["document_id"] = id_match.group(1).strip()

    return fields


def compare_field(extracted, entered, field_type="text"):
    """Compare extracted and entered values."""

    if not extracted:
        return "NOT EXTRACTED"

    if not entered:
        return "NOT PROVIDED"

    if field_type == "date":
        extracted_value = normalize_date(extracted)
        entered_value = normalize_date(entered)
    else:
        extracted_value = normalize_text(extracted)
        entered_value = normalize_text(entered)

    if extracted_value == entered_value:
        return "MATCH"

    return "REVIEW MISMATCH"


def validate_fields(ocr_text, entered_name, entered_dob, entered_id):
    """Extract fields and compare with user-entered values."""

    extracted = extract_labeled_fields(ocr_text)

    return {
        "name": {
            "extracted": extracted["name"],
            "entered": entered_name,
            "status": compare_field(
                extracted["name"], entered_name
            ),
        },

        "dob": {
            "extracted": extracted["dob"],
            "entered": entered_dob,
            "status": compare_field(
                extracted["dob"], entered_dob, "date"
            ),
        },

        "document_id": {
            "extracted": extracted["document_id"],
            "entered": entered_id,
            "status": compare_field(
                extracted["document_id"], entered_id
            ),
        },
    }
