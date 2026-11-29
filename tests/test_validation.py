
from src.field_validation import validate_fields


def test_matching_demo_fields():
    text = """
    DEMO DOCUMENT - NOT VALID
    Name: Asha Demo
    DOB: 12/04/2002
    Sample ID: DEMO-12345
    """

    result = validate_fields(
        text,
        "Asha Demo",
        "2002-04-12",
        "DEMO-12345",
    )

    assert result["name"]["status"] == "MATCH"
    assert result["dob"]["status"] == "MATCH"
    assert result["document_id"]["status"] == "MATCH"


def test_mismatched_name():
    text = """
    Name: Asha Demo
    DOB: 12/04/2002
    Sample ID: DEMO-12345
    """

    result = validate_fields(
        text,
        "Different Name",
        "12/04/2002",
        "DEMO-12345",
    )

    assert result["name"]["status"] == "REVIEW MISMATCH"


def test_missing_field():
    text = """
    Name: Asha Demo
    Sample ID: DEMO-12345
    """

    result = validate_fields(
        text,
        "Asha Demo",
        "12/04/2002",
        "DEMO-12345",
    )

    assert result["dob"]["status"] == "NOT EXTRACTED"
