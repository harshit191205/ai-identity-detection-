
import streamlit as st
import numpy as np
from PIL import Image

from src.preprocessing import preprocess_image
from src.ocr_engine import extract_text
from src.field_validation import (
    extract_labeled_fields,
    validate_fields,
)
from src.risk_assessment import assess_document
from src.doctamper_predictor import predict_tampering


st.set_page_config(
    page_title="AI Document Screening",
    page_icon="🔎",
    layout="centered",
)

st.title("AI Identity & Document Screening")
st.caption(
    "Upload a document, enter the expected name and date of birth, "
    "and check for possible inconsistencies."
)

st.warning(
    "This is an experimental screening tool, not an official "
    "identity-verification service. Results cannot prove a document "
    "is genuine or fake."
)

# Simple input section
uploaded_file = st.file_uploader(
    "Upload document image",
    type=["png", "jpg", "jpeg"],
)

col1, col2 = st.columns(2)

with col1:
    entered_name = st.text_input("Expected full name")

with col2:
    entered_dob = st.text_input(
        "Expected date of birth",
        placeholder="DD/MM/YYYY",
    )

if st.button("Check Document", type="primary", use_container_width=True):
    if uploaded_file is None:
        st.error("Please upload a document image.")
        st.stop()

    if not entered_name.strip() or not entered_dob.strip():
        st.error("Please enter both name and date of birth.")
        st.stop()

    try:
        with st.spinner("Analyzing document..."):
            uploaded_file.seek(0)
            document_image = Image.open(uploaded_file).convert("RGB")

            uploaded_file.seek(0)
            original, enhanced, quality = preprocess_image(uploaded_file)

            ocr_result = extract_text(enhanced)
            ocr_text = ocr_result["text"]

            extracted_fields = extract_labeled_fields(ocr_text)

            validation = validate_fields(
                ocr_text,
                entered_name.strip(),
                entered_dob.strip(),
                "",
            )

            # Analyze possible tampered-text regions.
            resized_image, score_map, device = predict_tampering(
                document_image
            )

            # This fraction is an experimental model output, not a
            # validated fake-document threshold.
            predicted_mask = score_map >= 0.5
            tamper_fraction = float(predicted_mask.mean()) * 100

            assessment = assess_document(
                validation=validation,
                quality=quality,
                ocr_confidence=ocr_result["confidence"],
                tamper_fraction=tamper_fraction,
            )

        st.divider()
        st.subheader("Screening Result")

        # Show the overall result from configured review checks.
        if assessment["status"] == "REVIEW REQUIRED":
            st.error("⚠️ REVIEW REQUIRED")
            st.write(
                "Some checks found inconsistencies or could not "
                "reliably analyze the document."
            )
        else:
            st.success("✓ NO BASIC CHECKS FLAGGED")
            st.write(
                "The configured checks did not flag a basic issue. "
                "This does not confirm that the document is genuine."
            )

        # Only show the most relevant findings.
        st.subheader("What we found")

        for finding in assessment["findings"]:
            st.write(f"• {finding}")

        # Compact field comparison
        st.subheader("Name and date-of-birth checks")

        for field, result in validation.items():
            if field not in ("name", "dob", "date_of_birth"):
                continue

            st.write(
                f"**{field.replace('_', ' ').title()}:** "
                f"{result['status']}"
            )

        # Show extracted text for transparency.
        with st.expander("View extracted document text"):
            st.text(ocr_text if ocr_text.strip() else "No text extracted.")
            st.write(
                f"OCR confidence: {ocr_result['confidence']:.2f}%"
            )

        # Optional visual explanation of the experimental model.
        with st.expander("View experimental tampering analysis"):
            st.caption(f"Prediction device: {device}")

            overlay = np.asarray(resized_image).copy()
            overlay[predicted_mask] = (
                0.55 * overlay[predicted_mask].astype(np.float32)
                + 0.45 * np.array([255, 0, 0], dtype=np.float32)
            ).clip(0, 255).astype(np.uint8)

            left, middle, right = st.columns(3)

            with left:
                st.image(resized_image, caption="Document")

            with middle:
                st.image(
                    score_map,
                    caption="Predicted score map",
                    clamp=True,
                )

            with right:
                st.image(overlay, caption="Predicted regions in red")

            st.caption(
                f"Pixels above the experimental threshold: "
                f"{tamper_fraction:.2f}%. This percentage is not a "
                "probability that the document is fake."
            )

        st.info(
            "For a definitive authenticity check, use the appropriate "
            "issuing authority or an authorized verification service."
        )

    except FileNotFoundError as error:
        st.error(f"Required model or file not found: {error}")

    except Exception as error:
        st.error(f"Could not analyze this document: {error}")
        st.caption(
            "Check the VS Code terminal for the full error details."
        )
