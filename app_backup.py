
import streamlit as st

from src.preprocessing import preprocess_image
from src.ocr_engine import extract_text
from src.field_validation import (
    extract_labeled_fields,
    validate_fields,
)
from src.feature_extraction import extract_features
from src.screening_model import (
    load_model,
    predict_screening,
)


st.set_page_config(
    page_title="AI Document Screening",
    page_icon="🔎",
    layout="wide",
)

st.title("AI-Based Fake Identity & Document Screening System")
st.caption(
    "Educational prototype — use fictional or authorized demo documents only."
)

st.warning(
    "This prototype cannot establish document authenticity. "
    "A mismatch or model prediction is not proof of fraud."
)

st.subheader("1. Upload a demo document")
uploaded_file = st.file_uploader(
    "Upload a document image",
    type=["png", "jpg", "jpeg"],
)

st.subheader("2. Enter the expected demo fields")
col1, col2, col3 = st.columns(3)

with col1:
    entered_name = st.text_input("Name", value="Asha Demo")

with col2:
    entered_dob = st.text_input(
        "Date of birth",
        value="12/04/2002",
        help="For example: 12/04/2002",
    )

with col3:
    entered_id = st.text_input(
        "Sample document ID",
        value="DEMO-12345",
    )

if st.button("Screen demo document", type="primary"):
    if uploaded_file is None:
        st.error("Please upload an image first.")
    else:
        try:
            with st.spinner("Processing demo document..."):
                original, enhanced, quality = preprocess_image(
                    uploaded_file
                )

                ocr_result = extract_text(enhanced)
                ocr_text = ocr_result["text"]

                extracted_fields = extract_labeled_fields(
                    ocr_text
                )

                validation = validate_fields(
                    ocr_text,
                    entered_name,
                    entered_dob,
                    entered_id,
                )

                features = extract_features(
                    quality,
                    ocr_result,
                    extracted_fields,
                )

                model = load_model()
                prediction = predict_screening(
                    model,
                    features,
                )

            st.subheader("3. Document image")
            image_col1, image_col2 = st.columns(2)

            with image_col1:
                st.image(
                    original,
                    caption="Uploaded image",
                    use_container_width=True,
                )

            with image_col2:
                st.image(
                    enhanced,
                    caption="Preprocessed grayscale image",
                    clamp=True,
                    use_container_width=True,
                )

            st.subheader("4. Image quality")
            st.json(quality)

            st.subheader("5. OCR output")
            st.write(
                f"OCR confidence: {ocr_result['confidence']:.2f}%"
            )
            st.text_area(
                "Extracted text",
                value=ocr_text,
                height=160,
            )

            st.subheader("6. Field validation")
            for field, result in validation.items():
                st.write(
                    f"**{field.replace('_', ' ').title()}** — "
                    f"{result['status']}"
                )
                st.caption(
                    f"Extracted: {result['extracted'] or 'Not extracted'}"
                )

            st.subheader("7. Extracted model features")
            st.json(features)

            st.subheader("8. Demonstration model output")
            st.write(
                "Demo prediction:",
                prediction["demo_prediction"],
            )
            st.json(prediction["class_probabilities"])
            st.warning(prediction["warning"])

            st.subheader("9. Screening summary")
            statuses = [
                result["status"]
                for result in validation.values()
            ]

            if all(status == "MATCH" for status in statuses):
                st.success(
                    "All entered fields match the extracted demo fields. "
                    "This does not prove authenticity."
                )
            else:
                st.info(
                    "One or more fields require review. "
                    "OCR errors and formatting differences are possible."
                )

        except FileNotFoundError as error:
            st.error(str(error))
            st.info(
                "Run `python train_model.py` in the project terminal "
                "to create the demonstration model."
            )

        except Exception as error:
            st.error(f"Processing failed: {error}")
            st.info(
                "Check the terminal for details if the problem continues."
            )
