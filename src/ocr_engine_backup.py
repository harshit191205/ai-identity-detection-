
import pytesseract
from pytesseract import Output

pytesseract.pytesseract.tesseract_cmd = (
    r"D:\Mini Project\project\tesseract\tesseract.exe"
)



def extract_text(image):
    data = pytesseract.image_to_data(
        image,
        output_type=Output.DICT,
        config="--psm 6"
    )

    words = []
    confidence_values = []

    for word, confidence in zip(
        data["text"], data["conf"]
    ):
        word = word.strip()

        try:
            confidence = float(confidence)
        except (ValueError, TypeError):
            confidence = -1

        if word:
            words.append(word)

        if word and confidence >= 0:
            confidence_values.append(confidence)

    average_confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values else 0
    )

    return {
        "text": " ".join(words),
        "confidence": round(average_confidence, 2)
    }
    