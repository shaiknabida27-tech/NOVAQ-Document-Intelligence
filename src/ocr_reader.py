from PIL import Image
from src.document_loader import _ocr_image

def extract_text_from_image(image_path):
    try:
        if isinstance(image_path, Image.Image):
            return _ocr_image(image_path)
        with Image.open(image_path) as image:
            return _ocr_image(image.copy())
    except Exception as exc:
        print(f"OCR Error: {exc}")
        return ""
