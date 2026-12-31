from pathlib import Path
import os
import shutil
import re

import cv2
import numpy as np
import pytesseract

from PIL import Image, ImageOps, ImageEnhance, ImageFilter
from pytesseract import Output
from pypdf import PdfReader
from pdf2image import convert_from_path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def _configure_tesseract():
    configured = os.getenv("TESSERACT_CMD")

    candidates = [
        configured,
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        shutil.which("tesseract"),
    ]

    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = str(candidate)
            return str(candidate)

    return None


def _find_poppler_path():
    configured = os.getenv("POPPLER_PATH")

    candidates = [
        configured,
        r"C:\Users\Shaik Nabida\Downloads\Release-26.09.0-0\poppler-26.09.0\Library\bin",
    ]

    for candidate in candidates:
        if candidate and Path(candidate).is_dir():
            return str(candidate)

    return None


TESSERACT_PATH = _configure_tesseract()
POPPLER_PATH = _find_poppler_path()


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):
    """
    Prepare an image for OCR without aggressive thresholding.
    """

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # Improve contrast while preserving details.
    image = ImageEnhance.Contrast(image).enhance(1.4)

    # Improve sharpness.
    image = ImageEnhance.Sharpness(image).enhance(1.5)

    return image


# --------------------------------------------------
# OCR QUALITY SCORING
# --------------------------------------------------

def _run_ocr_candidate(image, psm):
    """
    Run OCR and calculate a quality score using
    word confidence and extracted text characteristics.
    """

    config = f"--oem 3 --psm {psm}"

    data = pytesseract.image_to_data(
        image,
        lang="eng",
        config=config,
        output_type=Output.DICT
    )

    grouped_lines = {}
    confidences = []

    for i, word in enumerate(data["text"]):

        word = word.strip()

        if not word:
            continue

        try:
            confidence = float(data["conf"][i])
        except (ValueError, TypeError):
            continue

        if confidence < 0:
            continue

        confidences.append(confidence)

        line_key = (
            data["block_num"][i],
            data["par_num"][i],
            data["line_num"][i]
        )

        grouped_lines.setdefault(line_key, []).append(word)

    extracted_text = "\n".join(
        " ".join(words)
        for words in grouped_lines.values()
    ).strip()

    if not extracted_text:
        return "", 0

    average_confidence = (
        sum(confidences) / len(confidences)
        if confidences else 0
    )

    words = extracted_text.split()

    alphabetic_count = sum(
        character.isalpha()
        for character in extracted_text
    )

    total_characters = max(len(extracted_text), 1)

    alphabetic_ratio = alphabetic_count / total_characters

    # Confidence is the main factor.
    # Text coverage and readable character ratio are secondary.
    score = (
        average_confidence * 0.75
        + min(len(words) / 20, 1) * 15
        + alphabetic_ratio * 10
    )

    return extracted_text, score


# --------------------------------------------------
# MULTI-METHOD OCR
# --------------------------------------------------

def _ocr_image(image):
    """
    Extract text using multiple OCR configurations
    and select the highest-scoring result.
    """

    if not TESSERACT_PATH and not shutil.which("tesseract"):
        raise RuntimeError(
            "Tesseract OCR was not found. "
            "Install Tesseract or configure TESSERACT_CMD."
        )

    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # Upscale moderately to improve small text recognition.
    if max(image.size) < 2200:
        image = image.resize(
            (image.width * 2, image.height * 2),
            Image.Resampling.LANCZOS
        )

    gray = ImageOps.grayscale(image)

    enhanced = preprocess_image(image)

    sharpened = ImageEnhance.Sharpness(gray).enhance(2.0)

    candidates = [
        ("grayscale", gray, 11),
        ("grayscale", gray, 6),
        ("enhanced", enhanced, 3),
        ("sharpened", sharpened, 11),
    ]

    best_text = ""
    best_score = -1

    for method, candidate, psm in candidates:

        try:
            text, score = _run_ocr_candidate(
                candidate,
                psm
            )

            print(
                f"OCR method={method}, "
                f"PSM={psm}, "
                f"characters={len(text)}, "
                f"score={score:.2f}"
            )

            if score > best_score and text.strip():
                best_text = text
                best_score = score

        except Exception as exc:
            print(
                f"OCR candidate failed: "
                f"{method}, PSM {psm}: {exc}"
            )

    return best_text.strip()


# --------------------------------------------------
# DOCUMENT EXTRACTION
# --------------------------------------------------

def extract_pages(file_path):

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Document not found: {path}"
        )

    extension = path.suffix.lower()
    source = path.name

    extracted_pages = []

    # TEXT FILE
    if extension == ".txt":

        text = path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

        extracted_pages.append({
            "content": text,
            "source": source,
            "page": None
        })

    # IMAGE FILE
    elif extension in {".png", ".jpg", ".jpeg"}:

        with Image.open(path) as image:

            text = _ocr_image(image.copy())

        extracted_pages.append({
            "content": text,
            "source": source,
            "page": None
        })

    # PDF FILE
    elif extension == ".pdf":

        reader = PdfReader(str(path))

        for page_number, page in enumerate(
            reader.pages,
            start=1
        ):

            page_text = (
                page.extract_text() or ""
            ).strip()

            # Use OCR for scanned or nearly empty pages.
            if len(page_text) < 30:

                try:

                    images = convert_from_path(
                        str(path),
                        first_page=page_number,
                        last_page=page_number,
                        poppler_path=POPPLER_PATH
                    )

                    if images:
                        page_text = _ocr_image(images[0])

                except Exception as exc:

                    raise RuntimeError(
                        f"OCR failed on PDF page {page_number} "
                        f"of {source}. "
                        f"Check Poppler and Tesseract. "
                        f"Details: {exc}"
                    ) from exc

            extracted_pages.append({
                "content": page_text,
                "source": source,
                "page": page_number
            })

    else:

        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    return extracted_pages


# --------------------------------------------------
# SIMPLE TEXT EXTRACTION
# --------------------------------------------------

def extract_text(file_path):

    pages = extract_pages(file_path)

    return "\n".join(
        page["content"]
        for page in pages
    )