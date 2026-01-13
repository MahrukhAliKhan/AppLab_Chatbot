import re
from io import BytesIO
from typing import List

import pdfplumber


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract text from a PDF file provided as raw bytes.
    """
    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        pages_text = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages_text)


def normalize_whitespace(text: str) -> str:
    """
    Collapse multiple whitespace characters to single spaces.
    """
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks of roughly `chunk_size` words to
    improve retrieval granularity.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start = end - overlap  # create overlap for better context recall
    return chunks
