"""Errors the ingestion service raises. Callers catch these, never library exceptions.

Wrapping PyMuPDF / Tesseract errors in our own types keeps the API layer (Day 16) free of
parser details and lets you swap the PDF backend later without touching callers.
"""


class IngestionError(Exception):
    """Base class for every ingestion failure."""


class UnsupportedFileError(IngestionError):
    """The bytes are not a PDF (checked by magic bytes ``%PDF-``, not by file extension)."""


class CorruptPdfError(IngestionError):
    """The PDF cannot be opened or a page cannot be read even after repair."""


class EncryptedPdfError(IngestionError):
    """The PDF needs a password. Diligence data rooms do contain these."""


class LimitExceededError(IngestionError):
    """The file breaks a safety limit (size, page count, time). See ``IngestionLimits``."""


class OcrUnavailableError(IngestionError):
    """A page needs OCR but the Tesseract binary is missing or fails to start."""
