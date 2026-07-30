"""PDF processing, OCR, and extraction service."""
import os
import uuid
import fitz  # PyMuPDF
import pdfplumber
import pytesseract
from PIL import Image
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import structlog
from app.config import get_settings

settings = get_settings()
logger = structlog.get_logger()


@dataclass
class ExtractedPage:
    page_number: int
    text: str
    tables: List[List[List[str]]]
    images: List[Dict[str, Any]]
    has_ocr: bool
    bbox: Optional[Dict[str, float]] = None


@dataclass
class ExtractedDocument:
    pages: List[ExtractedPage]
    metadata: Dict[str, Any]
    total_pages: int
    title: Optional[str] = None
    author: Optional[str] = None


class PDFProcessor:
    """Advanced PDF processor with OCR support."""

    def __init__(self):
        self.ocr_enabled = os.path.exists(settings.TESSERACT_CMD)
        if self.ocr_enabled:
            pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

    async def process_pdf(self, file_path: str) -> ExtractedDocument:
        """Extract all content from PDF including text, tables, and images."""
        logger.info("Processing PDF", file_path=file_path)

        doc = fitz.open(file_path)
        pages = []

        with pdfplumber.open(file_path) as plumber_doc:
            for page_idx in range(len(doc)):
                fitz_page = doc[page_idx]
                plumber_page = plumber_doc.pages[page_idx] if page_idx < len(plumber_doc.pages) else None

                page = await self._process_page(fitz_page, plumber_page, page_idx + 1)
                pages.append(page)

        doc.close()

        return ExtractedDocument(
            pages=pages,
            metadata={
                "filename": os.path.basename(file_path),
                "total_pages": len(pages),
            },
            total_pages=len(pages),
            title=doc.metadata.get("title"),
            author=doc.metadata.get("author")
        )

    async def _process_page(self, fitz_page, plumber_page, page_number: int) -> ExtractedPage:
        """Process a single page."""
        # Extract text
        text = fitz_page.get_text()
        has_ocr = False

        # If little text, try OCR
        if len(text.strip()) < 100 and self.ocr_enabled:
            pix = fitz_page.get_pixmap(matrix=fitz.Matrix(2, 2))
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = pytesseract.image_to_string(img)
            has_ocr = True
            img.close()

        # Extract tables using pdfplumber
        tables = []
        if plumber_page:
            try:
                tables = plumber_page.extract_tables() or []
            except Exception:
                pass

        # Extract images
        images = []
        image_list = fitz_page.get_images()
        for img_idx, img in enumerate(image_list):
            xref = img[0]
            base_image = fitz_page.parent.extract_image(xref)
            images.append({
                "index": img_idx,
                "width": base_image["width"],
                "height": base_image["height"],
                "ext": base_image["ext"],
                "size": len(base_image["image"])
            })

        return ExtractedPage(
            page_number=page_number,
            text=text,
            tables=tables,
            images=images,
            has_ocr=has_ocr,
            bbox={"x0": 0, "y0": 0, "x1": fitz_page.rect.width, "y1": fitz_page.rect.height}
        )

    def get_page_image(self, file_path: str, page_number: int, zoom: float = 2.0) -> bytes:
        """Render a page as PNG image."""
        doc = fitz.open(file_path)
        page = doc[page_number - 1]
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        img_bytes = pix.tobytes("png")
        doc.close()
        return img_bytes


pdf_processor = PDFProcessor()
