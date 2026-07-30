"""Document processing and chunking service."""
import uuid
from typing import List, Dict, Any
import re
from app.config import get_settings
from app.services.pdf_processor import pdf_processor, ExtractedDocument

settings = get_settings()


class DocumentProcessor:
    """Intelligent document chunking and processing."""

    def __init__(self):
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP

    async def process_document(
        self,
        file_path: str,
        document_id: str
    ) -> List[Dict[str, Any]]:
        """Process a PDF and return chunks with metadata."""
        extracted = await pdf_processor.process_pdf(file_path)

        chunks = []
        chunk_index = 0

        for page in extracted.pages:
            page_chunks = self._chunk_page_text(page.text, page.page_number)

            for i, chunk_text in enumerate(page_chunks):
                # Get surrounding context
                surrounding = self._get_surrounding_text(
                    page.text, chunk_text, page.page_number
                )

                chunks.append({
                    "id": str(uuid.uuid4()),
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "content": chunk_text,
                    "page_number": page.page_number,
                    "section_title": self._extract_section_title(page.text, chunk_text),
                    "surrounding_text": surrounding,
                    "has_tables": len(page.tables) > 0,
                    "has_images": len(page.images) > 0,
                    "has_ocr": page.has_ocr
                })
                chunk_index += 1

            # Process tables as separate chunks
            for table in page.tables:
                table_text = self._table_to_text(table)
                if table_text:
                    chunks.append({
                        "id": str(uuid.uuid4()),
                        "document_id": document_id,
                        "chunk_index": chunk_index,
                        "content": f"Table on page {page.page_number}:
{table_text}",
                        "page_number": page.page_number,
                        "section_title": "Table",
                        "surrounding_text": "",
                        "is_table": True,
                        "has_tables": True,
                        "has_images": False,
                        "has_ocr": page.has_ocr
                    })
                    chunk_index += 1

        return chunks

    def _chunk_page_text(self, text: str, page_number: int) -> List[str]:
        """Split page text into overlapping chunks."""
        # Clean text
        text = re.sub(r'\s+', ' ', text).strip()

        if len(text) <= self.chunk_size:
            return [text] if text else []

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at sentence or paragraph
            if end < len(text):
                # Look for sentence boundary
                sentence_end = text.rfind('. ', start, end)
                if sentence_end > start + self.chunk_size // 2:
                    end = sentence_end + 1
                else:
                    # Look for word boundary
                    word_end = text.rfind(' ', start, end)
                    if word_end > start:
                        end = word_end

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end - self.chunk_overlap
            if start <= 0:
                start = end

        return chunks

    def _get_surrounding_text(
        self,
        full_text: str,
        chunk_text: str,
        page_number: int
    ) -> str:
        """Get text surrounding a chunk for context."""
        idx = full_text.find(chunk_text)
        if idx == -1:
            return ""

        start = max(0, idx - 200)
        end = min(len(full_text), idx + len(chunk_text) + 200)

        return full_text[start:end].strip()

    def _extract_section_title(self, page_text: str, chunk_text: str) -> str:
        """Try to extract section title from page text."""
        lines = page_text.split('
')
        for line in lines[:10]:  # Check first 10 lines
            line = line.strip()
            if line and len(line) < 100 and not line.startswith('Page'):
                # Likely a title/heading
                if line.isupper() or line.endswith(':') or (len(line) < 50 and line[0].isupper()):
                    return line
        return ""

    def _table_to_text(self, table: List[List[str]]) -> str:
        """Convert table to readable text."""
        if not table or not table[0]:
            return ""

        lines = []
        for row in table:
            line = ' | '.join([str(cell or '') for cell in row])
            if line.strip():
                lines.append(line)

        return '
'.join(lines)


document_processor = DocumentProcessor()
