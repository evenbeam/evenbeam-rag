"""The limits of one PDF."""

import io

import pytest
from pypdf import PdfWriter

from rag_benchmark_lab.pdf_limits import PdfLimits
from rag_benchmark_lab.pdf_text import PdfText


class TestPdfText:
    @staticmethod
    def pdf(pages: int) -> bytes:
        writer = PdfWriter()
        for _ in range(pages):
            writer.add_blank_page(width=200, height=200)
        buffer = io.BytesIO()
        writer.write(buffer)
        return buffer.getvalue()

    def test_reads_the_pages(self):
        assert PdfText().read("a.pdf", self.pdf(2)).strip() == ""

    def test_too_many_pages(self):
        with pytest.raises(ValueError, match="'a.pdf' has more than 2 pages"):
            PdfText(PdfLimits(pages=2)).read("a.pdf", self.pdf(3))

    def test_too_much_time(self):
        with pytest.raises(ValueError, match="takes longer than 0 s"):
            PdfText(PdfLimits(seconds=0)).read("a.pdf", self.pdf(1))

    def test_too_much_memory(self):
        with pytest.raises(ValueError, match="could not be read"):
            PdfText(PdfLimits(memory_mb=1)).read("a.pdf", b"%PDF" * 8_000_000)

    @pytest.mark.parametrize("content", [b"", b"no pdf", b"%PDF-1.4\n%%EOF"])
    def test_broken_file(self, content):
        with pytest.raises(ValueError, match="could not be read|has no"):
            PdfText().read("a.pdf", content)
