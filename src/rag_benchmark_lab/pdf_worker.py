"""The process that reads one PDF: stdin to stdout."""

import io
import resource
import sys

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from rag_benchmark_lab.pdf_limits import PdfLimits, PdfWorkerExit


class PdfWorker:
    def __init__(self, limits: PdfLimits) -> None:
        self._limits = limits

    def run(self) -> int:
        memory = self._limits.memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        try:
            text = self.text(sys.stdin.buffer.read())
        except ValueError as error:
            sys.stderr.write(str(error))
            return PdfWorkerExit.REFUSED
        except (PyPdfError, MemoryError, RecursionError):
            return PdfWorkerExit.UNREADABLE
        sys.stdout.buffer.write(text.encode("utf-8", "replace"))
        return PdfWorkerExit.DONE

    def text(self, content: bytes) -> str:
        reader = PdfReader(io.BytesIO(content))
        if len(reader.pages) > self._limits.pages:
            raise ValueError(f"has more than {self._limits.pages} pages")
        pages: list[str] = []
        left = self._limits.characters
        for page in reader.pages:
            pages.append(page.extract_text() or "")
            left -= len(pages[-1])
            if left < 0:
                raise ValueError(
                    f"has more than {self._limits.characters} characters of text"
                )
        return "\n\n".join(pages)


if __name__ == "__main__":
    sys.exit(PdfWorker(PdfLimits.model_validate_json(sys.argv[1])).run())
