"""Text of a PDF, read in a process of its own."""

import subprocess
import sys

from rag_benchmark_lab.pdf_limits import PdfLimits, PdfWorkerExit


class PdfText:
    """A PDF can be made so that its reader never ends or takes all memory.
    The reader runs apart from the service, so that it can be stopped."""

    def __init__(self, limits: PdfLimits | None = None) -> None:
        self.limits = limits or PdfLimits()

    def read(self, filename: str, content: bytes) -> str:
        try:
            done = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "rag_benchmark_lab.pdf_worker",
                    self.limits.model_dump_json(),
                ],
                input=content,
                capture_output=True,
                timeout=self.limits.seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise ValueError(
                f"'{filename}' takes longer than {self.limits.seconds} s to read"
            ) from error
        if done.returncode == PdfWorkerExit.REFUSED:
            raise ValueError(f"'{filename}' {done.stderr.decode()}")
        if done.returncode != 0:
            raise ValueError(f"'{filename}' could not be read as a PDF")
        return done.stdout.decode()
