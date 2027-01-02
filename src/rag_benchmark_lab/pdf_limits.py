"""What one PDF may cost."""

from enum import IntEnum

from pydantic import BaseModel


class PdfLimits(BaseModel):
    pages: int = 1000
    characters: int = 5_000_000
    seconds: int = 30
    memory_mb: int = 1024


class PdfWorkerExit(IntEnum):
    DONE = 0
    UNREADABLE = 3
    REFUSED = 4
