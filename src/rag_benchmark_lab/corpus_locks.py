"""One lock for each collection of a corpus."""

from threading import Lock


class CorpusLocks:
    """The questions of a gate come together: only one of them loads the text."""

    def __init__(self) -> None:
        self._guard = Lock()
        self._locks: dict[str, Lock] = {}

    def of(self, collection_name: str) -> Lock:
        with self._guard:
            return self._locks.setdefault(collection_name, Lock())
