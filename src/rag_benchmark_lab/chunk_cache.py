"""The chunks of documents that Chroma keeps between two requests."""

from datetime import UTC, date, datetime, timedelta
from typing import Any, ClassVar


class ChunkCache:
    """Chunks are a copy: the next question about the text makes them again.
    A collection has the day of its last use, so old ones can go."""

    PREFIX: ClassVar[str] = "kb_"
    USED: ClassVar[str] = "used_on"
    PAGE: ClassVar[int] = 200

    def __init__(self, client: Any) -> None:
        self._client = client

    @staticmethod
    def today() -> date:
        return datetime.now(UTC).date()

    @classmethod
    def name_of(cls, text_sha256: str) -> str:
        """The first part of the names of the collections of one text."""
        return f"{cls.PREFIX}{text_sha256[:16]}_"

    @classmethod
    def touch(cls, collection: Any) -> None:
        """Write today on the collection, one time each day."""
        today = cls.today().isoformat()
        known = collection.metadata or {}
        if known.get(cls.USED) != today:
            collection.modify(metadata={**known, cls.USED: today})

    def forget(self, texts: list[str], unused_days: int | None) -> int:
        """Delete the chunks of ``texts`` (sha256) and of every text that
        nobody used for ``unused_days``. The number of deleted collections."""
        names = tuple(self.name_of(text) for text in texts)
        gone = []
        for collection in self._all():
            if collection.name.startswith(names) or self._old(collection, unused_days):
                gone.append(collection.name)
        for name in gone:
            self._client.delete_collection(name=name)
        return len(gone)

    def _all(self) -> list[Any]:
        found: list[Any] = []
        while page := self._client.list_collections(limit=self.PAGE, offset=len(found)):
            found += page
        return [one for one in found if one.name.startswith(self.PREFIX)]

    def _old(self, collection: Any, unused_days: int | None) -> bool:
        if unused_days is None:
            return False
        used = (collection.metadata or {}).get(self.USED)
        if used is None:
            # Chunks of an older release: their time starts now.
            self.touch(collection)
            return False
        return date.fromisoformat(used) < self.today() - timedelta(days=unused_days)
