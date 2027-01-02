"""Old chunks go; chunks in use stay. With a real Chroma in memory."""

import hashlib
from datetime import timedelta

import chromadb
import pytest

from rag_benchmark_lab.chunk_cache import ChunkCache
from rag_benchmark_lab.pipeline import RAGPipeline


class TestChunkCache:
    @pytest.fixture
    def client(self):
        client = chromadb.EphemeralClient()
        for one in client.list_collections():
            client.delete_collection(name=one.name)
        return client

    @staticmethod
    def add(client, text: str, days_ago: int | None = 0):
        used = ChunkCache.today() - timedelta(days=days_ago or 0)
        return client.create_collection(
            RAGPipeline.collection_for(text, 300, 30),
            metadata=None if days_ago is None else {"used_on": used.isoformat()},
        )

    @staticmethod
    def names(client) -> set[str]:
        return {one.name for one in client.list_collections()}

    def test_chunks_without_a_use_go(self, client):
        new, old = self.add(client, "new", 29), self.add(client, "old", 31)
        facts = client.create_collection("user_facts")
        assert ChunkCache(client).forget([], 30) == 1
        assert self.names(client) == {new.name, facts.name}, old.name

    def test_chunks_of_an_older_release_get_a_day_first(self, client):
        undated = self.add(client, "undated", None)
        assert ChunkCache(client).forget([], 30) == 0
        day = client.get_collection(undated.name).metadata["used_on"]
        assert day == ChunkCache.today().isoformat()

    def test_the_chunks_of_one_text(self, client):
        self.add(client, "secret")
        other = self.add(client, "other")
        sha = hashlib.sha256(b"secret").hexdigest()
        assert ChunkCache(client).forget([sha], None) == 1
        assert self.names(client) == {other.name}

    def test_a_use_writes_the_day(self, client):
        used = self.add(client, "used", 5)
        ChunkCache.touch(used)
        again = client.get_collection(used.name)
        assert again.metadata["used_on"] == ChunkCache.today().isoformat()
