"""Collections of the knowledge base: named by content, reused."""

import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pytest

from rag_benchmark_lab.pipeline import RAGPipeline


@pytest.fixture
def chroma():
    with (
        patch("rag_benchmark_lab.pipeline.ChromaClient") as client_cls,
        patch("rag_benchmark_lab.pipeline.OllamaClient"),
    ):
        client = client_cls.return_value
        client.get_or_create_collection.return_value = MagicMock()
        yield client


class TestCollectionName:
    def test_same_text_and_settings_same_name(self):
        assert RAGPipeline.collection_for("kb", 300, 30) == RAGPipeline.collection_for(
            "kb", 300, 30
        )

    def test_other_text_or_settings_other_name(self):
        names = {
            RAGPipeline.collection_for("kb", 300, 30),
            RAGPipeline.collection_for("kb2", 300, 30),
            RAGPipeline.collection_for("kb", 500, 30),
            RAGPipeline.collection_for("kb", 300, 0),
        }
        assert len(names) == 4


class TestReuse:
    def test_for_corpus_does_not_delete_the_collection(self, chroma):
        RAGPipeline.for_corpus("kb", 300, 30)

        chroma.client.delete_collection.assert_not_called()

    def test_loaded_collection_is_not_loaded_again(self, chroma):
        chroma.get_or_create_collection.return_value.count.return_value = 7

        pipeline = RAGPipeline.for_corpus("some text " * 50, 100, 10)

        assert pipeline.ingest_documents("some text " * 50, 100, 10) == 7
        chroma.add_documents.assert_not_called()

    def test_empty_collection_is_loaded(self, chroma):
        chroma.get_or_create_collection.return_value.count.return_value = 0

        pipeline = RAGPipeline.for_corpus("some text " * 50, 100, 10)

        assert pipeline.ingest_documents("some text " * 50, 100, 10) > 0
        chroma.add_documents.assert_called_once()

    def test_questions_that_come_together_load_the_text_once(self, chroma):
        rows = []
        collection = chroma.get_or_create_collection.return_value
        collection.count.side_effect = lambda: len(rows)

        def add(collection_name, documents):
            time.sleep(0.05)
            rows.extend(documents)

        chroma.add_documents.side_effect = add
        text = "some text " * 50

        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = list(
                pool.map(
                    lambda _: RAGPipeline.for_corpus(text, 100, 10).ingest_documents(
                        text, 100, 10
                    ),
                    range(8),
                )
            )

        chroma.add_documents.assert_called_once()
        assert set(counts) == {len(rows)}

    def test_plain_pipeline_starts_clean(self, chroma):
        RAGPipeline("scratch")

        chroma.client.delete_collection.assert_called_once_with(name="scratch")


class TestRetrieve:
    def test_retrieve_gives_the_chunks_of_the_query(self, chroma):
        chroma.query_documents.return_value = {"documents": [["a", "b"]]}

        pipeline = RAGPipeline.for_corpus("kb", 300, 30)

        assert pipeline.retrieve("what?", 2) == ["a", "b"]
        chroma.query_documents.assert_called_once_with(
            collection_name=pipeline.collection_name, query_texts=["what?"], n_results=2
        )

    def test_scores_go_from_far_to_the_same(self, chroma):
        chroma.query_documents.return_value = {
            "documents": [["a", "b", "c"]],
            "distances": [[0.0, 0.5, 3.0]],
        }

        pipeline = RAGPipeline.for_corpus("kb", 300, 30)

        assert pipeline.retrieve_scored("what?", 3) == (
            ["a", "b", "c"],
            [1.0, 0.75, 0.0],
        )


class TestRetrieveApi:
    def test_each_query_gets_its_chunks(self, chroma):
        from fastapi.testclient import TestClient

        from rag_benchmark_lab.api import app

        chroma.get_or_create_collection.return_value.count.return_value = 3
        chroma.query_documents.return_value = {"documents": [["refunds take 14 days"]]}

        response = TestClient(app).post(
            "/retrieve",
            json={"raw_text": "kb " * 100, "queries": ["q1", "q2"], "top_k": 1},
        )

        assert response.status_code == 200
        body = response.json()
        assert [row["query"] for row in body["results"]] == ["q1", "q2"]
        assert body["results"][0]["chunks"] == ["refunds take 14 days"]
        assert body["collection"].startswith("kb_")

    def test_overlap_not_less_than_size_is_refused(self, chroma):
        from fastapi.testclient import TestClient

        from rag_benchmark_lab.api import app

        response = TestClient(app).post(
            "/retrieve",
            json={
                "raw_text": "kb",
                "queries": ["q"],
                "chunk_size": 100,
                "chunk_overlap": 100,
            },
        )

        assert response.status_code == 422
