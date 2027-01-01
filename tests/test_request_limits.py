"""A request over the limit gets a 422 before any work starts."""

import time

import pytest
from fastapi.testclient import TestClient

from rag_benchmark_lab.api import app
from rag_benchmark_lab.scoring import ScorerConfig, score

LONG = "a" * 200_001


class TestRequestLimits:
    @pytest.mark.parametrize(
        ("path", "body"),
        [
            (
                "/benchmark",
                {
                    "raw_text": "t",
                    "chunk_sizes": [100],
                    "chunk_overlaps": [10],
                    "test_queries": ["q"],
                    "models": ["m"] * 21,
                },
            ),
            (
                "/benchmark",
                {
                    "raw_text": "t",
                    "chunk_sizes": [100] * 20,
                    "chunk_overlaps": [10] * 20,
                    "test_queries": ["q"] * 200,
                    "models": ["m"],
                },
            ),
            (
                "/batch-evaluate",
                {
                    "raw_text": "t",
                    "models": ["m"],
                    "dataset": [{"query": "q", "expected_output": "e"}] * 20_001,
                },
            ),
            ("/retrieve", {"raw_text": "t", "queries": [LONG]}),
        ],
    )
    def test_too_large_is_refused(self, path, body):
        assert TestClient(app).post(path, json=body).status_code == 422

    def test_a_pattern_without_an_end_stops(self):
        config = ScorerConfig(name="regex", pattern=r"^(\w+\s?)*$")
        started = time.monotonic()
        assert not score("aaaaaaaa " * 40 + "!", "", config)
        assert time.monotonic() - started < 5
