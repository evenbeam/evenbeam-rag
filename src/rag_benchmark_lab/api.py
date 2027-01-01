import os
from itertools import combinations
from typing import Annotated, Any, Self

from evenbeam_sdk.limits import DocumentText, Models, Name, Text, WorkLimit
from evenbeam_sdk.observability.failures import FailureText
from evenbeam_sdk.observability.instrumentation import instrument_app
from evenbeam_sdk.stats.proportions import WilsonScore
from evenbeam_sdk.stats.significance import McNemarTest
from evenbeam_sdk.vectorstore.chroma_client import ChromaClient
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, model_validator

from rag_benchmark_lab.benchmark import RAGBenchmarkRunner
from rag_benchmark_lab.chunk_cache import ChunkCache
from rag_benchmark_lab.document_extraction import extract_text
from rag_benchmark_lab.pipeline import RAGPipeline
from rag_benchmark_lab.scoring import ScorerConfig, score
from rag_benchmark_lab.tradeoff import TradeOff

# Knowledge-base uploads larger than this are refused (413).
MAX_UPLOAD_BYTES = 10_000_000
ChunkSize = Annotated[int, Field(ge=50, le=4000)]
ChunkOverlap = Annotated[int, Field(ge=0, le=1000)]

app = FastAPI(
    title="RAG Benchmark Lab API",
    description="Standalone API for evaluating RAG pipeline configurations.",
    version="1.1.0",
)
instrument_app(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000"
    ).split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class BenchmarkRequest(BaseModel):
    experiment_name: Name = "rag_standalone_benchmark"
    raw_text: DocumentText = Field(min_length=1)
    test_queries: list[Text] = Field(min_length=1, max_length=2000)
    chunk_sizes: list[ChunkSize] = Field(min_length=1, max_length=20)
    chunk_overlaps: list[ChunkOverlap] = Field(min_length=1, max_length=20)
    models: Models
    # Scores faithfulness and relevance; empty: the default model.
    judge_model: Name | None = None

    @model_validator(mode="after")
    def _not_too_much_work(self) -> Self:
        WorkLimit.check(
            len(self.test_queries),
            len(self.chunk_sizes),
            len(self.chunk_overlaps),
            len(self.models),
        )
        return self


class RetrieveRequest(BaseModel):
    """Chunks of a text for each query: the retrieval step alone."""

    raw_text: DocumentText = Field(min_length=1)
    queries: list[Text] = Field(min_length=1, max_length=2000)
    chunk_size: ChunkSize = 300
    chunk_overlap: ChunkOverlap = 30
    top_k: int = Field(default=2, ge=1, le=20)


class ForgetRequest(BaseModel):
    """Chunks to delete: of these texts, and of every text without a use."""

    texts: list[Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(
        default_factory=list, max_length=1000, description="sha256 of each text"
    )
    unused_days: int | None = Field(default=None, ge=1, le=3650)


class BatchDatasetItem(BaseModel):
    query: Text
    expected_output: Text


class BatchEvalRequest(BaseModel):
    experiment_name: Name = "golden_dataset_eval"
    raw_text: DocumentText = Field(min_length=1)
    dataset: list[BatchDatasetItem] = Field(min_length=1, max_length=20_000)
    models: Models
    chunk_size: ChunkSize = 300
    chunk_overlap: ChunkOverlap = 30
    scorer: ScorerConfig = Field(default_factory=ScorerConfig)

    @model_validator(mode="after")
    def _not_too_much_work(self) -> Self:
        WorkLimit.check(len(self.dataset), len(self.models))
        return self


@app.get("/health", summary="Health Check")
def health_check():
    """Confirms the laboratory API is up and running."""
    return {"status": "healthy", "service": "rag-benchmark-lab"}


@app.post("/extract-document", summary="Extract raw text from an uploaded document")
async def extract_document(
    file: UploadFile = File(...),  # noqa: B008
) -> dict[str, Any]:
    """Extracts plain text from an uploaded .txt/.md/.pdf file so it can be
    used as `raw_text` for /benchmark or /batch-evaluate, instead of
    requiring the knowledge base to be hand-typed into a textarea."""
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"The file is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.",
        )
    try:
        text = await run_in_threadpool(extract_text, file.filename or "", content)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {
        "filename": file.filename,
        "characters": len(text),
        "text": text,
    }


@app.post("/benchmark", summary="Run RAG Grid Benchmark")
def run_benchmark(request: BenchmarkRequest) -> dict[str, Any]:
    """
    Executes the grid search over chunking strategies and models,
    evaluating Faithfulness and Relevance via the LLM-as-a-judge.
    """
    if min(request.chunk_sizes) <= max(request.chunk_overlaps):
        raise HTTPException(
            status_code=422, detail="each overlap must be less than each chunk size"
        )
    try:
        runner = RAGBenchmarkRunner(
            experiment_name=request.experiment_name,
            judge_model=request.judge_model,
        )

        results = runner.run_grid_benchmark(
            raw_text=request.raw_text,
            test_queries=request.test_queries,
            chunk_sizes=request.chunk_sizes,
            chunk_overlaps=request.chunk_overlaps,
            models=request.models,
        )

        if not results:
            raise HTTPException(
                status_code=502, detail=next(iter(runner.failed.values()))
            )
        return {
            "status": "success",
            "experiment_name": request.experiment_name,
            # Each row has "quality" and "pareto" for the trade-off chart.
            "best_run": TradeOff.mark(results),
            "results": results,
            # Model -> why it has no result; the others are complete.
            "failed": runner.failed,
        }
    except HTTPException:
        raise
    # Any failure in the grid search (LLM error, chroma error, etc.) should
    # be a clean 500, not an unhandled exception crashing the request.
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=FailureText.say(e))


@app.post("/retrieve", summary="Retrieve the chunks of a text for each query")
def retrieve(request: RetrieveRequest) -> dict[str, Any]:
    """The collection of the text and chunk settings is made once and reused."""
    if request.chunk_overlap >= request.chunk_size:
        raise HTTPException(
            status_code=422, detail="chunk_overlap must be less than chunk_size"
        )
    try:
        pipeline = RAGPipeline.for_corpus(
            request.raw_text, request.chunk_size, request.chunk_overlap
        )
        pipeline.ingest_documents(
            request.raw_text, request.chunk_size, request.chunk_overlap
        )
        results = []
        for query in request.queries:
            chunks, scores = pipeline.retrieve_scored(query, request.top_k)
            results.append({"query": query, "chunks": chunks, "scores": scores})
    # A Chroma failure is a clean 500 with the reason, not a crash.
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=FailureText.say(e))
    return {"collection": pipeline.collection_name, "results": results}


@app.post("/forget", summary="Delete the chunks of texts")
def forget(request: ForgetRequest) -> dict[str, int]:
    """The next question about a text makes its chunks again."""
    try:
        cache = ChunkCache(ChromaClient().client)
        return {"deleted": cache.forget(request.texts, request.unused_days)}
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=FailureText.say(e))


def _run_single_model_batch(
    pipeline: RAGPipeline,
    model: str,
    dataset: list[BatchDatasetItem],
    scorer: ScorerConfig,
) -> dict[str, Any]:
    """
    Runs the full golden dataset against one model and scores every answer
    with the configured scorer. The pass rate is reported with a Wilson
    95% confidence interval, so the sample size is never lost.
    """
    results = []
    failures = 0
    total_items = len(dataset)

    for item in dataset:
        output = pipeline.answer_query(query=item.query, model_name=model)
        actual_answer = output["answer"]
        passed = score(actual_answer, item.expected_output, scorer)
        if not passed:
            failures += 1

        results.append(
            {
                "query": item.query,
                "expected": item.expected_output,
                "actual": actual_answer,
                # "format_valid" is kept for the current UI; "passed" is the
                # name going forward.
                "passed": passed,
                "format_valid": passed,
            }
        )

    failure_pct = (failures / total_items) * 100 if total_items > 0 else 0.0
    metrics: dict[str, Any] = {
        "scorer": scorer.name,
        "total_tested": total_items,
        "format_violations": failures,
        "strict_accuracy_percentage": 100.0 - failure_pct,
        "format_penalty_percentage": failure_pct,
    }
    if total_items > 0:
        ci = WilsonScore.interval(total_items - failures, total_items)
        metrics["pass_rate_ci95"] = {"lower": ci.lower, "upper": ci.upper}

    return {"metrics": metrics, "detailed_results": results}


@app.post("/batch-evaluate", summary="Run Golden Dataset Regression Test")
def run_batch_evaluation(request: BatchEvalRequest) -> dict[str, Any]:
    """
    Executes a batch of queries against the RAG pipeline for one or more
    models (all against the same ingested knowledge base, so results are
    paired item-for-item across models), scores every answer with the
    configured scorer, then reports a McNemar comparison between every pair
    of models on their pass/fail results.
    """
    if request.chunk_overlap >= request.chunk_size:
        raise HTTPException(
            status_code=422, detail="chunk_overlap must be less than chunk_size"
        )
    try:
        # 1. The collection of this knowledge base and chunk settings
        pipeline = RAGPipeline.for_corpus(
            request.raw_text, request.chunk_size, request.chunk_overlap
        )

        # 2. Ingest the golden knowledge base once, shared across all models
        pipeline.ingest_documents(
            raw_text=request.raw_text,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
        )

        # 3. Run the full dataset against each model
        results_by_model: dict[str, Any] = {}
        passed_by_model: dict[str, list[bool]] = {}
        failed: dict[str, str] = {}
        for model in request.models:
            try:
                model_result = _run_single_model_batch(
                    pipeline, model, request.dataset, request.scorer
                )
            # One model that fails must not cost the results of the others.
            except Exception as e:  # noqa: BLE001
                failed[model] = FailureText.say(e)
                continue
            results_by_model[model] = model_result
            passed_by_model[model] = [
                item["passed"] for item in model_result["detailed_results"]
            ]

        # 4. Paired McNemar comparison between every pair of models, on the
        # same (item-aligned) pass/fail results -- an
        # independent-samples test would be wrong here since every model
        # answers the exact same dataset.
        comparisons = []
        for model_a, model_b in combinations(results_by_model, 2):
            result = McNemarTest().run(
                passed_by_model[model_a], passed_by_model[model_b]
            )
            comparisons.append(
                {
                    "model_a": model_a,
                    "model_b": model_b,
                    "p_value": result.p_value,
                    "effect_size": result.effect_size,
                    "method": result.method,
                }
            )

        if not results_by_model:
            raise HTTPException(status_code=502, detail=next(iter(failed.values())))
        return {
            "status": "success",
            "results_by_model": results_by_model,
            "comparisons": comparisons,
            "failed": failed,
        }

    except HTTPException:
        raise
    # Any failure in the batch run (LLM error, chroma error, etc.) should be
    # a clean 500, not an unhandled exception crashing the request.
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=FailureText.say(e))
