"""Prediction service: how long will an LLM request take on this server?

    uv run uvicorn predict:app --host 0.0.0.0 --port 8080

Endpoints
    GET  /health      liveness check
    GET  /models      the model files the service knows by name (the "catalog")
    POST /predict     latency estimate for one request shape on one model
    POST /recommend   which benchmarked models meet a latency target for a request shape

The service only loads models/latency_model.joblib (written by train.py); it
never needs the benchmark data or an LLM.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from perf_predictor.features import MIN_DECODE_SHARE, make_feature_frame

MODEL_PATH = Path(os.getenv("MODEL_PATH", Path(__file__).resolve().parent / "models" / "latency_model.joblib"))
CONTEXT_PER_REQUEST = 4096  # the benchmarked server gives every request slot this many tokens
MAX_CONCURRENCY = 8         # ... and has this many slots
MAX_BODY_BYTES = 16_384     # every valid request is far smaller

artifact = joblib.load(MODEL_PATH)
MODELS = artifact["models"]
CATALOG = {entry["model_file"]: entry for entry in artifact["catalog"]}
MODEL_FEATURES: list[str] = artifact["model_features"]
RANGES: dict[str, list[float]] = artifact["training_ranges"]

app = FastAPI(
    title="LLM inference performance predictor",
    description="Predicts time to first token and end-to-end latency of llama.cpp requests "
                "from the model file, its quantization and the request shape.",
    version="1.1.0",
    max_body_size=MAX_BODY_BYTES,
)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Answer 422 with location and reason, but without echoing the rejected value.

    FastAPI's default answer repeats the input.  Python's JSON parser accepts NaN and infinity,
    which cannot be written back as JSON, so the default answer to such a request is a 500.
    """
    detail = [{"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]} for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


# --------------------------------------------------------------------------- schemas

class StrictModel(BaseModel):
    """Request bodies reject unknown fields, so that a misspelt optional field is not silently ignored."""

    model_config = ConfigDict(extra="forbid")


class ModelDescriptor(StrictModel):
    """Static facts about a GGUF model file that is not in the catalog.

    GET /models lists the same seven values for every benchmarked file.
    """

    n_params_m: Annotated[float, Field(
        gt=0, le=1_000_000, allow_inf_nan=False, examples=[1777.09],
        description="parameters in millions, as llama.cpp counts them (`meta.n_params` of llama-server's "
                    "/v1/models, divided by 1e6); a separate output matrix is included, so the value can be "
                    "larger than the number on the model card")]
    bits_per_weight: Annotated[float, Field(
        gt=0, le=32, allow_inf_nan=False, examples=[5.003],
        description="average bits per weight: `meta.size` x 8 / `meta.n_params` of the same endpoint")]
    n_layer: Annotated[int, Field(gt=0, le=1024, description="transformer blocks", examples=[28])]
    n_embd: Annotated[int, Field(gt=0, le=65_536, description="hidden size", examples=[1536])]
    n_ff: Annotated[int, Field(gt=0, le=1_048_576, description="feed-forward size", examples=[8960])]
    n_head_kv: Annotated[int, Field(gt=0, le=1024, description="key/value attention heads", examples=[2])]
    n_vocab: Annotated[int, Field(gt=0, le=10_000_000, description="vocabulary size", examples=[151936])]


class RequestShape(StrictModel):
    prompt_tokens: Annotated[int, Field(ge=1, le=CONTEXT_PER_REQUEST - 1, description="tokens in the prompt",
                                        examples=[800])]
    output_tokens: Annotated[int, Field(ge=1, le=CONTEXT_PER_REQUEST - 1, description="tokens to generate",
                                        examples=[150])]
    concurrency: Annotated[int, Field(ge=1, le=MAX_CONCURRENCY,
                                      description="identical requests sent at the same time", examples=[4])]

    @model_validator(mode="after")
    def fits_context(self):
        if self.prompt_tokens + self.output_tokens > CONTEXT_PER_REQUEST:
            raise ValueError(f"prompt_tokens + output_tokens must not exceed {CONTEXT_PER_REQUEST}")
        return self

    def shape(self) -> dict[str, int]:
        return {"prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens,
                "concurrency": self.concurrency}


class PredictRequest(RequestShape):
    model: Annotated[str | None, Field(default=None, max_length=200, description="a model file from GET /models",
                                       examples=["qwen2.5-1.5b-instruct-q4_k_m.gguf"])]
    model_descriptor: Annotated[ModelDescriptor | None, Field(
        default=None, description="alternative to `model`: describe a model file that was not benchmarked")]

    @model_validator(mode="after")
    def exactly_one_model(self):
        if (self.model is None) == (self.model_descriptor is None):
            raise ValueError("provide exactly one of `model` and `model_descriptor`")
        return self


class Prediction(BaseModel):
    ttft_ms: float = Field(description="time to first token, mean over the concurrent requests")
    latency_ms: float = Field(description="time until a request is complete, mean over the concurrent requests")
    decode_tokens_per_s: float | None = Field(
        description="output speed one request sees after its first token, derived from the two estimates above; "
                    f"null when decoding is less than {MIN_DECODE_SHARE:.0%} of the latency, because the "
                    "difference of the two estimates is then too small to be trusted")
    throughput_tokens_per_s: float = Field(description="output tokens per second produced by all requests together")


class PredictResponse(Prediction):
    model: str
    known_model: bool = Field(description="false if the model file was not part of the benchmark")
    warnings: list[str] = Field(description="reasons to trust this estimate less")


class RecommendRequest(RequestShape):
    max_latency_ms: Annotated[float, Field(gt=0, allow_inf_nan=False, examples=[3000],
                                           description="latency target for a complete request")]
    max_ttft_ms: Annotated[float | None, Field(default=None, gt=0, allow_inf_nan=False,
                                               description="optional target for the first token")]


class Candidate(Prediction):
    model: str
    base_model: str
    quant: str
    n_params_m: float
    bits_per_weight: float
    file_size_mib: float
    meets_target: bool


class RecommendResponse(BaseModel):
    recommended: str | None = Field(description="largest, least compressed model that meets the target")
    candidates: list[Candidate]
    warnings: list[str] = Field(description="reasons to trust these estimates less")


# --------------------------------------------------------------------------- logic

def predict_rows(rows: pd.DataFrame) -> list[tuple[Prediction, list[str]]]:
    """Run both models on rows that hold request shape + model descriptor columns.

    Returns one prediction per row, each with notes about what had to be adjusted or left out.
    """
    features = make_feature_frame(rows)
    latency = MODELS["latency_ms"].predict(features)
    ttft = MODELS["ttft_ms"].predict(features)
    results = []
    for (_, row), latency_raw, ttft_raw in zip(rows.iterrows(), latency, ttft, strict=True):
        notes = []
        latency_ms = float(max(latency_raw, 1.0))
        ttft_ms = float(max(ttft_raw, 1.0))
        if ttft_ms > latency_ms:  # the first token cannot come after the last
            notes.append("the two models disagree for this request (first token later than the last); "
                         "ttft_ms was lowered to latency_ms")
            ttft_ms = latency_ms
        output, conc = int(row["output_tokens"]), int(row["concurrency"])
        decode_share = (latency_ms - ttft_ms) / latency_ms
        decode_tokens_per_s = None
        if output > 1 and decode_share >= MIN_DECODE_SHARE:
            decode_tokens_per_s = round((output - 1) / ((latency_ms - ttft_ms) / 1000), 1)
        elif output > 1:
            notes.append(f"decode_tokens_per_s is not reported: decoding is only {decode_share:.0%} of the "
                         "predicted latency, too little to derive a speed from the two estimates")
        results.append((Prediction(
            ttft_ms=round(ttft_ms, 1),
            latency_ms=round(latency_ms, 1),
            decode_tokens_per_s=decode_tokens_per_s,
            throughput_tokens_per_s=round(conc * output / (latency_ms / 1000), 1),
        ), notes))
    return results


def extrapolation_warnings(values: dict[str, float], known_model: bool) -> list[str]:
    warnings = []
    if not known_model:
        warnings.append("this model file was not benchmarked; the estimate relies on its descriptors only")
    above = False
    for name, value in values.items():
        low, high = RANGES[name]
        if value < low or value > high:
            warnings.append(f"{name}={value:g} is outside the benchmarked range [{low:g}, {high:g}]")
            above = above or value > high
    if above:
        warnings.append("above the benchmarked range the tree models inside the estimators stop growing with the "
                        "input, so real times are probably longer")
    return warnings


# --------------------------------------------------------------------------- endpoints

@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    """The bare URL leads to the interactive API documentation."""
    return RedirectResponse("/docs")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "trained_at": artifact["metadata"]["trained_at"], "models_in_catalog": len(CATALOG),
            # the setup the predictions are valid for (hardware, llama.cpp build, server settings)
            "benchmark": artifact["metadata"].get("benchmark", {})}


@app.get("/models")
def list_models() -> list[dict]:
    """The model files the service knows by name, with the descriptors the models were trained on.

    One benchmarked file is left out on purpose: it duplicates another configuration and was only
    measured as a consistency check (see data/README.md).
    """
    return artifact["catalog"]


@app.post("/predict")
def predict(request: PredictRequest) -> PredictResponse:
    if request.model is not None:
        if request.model not in CATALOG:
            raise HTTPException(status_code=404, detail=f"unknown model '{request.model}', see GET /models "
                                                        "or send a model_descriptor instead")
        descriptor = {name: CATALOG[request.model][name] for name in MODEL_FEATURES}
        name, known = request.model, True
    else:
        descriptor = request.model_descriptor.model_dump()
        name, known = "custom", False
    shape = request.shape()
    prediction, notes = predict_rows(pd.DataFrame([{**shape, **descriptor}]))[0]
    return PredictResponse(
        **prediction.model_dump(), model=name, known_model=known,
        warnings=extrapolation_warnings({**shape, **descriptor}, known) + notes,
    )


@app.post("/recommend")
def recommend(request: RecommendRequest) -> RecommendResponse:
    shape = request.shape()
    entries = list(CATALOG.values())
    rows = pd.DataFrame([{**shape, **{name: entry[name] for name in MODEL_FEATURES}} for entry in entries])
    candidates = []
    for entry, (prediction, _) in zip(entries, predict_rows(rows), strict=True):
        meets = prediction.latency_ms <= request.max_latency_ms and (
            request.max_ttft_ms is None or prediction.ttft_ms <= request.max_ttft_ms)
        candidates.append(Candidate(
            **prediction.model_dump(), model=entry["model_file"], base_model=entry["base_model"],
            quant=entry["quant"], n_params_m=entry["n_params_m"], bits_per_weight=entry["bits_per_weight"],
            file_size_mib=entry["file_size_mib"], meets_target=meets,
        ))
    # Bigger and less compressed models usually answer better, so prefer them when they are fast enough.
    candidates.sort(key=lambda c: (not c.meets_target, -c.n_params_m, -c.bits_per_weight))
    best = candidates[0].model if candidates and candidates[0].meets_target else None
    return RecommendResponse(recommended=best, candidates=candidates,
                             warnings=extrapolation_warnings(shape, known_model=True))
