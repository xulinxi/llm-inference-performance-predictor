"""Feature engineering shared by training (train.py) and serving (predict.py).

Every feature is something known *before* a request runs: the request shape
and static descriptors of the model file.  Measured speeds are never used as
inputs, because they are what we are trying to predict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# What a caller has to provide.
REQUEST_FEATURES = ["prompt_tokens", "output_tokens", "concurrency"]
MODEL_FEATURES = [
    "n_params_m",       # parameters, in millions
    "bits_per_weight",  # average bits used per weight after quantization
    "n_layer",          # transformer blocks
    "n_embd",           # hidden size
    "n_ff",             # feed-forward size
    "n_head_kv",        # key/value heads (grouped-query attention)
    "n_vocab",          # vocabulary size
]
BASE_FEATURES = REQUEST_FEATURES + MODEL_FEATURES

# llama-server reads prompts in chunks of at most this many tokens (its default --batch-size).
SERVER_BATCH_TOKENS = 2048

# The service derives a decode speed from the difference of its two predictions (latency - TTFT).
# It only reports that speed when decoding makes up at least this share of the predicted latency;
# below it the difference is too small compared with the errors of the two predictions (notebook, section 6).
MIN_DECODE_SHARE = 0.3

# Engineered "amount of work" features.  Latency is, to first order,
#   time to read the prompts  +  time to write the answers
# and both grow with the size of the weights that have to be touched per token.
ENGINEERED_FEATURES = [
    "model_gb",             # size of the weights in memory, in GB
    "batch_prompt_tokens",  # prompt tokens the server has to read for the whole batch
    "batch_output_tokens",  # output tokens the server has to write for the whole batch
    "context_tokens",       # prompt + output: the longest context a request reaches
    "prefill_chunks",       # server batches needed to read all prompts
    "prefill_work",         # batch_prompt_tokens x model_gb
    "decode_work",          # output_tokens x model_gb (one decoding step per output token)
    "batch_decode_work",    # batch_output_tokens x model_gb
    "attention_work",       # tokens attended to while writing, in thousands
]
ALL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES

# The features that involve the output length.  The first token of an answer is produced before any
# output exists, so the time to first token cannot depend on how long the answer will be.  Models for
# the targets named here never see these columns (perf_predictor.modeling.build_model).  They would
# not hurt the accuracy (experiments/model_checks.py), but they let the estimate move with an input
# that has no physical effect.
OUTPUT_LENGTH_FEATURES = ["output_tokens", "batch_output_tokens", "context_tokens", "decode_work",
                          "batch_decode_work", "attention_work"]
TARGETS_BLIND_TO_OUTPUT_LENGTH = ("ttft_ms",)


def features_for(target: str) -> list[str]:
    """The columns a model for `target` is trained on."""
    if target in TARGETS_BLIND_TO_OUTPUT_LENGTH:
        return [name for name in ALL_FEATURES if name not in OUTPUT_LENGTH_FEATURES]
    return list(ALL_FEATURES)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of `df` with the engineered columns added."""
    out = df.copy()
    prompt, output, conc = out["prompt_tokens"], out["output_tokens"], out["concurrency"]
    out["model_gb"] = out["n_params_m"] * 1e6 * out["bits_per_weight"] / 8 / 1e9
    out["batch_prompt_tokens"] = prompt * conc
    out["batch_output_tokens"] = output * conc
    out["context_tokens"] = prompt + output
    out["prefill_chunks"] = np.ceil(out["batch_prompt_tokens"] / SERVER_BATCH_TOKENS)
    out["prefill_work"] = out["batch_prompt_tokens"] * out["model_gb"]
    out["decode_work"] = output * out["model_gb"]
    out["batch_decode_work"] = out["batch_output_tokens"] * out["model_gb"]
    out["attention_work"] = out["batch_output_tokens"] * (prompt + output / 2) / 1000.0
    return out


def make_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Model input matrix: base + engineered features, in a fixed column order."""
    return add_engineered_features(df)[ALL_FEATURES].astype(float)
