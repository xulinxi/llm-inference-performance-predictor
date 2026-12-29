import pandas as pd

from perf_predictor.features import ALL_FEATURES, BASE_FEATURES, make_feature_frame


def one_row(**overrides) -> pd.DataFrame:
    row = {"prompt_tokens": 1000, "output_tokens": 100, "concurrency": 4, "n_params_m": 2000.0,
           "bits_per_weight": 4.0, "n_layer": 24, "n_embd": 2048, "n_ff": 8192, "n_head_kv": 8, "n_vocab": 50000}
    return pd.DataFrame([{**row, **overrides}])


def test_engineered_features_match_hand_computation():
    features = make_feature_frame(one_row()).iloc[0]
    assert features["model_gb"] == 1.0                      # 2e9 weights x 4 bits = 1 GB
    assert features["batch_prompt_tokens"] == 4000
    assert features["batch_output_tokens"] == 400
    assert features["context_tokens"] == 1100
    assert features["prefill_chunks"] == 2                  # 4000 prompt tokens need two chunks of 2048
    assert features["prefill_work"] == 4000.0
    assert features["decode_work"] == 100.0
    assert features["batch_decode_work"] == 400.0
    assert features["attention_work"] == 400 * (1000 + 50) / 1000


def test_feature_frame_has_fixed_columns_and_no_missing_values():
    features = make_feature_frame(one_row(extra_column="ignored"))
    assert list(features.columns) == ALL_FEATURES
    assert set(BASE_FEATURES) <= set(features.columns)
    assert not features.isna().any().any()


def test_only_inputs_known_before_a_request_are_needed():
    # No measured quantity (latency, speed, load) may be required to build features.
    make_feature_frame(one_row())


def test_measured_and_diagnostic_columns_never_become_features():
    # Measurements and the run-history diagnostics of the batch table describe one benchmark run.
    # A caller of the service cannot know them, and pre_prompt_ms is even a piece of the TTFT target.
    not_known_in_advance = {
        "latency_ms", "ttft_ms", "throughput_tps", "decode_tps", "server_prompt_ms", "server_predicted_ms",
        "pre_prompt_ms", "position_in_run", "seconds_into_run", "prev_batch_tokens",
        "other_pcore_pct_during", "other_pcore_pct_before", "loadavg_1m", "timestamp", "pass_id", "slot_runs",
    }
    measured = {name: 1.0 for name in not_known_in_advance}
    assert not_known_in_advance.isdisjoint(ALL_FEATURES)
    assert not_known_in_advance.isdisjoint(make_feature_frame(one_row(**measured)).columns)


def test_models_for_time_to_first_token_never_see_the_output_length():
    from perf_predictor.features import OUTPUT_LENGTH_FEATURES, features_for
    from perf_predictor.modeling import MODEL_BUILDERS, build_model

    assert features_for("latency_ms") == ALL_FEATURES
    assert not set(features_for("ttft_ms")) & set(OUTPUT_LENGTH_FEATURES)
    assert all("output" not in name and "decode" not in name for name in features_for("ttft_ms"))
    short, long = make_feature_frame(one_row(output_tokens=10)), make_feature_frame(one_row(output_tokens=380))
    frame = make_feature_frame(pd.concat([one_row(prompt_tokens=p, concurrency=c, output_tokens=o, n_params_m=n)
                                          for p in (50, 400, 2000) for c in (1, 4) for o in (10, 200) for n in (500.0, 2000.0)]))
    times = 20 + 0.2 * frame["batch_prompt_tokens"] * frame["model_gb"]
    for name in MODEL_BUILDERS:
        model = build_model(name, {"n_estimators": 20} if "xgboost" in name or "hybrid" in name or "forest" in name else {},
                            n_jobs=1, target="ttft_ms").fit(frame, times)
        assert model.predict(short)[0] == model.predict(long)[0], name
