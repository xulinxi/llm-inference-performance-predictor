# LLM inference performance predictor

[![CI](https://github.com/xulinxi/llm-inference-performance-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/xulinxi/llm-inference-performance-predictor/actions/workflows/ci.yml)

**How long will this request take on my self-hosted LLM?**
This project predicts the time to first token and the end-to-end latency of an LLM request *before it
runs*, from the model file, its quantization and the shape of the request (prompt tokens, output
tokens, number of concurrent requests).  The output length is not known before a request runs, so it
is an assumption of the caller: the request's `max_tokens` for the worst case, or the expected
length ([details](#what-is-known-before-a-request-runs)).  The model is trained on a benchmark I measured myself with
llama.cpp, served with FastAPI, packaged with Docker and deployed on AWS Lambda.

Capstone 2 project of the [DataTalks.Club Machine Learning Zoomcamp](https://github.com/DataTalksClub/machine-learning-zoomcamp), 2026 cohort.

**Try it.**  The service is live: [prediction page](https://oy7giqclabv3u7a7arbc33xpbu0vzcub.lambda-url.us-east-1.on.aws/) ·
[dashboard](https://oy7giqclabv3u7a7arbc33xpbu0vzcub.lambda-url.us-east-1.on.aws/dashboard) ·
[API documentation](https://oy7giqclabv3u7a7arbc33xpbu0vzcub.lambda-url.us-east-1.on.aws/docs).
The first request after a pause takes about 4 to 6 seconds (cold start; the first call after a
deployment has taken up to 16), later ones a fraction of a second.

| Prediction page: estimate, explanation, model comparison | Dashboard: accuracy, monitoring, service health, live requests |
|---|---|
| [![prediction page](docs/img/predict.png)](docs/img/predict.png) | [![dashboard](docs/img/dashboard.png)](docs/img/dashboard.png) |

```mermaid
flowchart LR
    subgraph offline["Offline: benchmark and training"]
        models["29 quantized model files<br/>(7 base models, 5 quantization types)"] --> harness
        shapes["108 request shapes<br/>(prompt, output, concurrency)"] --> harness
        harness["benchmark/collect.py<br/>llama-server + streamed requests"] --> raw[("data/raw/requests.csv")]
        raw --> notebook["notebook.ipynb<br/>cleaning, EDA, model selection"]
        notebook --> config["model_config.json"]
        raw --> train["train.py"]
        config --> train
        train --> artifact[("models/latency_model.joblib")]
    end
    subgraph online["Online: prediction service"]
        artifact --> api["predict.py<br/>FastAPI"]
        api --> image["Docker image"]
        image --> lambda["AWS Lambda<br/>+ function URL"]
        lambda --> table[("DynamoDB<br/>recent requests")]
    end
    client(["capacity planner,<br/>request router"]) -- "POST /predict, /recommend" --> lambda
    person(["person in a browser"]) -- "web page, dashboard" --> lambda
    actions["GitHub Actions<br/>CI, release gate,<br/>daily check, retraining"] -. "checks" .-> lambda
```

## Contents

1. [The problem](#the-problem)
2. [The data](#the-data)
3. [Approach and results](#approach-and-results)
4. [Repository layout](#repository-layout)
5. [Run it locally](#run-it-locally)
6. [Docker](#docker)
7. [Cloud deployment](#cloud-deployment)
8. [API](#api)
9. [Tests and CI](#tests-and-ci)
10. [Web page, dashboard, explanations, monitoring, experiment tracking](#web-page-dashboard-explanations-monitoring-experiment-tracking)
11. [Limitations and next steps](#limitations-and-next-steps)
12. [Related work](#related-work)
13. [License](#license)

**Where to find each evaluation criterion of the course:**

| criterion | where |
|---|---|
| Problem description | [The problem](#the-problem), including [what is known before a request runs](#what-is-known-before-a-request-runs) |
| EDA | [`notebook.ipynb`](notebook.ipynb), sections 2 (data checks, measurement noise) and 3 (distributions, relations to the targets); summary in [The data](#the-data) |
| Model training (several models, tuning) | [`notebook.ipynb`](notebook.ipynb), sections 4 and 5: ten model families, 111 tuned configurations per target; summary in [Approach and results](#approach-and-results) |
| Exporting the notebook to a script | [`train.py`](train.py), reads [`model_config.json`](model_config.json) written by the notebook |
| Reproducibility | data committed in [`data/raw/`](data/raw); [Run it locally](#run-it-locally) from install to tests; CI retrains from scratch on every push |
| Model deployment | [`predict.py`](predict.py) (FastAPI); [API](#api) |
| Dependency and environment management | [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`requirements.txt`](requirements.txt); [step 1](#1-install-the-dependencies-into-a-virtual-environment) |
| Containerization | [`Dockerfile`](Dockerfile); [Docker](#docker) |
| Cloud deployment | [Cloud deployment](#cloud-deployment): live URL, CloudFormation template, deploy script, output of the smoke test |
| Beyond the criteria | tests, CI, release gate, continuous deployment with rollback, monitoring: [Tests and CI](#tests-and-ci); web page and dashboard: [section 10](#web-page-dashboard-explanations-monitoring-experiment-tracking) |

## The problem

Teams that host their own LLMs have to answer the same questions again and again:

* *Routing:* which model can answer this request within the latency target (SLO)?
* *Capacity planning:* if concurrency goes from 2 to 8, what happens to latency and to throughput?
* *Cost and quality trade-offs:* how much faster is the 4-bit file than the 8-bit file of the same model?

The honest way to answer them is to run a load test for every combination of model, quantization and
request shape.  That is slow and the combinations multiply quickly.  Published benchmarks do not help
much either: they usually report one "tokens per second" number per model, while real latency
depends strongly on the request (a 3000-token prompt with a 20-token answer behaves nothing like a
20-token prompt with a 300-token answer) and on how many requests share the GPU.

**The solution** is a regression model that has learned how latency depends on these factors.
Given

| input | example |
|---|---|
| model file, or its descriptors (parameters, bits per weight, layers, hidden size, ...) | `qwen2.5-1.5b-instruct-q4_k_m.gguf` |
| prompt tokens | 800 |
| output tokens: the request's `max_tokens`, or the length the caller expects | 150 |
| concurrency (identical requests sent together) | 4 |

it predicts

| output | meaning |
|---|---|
| `ttft_ms` | time to first token: how long the user waits before the answer starts |
| `latency_ms` | time until the answer is complete |
| `throughput_tokens_per_s`, `decode_tokens_per_s` | derived from the two predictions |

**How it is used.**  The service has two main endpoints.  `POST /predict` answers "how long will this
take?" for one model and one request shape.  `POST /recommend` answers the routing question: given a
request shape and a latency target, it returns every benchmarked model with its predicted times and a
flag that says whether it meets the target, and recommends the largest, least compressed model that
does (bigger models usually answer better, so you want the best model that is still fast enough).

### What is known before a request runs

The prompt length, the model file and the number of concurrent requests are known when a request
arrives.  The number of output tokens is not: the model decides when to stop.  In the benchmark the
output length was forced (the model had to write exactly that many tokens), which is what makes the
measurements comparable, but a caller of the service has to put a number in.  Output tokens are also
the strongest driver of latency, so this choice matters more than any other input:

* **To check a latency target, send `max_tokens`.**  The estimate is then the time of the longest
  answer the request allows, and "meets the target" in `POST /recommend` means "meets it even if the
  model uses its whole budget".  A request without a token limit has no such bound.
* **To estimate a typical time, send the length you expect**, for example the median answer length
  of your application.  The estimate is then conditional on that guess, and the error figures in this
  README do not include the error of the guess.
* **To see both, send `output_tokens_low` as well.**  `POST /predict` then also returns
  `latency_ms_low`, the estimate for the short answer, and [`latency_ms_low`, `latency_ms`] is the
  range between the two lengths.

The time to first token does not have this problem: the first token appears before any output
exists, and the estimate does not change with the output length.  Predicting the output length itself from the prompt is a separate problem and
not part of this project.

The predictions are for the machine the benchmark ran on (see [Limitations](#limitations-and-next-steps)).

## The data

There is no public dataset that varies model, quantization, prompt length, output length and
concurrency at the same time, so **I collected the data myself**.
`benchmark/collect.py` starts llama.cpp's `llama-server` for one model file after another, sends
batches of streamed requests with exactly controlled token counts, and times every request on the
client side.

| | |
|---|---|
| machine | Apple M4 Max, 48 GB, macOS 26.6, llama.cpp 1.1.1 with the Metal (GPU) backend |
| models | 29 GGUF files: 7 base models (SmolLM2 360M/1.7B, Qwen2.5 0.5B/1.5B, Llama 3.2 1B/3B, Gemma 2 2B) x up to 5 quantization types; 28 configurations, one of them in two files |
| request shapes | 108: prompt 16-3072 tokens and output 8-384 tokens (log-uniform Latin hypercube), concurrency 1-8 (balanced levels) |
| size | 13,407 requests in 3,508 batches (one batch = `concurrency` identical requests at once) |
| targets | `ttft_ms` and `latency_ms`, both spanning about three orders of magnitude |

The data is **committed to this repository** (`data/raw/requests.csv`, 4.2 MB), so nothing needs
to be downloaded.  `data/README.md` documents every column and how to collect the data again.

The dataset is deliberately not clean-room data.  Things the notebook has to deal with:

* requests of one batch are near-duplicates and must not be treated as independent rows,
* other programs on the machine can disturb a measurement.  The harness watches the load and measures
  a disturbed batch again, and the notebook checks that nothing slipped through,
* repeated measurements of the same configuration disagree: by 4.5 % (latency)
  and 8.9 % (time to first token) in the median, and by far more in single cases.
  This noise floor limits what any model can show,
* the first full benchmark run had to be thrown away: the same configuration sometimes took up to
  three times as long, and the cause turned out to be how the server maps concurrent requests to its
  slots (section 2.4 of the notebook; the evidence is kept in `data/experiments/slot_layout.csv`),
* whole server runs can be off: the same model file, served by another server process, was sometimes
  9 to 23 % faster or slower on the eight request shapes that are repeated in every run, with no
  trace in the recorded load on the performance cores.  A vote between the three runs of a file
  found 4 such runs among 85; they were measured again and replaced (section 2.6 of the notebook),
* before the server starts on new requests it saves what its slots still hold from the previous ones
  into a prompt cache, so the time to first token depends on what the server did just before (also
  section 2.6; a control experiment is kept in `data/experiments/prompt_cache.csv`),
* 20 of the 29 model files were re-quantized locally, and one configuration exists twice, on purpose,
  to check that this does not change speed.

## Approach and results

Everything below is worked out in [`notebook.ipynb`](notebook.ipynb).

**Validation.**  The model must work for request shapes it has never seen.  The benchmark therefore
ran in three passes with three different sets of 36 shapes.  The third set is the **test set**; it
even contains two concurrency levels (3 and 6) that never occur in training.  Models are compared
with 5-fold cross-validation grouped by request shape on the first two sets.  A random row split
would leak (every shape was measured on every model file) and report an error that is too low: 7.8 %
instead of 13.5 % for the same XGBoost model.

**Selection rule.**  The model with the lowest cross-validated MAPE wins; models within one percentage point of the best count as tied, and among
tied models the one with the lowest error on a *base model it has never seen* is chosen, because the
service also accepts model files that were never benchmarked.  The test set plays no role in the
choice, and this can be checked: the selection code (notebook, section 5.4) reads cross-validation
numbers only, and for both targets the table below holds a model with a lower test error than the
selected one.  (The notebook adds that the rule was written down before the final benchmark was
measured.  The history of this repository starts after the benchmark and cannot show that, so the
claim that matters is the checkable one.)

**Metric.**  MAPE (mean absolute percentage error), because the targets span three orders of
magnitude and a 50 ms miss means something very different for a 100 ms and a 10 s request.

**Models compared**, all evaluated with the same grouped cross-validation; every family that has
hyper-parameters was tuned with it (111 configurations per target):

* two rules of thumb an engineer would use without a model (single-request tokens per second,
  assuming concurrent requests do not interfere, or interfere fully),
* ridge regression in log-log space,
* a *mechanistic* model: a non-negative linear model on "amount of work" terms (prompt tokens read,
  decoding steps, tokens written), global or calibrated per model file,
* decision tree, random forest, XGBoost on log(time),
* a *hybrid*: the mechanistic model multiplied by a correction factor learned by XGBoost.

The models for the time to first token never see the output length: the first token is produced
before any output exists, so for this target every family is built without the features that involve
it, and the mechanistic formula without its decoding terms (`build_model(..., target)` in
[`perf_predictor/modeling.py`](perf_predictor/modeling.py)).  The same request with a longer answer
gets exactly the same time to first token.

**Results on the test shapes** (request shapes never seen in training):

| model | TTFT: MAPE | TTFT: median error | latency: MAPE | latency: median error |
|---|---|---|---|---|
| rule of thumb, optimistic | 61.9 % | 70.5 % | 40.1 % | 39.5 % |
| rule of thumb, pessimistic | 33.8 % | 29.0 % | 102.4 % | 62.6 % |
| ridge (log-log) | 17.5 % | 14.7 % | 16.8 % | 14.4 % |
| mechanistic, global | 29.3 % | 26.8 % | 19.3 % | 17.7 % |
| mechanistic, per model | 11.8 % | 9.2 % | 7.3 % | 6.1 % |
| decision tree | 16.0 % | 11.8 % | 19.7 % | 14.4 % |
| random forest | 12.5 % | 9.5 % | 12.0 % | 9.3 % |
| xgboost | 12.3 % | 8.8 % | 10.8 % | 8.7 % |
| **hybrid (mechanistic x xgboost)** (selected for TTFT and latency) | **11.3 %** | **7.8 %** | **5.8 %** | **4.3 %** |
| hybrid, per-model base | 11.0 % | 7.9 % | 5.6 % | 4.0 % |
| *what a perfect model would show (noise of the benchmark, see below)* | *12.6 %* | *6.3 %* | *5.3 %* | *3.2 %* |

**How certain are these numbers?**  The test set has 1,008 rows but only 36 independent request shapes, and the errors within
a shape are correlated.  Resampling whole shapes (bootstrap, 2,000 draws) gives 95 % intervals of
**5.3 to 6.4 %** for the latency error of the selected model and **9.7 to 12.9 %** for the time to first
token.  Differences between rows of the table that are smaller than this are not established by the
table alone; the release gate therefore compares models shape by shape ([Tests and CI](#tests-and-ci)).

The bold rows are the two selected models.  On request shapes they have never seen, the latency
model is off by **5.8 %** on average (median 4.3 %, 97.6 % of the predictions within 20 % of the
measurement) and the model for the time to first token by **11.3 %** (median 7.8 %, 84 % within
20 %).  Cross-validation on the training shapes had said 6.9 % and 13.3 %.  The models that are
tested here were fitted on all 72 training shapes, those inside the cross-validation on four fifths
of them, which is one likely reason why the test errors are a little lower.

How to read the table:

* **Against no model.**  The two rules of thumb are off by 34 to 102 %.
* **Against the benchmark itself.**  Measurements are noisy: two measurements of the same request
  differ by 4.5 % (latency) and 8.9 % (time to first token) in the median.  A model without any error
  would therefore still show a median error of about 3.2 % and 6.3 % (last row; section 2.6 of the
  notebook derives this estimate and names its limits).  The selected models are at about 1.4 and
  1.2 times that.  Compare the medians, not the means: a few extreme repeat pairs inflate the mean
  of the noise.
* **The bold rows are not the rows with the lowest test error, and that is intended.**  The models
  were chosen from cross-validation alone, by the rule above.  For both targets the best models were
  tied (two for latency, four for the time to first token), and the rule then prefers the model that
  holds up better on a base model it has never seen.  Both times that is the hybrid; for the time to
  first token its formula is just a fixed cost plus the time to read the prompts.
* **Time to first token is the harder target**, because part of it depends on what the server did
  right before the request (see [Limitations](#limitations-and-next-steps)).

What else the notebook shows:

* **Generalisation.**  For a new quantization of a benchmarked base model the errors are 10.7 %
  (latency) and 15.2 % (time to first token), for a base model that was never benchmarked 17.7 % and
  27.5 %.
* **What drives the times.**  For latency: output tokens, prompt tokens, model size and concurrency,
  in this order.  For the time to first token the prompt length dominates, and the output length
  has no influence at all, because that model never sees it.  The mechanistic part of
  the latency model reads like a cost sheet: 0.19 ms per prompt token and GB of weights, and 1.5 ms
  plus 2.5 ms per GB of weights for every decoding step, which serves the whole batch.
* **Concurrency.**  Eight requests together produce 4.1 to 5.6 times the output of a single request,
  while each of them receives its tokens 1.4 to 2.0 times more slowly.
* **Features matter more than the algorithm.**  For latency, XGBoost reaches 27 % on the raw inputs
  and 13.5 % with "amount of work" features; the mechanistic formula with a learned correction
  reaches 7.0 % (cross-validated, before tuning).
* **Quantization does not simply mean "fewer bits, faster".**  For a single request, the `Q4_K_M`
  file decodes fastest in each of the five base models above one billion parameters; in the three
  that also have a `Q3_K_M` file, it is faster than that smaller file too.  The notebook makes this
  comparison for single requests only (section 3.4).

## Repository layout

```
├── README.md
├── LICENSE                   MIT license for the code and the trained model
├── notebook.ipynb            data checks, EDA, model comparison, tuning, selection, feature importance
├── train.py                  trains the selected model and writes models/latency_model.joblib
├── predict.py                FastAPI prediction service
├── model_config.json         model family + hyper-parameters selected in the notebook, read by train.py
├── perf_predictor/           shared code used by the notebook, train.py and predict.py
│   ├── data.py               raw CSV -> cleaned table with one row per batch
│   ├── features.py           feature engineering (identical at training and serving time)
│   ├── modeling.py           metrics, grouped validation, model families
│   ├── explain.py            per-prediction explanations (SHAP values of the trees, terms of the formula)
│   ├── evaluation.py         error per held-out request shape, bootstrap intervals, paired comparison of two models
│   └── activity.py           store of recent requests (memory or DynamoDB) and the drift index of the live panel
├── models/                   trained model, its evaluation numbers and the comparison of all model families
├── data/
│   ├── README.md             data dictionary and collection method
│   ├── LICENSE               CC BY 4.0 license for the benchmark data
│   ├── raw/                  the benchmark (committed)
│   └── experiments/          side experiments on measurement conditions (threads, noisy neighbours, slot layout, prompt cache)
├── benchmark/                the tools that produced the data; the notebook and train.py read only models.json (the list of model files) from it
├── docs/img/                 screenshots of the two pages, shown at the top of this README
├── web/                      the web page and the dashboard served by predict.py (plain HTML and JavaScript)
├── monitoring/               drift.py: input drift (PSI) and prediction quality on fresh measurements
├── experiments/              track_mlflow.py (model comparison in MLflow), calibration.py (measurements a new model needs), model_checks.py (batch tail, output length, spread over base models)
├── scripts/                  build_dashboard_data.py (writes web/dashboard.json), release_gate.py, check_live_parity.py, check_live_service.py, alert_drill.py
├── tests/                    unit tests, API contract tests, model quality gate
├── deploy/                   AWS CloudFormation template, deploy / teardown scripts, smoke test
├── Dockerfile
├── pyproject.toml, uv.lock   dependencies (managed with uv)
├── requirements.txt          the same dependencies for pip users, exported from uv.lock
└── .github/workflows/        ci.yml (lint, tests, retrain, release gate, Docker build + smoke test), monitor.yml, retrain.yml
```

## Run it locally

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/) (it installs the right
Python version by itself).  No GPU and no LLM are needed: the benchmark data is in the repository.

```bash
git clone https://github.com/xulinxi/llm-inference-performance-predictor.git
cd llm-inference-performance-predictor
```

### 1. Install the dependencies into a virtual environment

```bash
uv sync
```

This creates the virtual environment `.venv` with Python 3.12 and exactly the package versions
pinned in `uv.lock`.  Either activate it,

```bash
source .venv/bin/activate
```

or leave it inactive and prefix every command with `uv run`, as the examples below do.

<details>
<summary>Without uv (plain venv + pip)</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run the commands below without the `uv run` prefix.
</details>

### 2. Look at the analysis

```bash
uv run jupyter lab notebook.ipynb
```

The notebook is committed with all its outputs.  To execute it again from top to bottom
(about 5 minutes, mostly hyper-parameter tuning):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebook.ipynb
```

### 3. Train the model

```bash
uv run python train.py
```

This rebuilds the modelling table from `data/raw/requests.csv`, evaluates the selected model once
more (cross-validation and test shapes), trains it on all data and writes
`models/latency_model.joblib` and `models/metrics.json`.  It takes about 4 seconds.

It prints a test error of 5.8 % (latency) and 11.3 % (time to first token) on macOS.  On Linux, where
CI retrains the model, they differ in the second decimal (5.81 % and 11.33 % against 5.82 % and 11.29 %
in the run of 29 December 2026): the same data and settings do not give bit-identical boosted trees on
every platform.  The tests allow for differences of this size.

### 4. Start the prediction service

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 8080
```

and, in a second terminal:

```bash
curl -s http://localhost:8080/health
```

```bash
curl -s -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d '{"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800, "output_tokens": 150, "concurrency": 4}'
```

```bash
python3 deploy/smoke_test.py http://localhost:8080
```

Interactive API documentation is at <http://localhost:8080/docs>.

### 5. Run the tests

```bash
uv run pytest
```

## Docker

The image contains the service code, the locked dependencies and the trained model.  If the local
service from step 4 is still running, stop it first (Ctrl+C): the container uses the same port.

```bash
docker build -t llm-perf-predictor .
```

```bash
docker run --rm -p 8080:8080 llm-perf-predictor
```

Then test it exactly like the local service:

```bash
python3 deploy/smoke_test.py http://localhost:8080
```

The same image runs unchanged on AWS Lambda: the
[AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter) (one `COPY` line in the
`Dockerfile`) translates Lambda invocations into HTTP requests for the web server inside the container.
The service runs as an unprivileged user in the container and writes nothing to disk.

## Cloud deployment

The service is deployed on **AWS Lambda** as a container image, behind a public **Lambda function URL**.

**Live URL:** <https://oy7giqclabv3u7a7arbc33xpbu0vzcub.lambda-url.us-east-1.on.aws/>
(interactive documentation at
[`/docs`](https://oy7giqclabv3u7a7arbc33xpbu0vzcub.lambda-url.us-east-1.on.aws/docs)).  The
deployment is kept until the end of the peer review, 25 January 2027.

```bash
curl -s -X POST https://oy7giqclabv3u7a7arbc33xpbu0vzcub.lambda-url.us-east-1.on.aws/predict -H "Content-Type: application/json" -d '{"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800, "output_tokens": 150, "concurrency": 4}'
```

```json
{"ttft_ms":796.5,"latency_ms":1989.6,"decode_tokens_per_s":124.9,"throughput_tokens_per_s":301.6,"model":"qwen2.5-1.5b-instruct-q4_k_m.gguf","known_model":true,"warnings":[]}
```

Output of `python3 deploy/smoke_test.py <url>` after the deployment of 29 December 2026, 16:16 US
Eastern (this run met a warm container; the first request after a pause includes the cold start, about
4 to 6 seconds; the `/health` line is shortened here):

```text
GET  /health         174 ms  {'status': 'ok', 'trained_at': '2026-12-29T01:20:25-0500', 'models_in_catalog': 28, ...}
GET  /version        174 ms  model file c1d67d832fb4e4c5, build {'source': 'deploy/deploy.sh', 'commit': 'c788d2e60e2494973e97c9775c8652ec2e382d57', 'image_tag': '20261229-211547'}
GET  /models         219 ms  28 benchmarked model files
POST /predict        227 ms  {'model': 'Llama-3.2-1B-Instruct-Q8_0.gguf', 'prompt_tokens': 800, 'output_tokens': 150, 'concurrency': 4}
      -> {'ttft_ms': 595.0, 'latency_ms': 1496.2, 'decode_tokens_per_s': 165.3, 'throughput_tokens_per_s': 401.0, 'model': 'Llama-3.2-1B-Instruct-Q8_0.gguf', 'known_model': True, 'warnings': []}
POST /explain        200 ms  latency = 1938 ms baseline x 20 factors; largest: bits_per_weight x 0.77
GET  /               180 ms  web page, 13030 characters
GET  /dashboard      223 ms  web page, 20920 characters
GET  /dashboard.json 187 ms  numbers of the model trained 2026-12-29T01:20:25-0500
GET  /activity       174 ms  107 recent requests, stored in: DynamoDB table
POST /recommend      193 ms  {'prompt_tokens': 800, 'output_tokens': 150, 'concurrency': 4, 'max_latency_ms': 3000}
      -> recommended qwen2.5-1.5b-instruct-q8_0.gguf, 22 of 28 models meet the target
GET  /service        162 ms  12 API requests in 24 hours, 0 server errors, response time median 30.7 ms over 11; alerts: none
smoke test passed
```

`/version` names the model file (first characters of its SHA-256; the file in this repository is
`models/latency_model.joblib`) and the commit the image was built from.  A commit that only changes
the documentation does not redeploy, so the live commit can be older than the head of `main`; the
model file is the same.

Why Lambda: the model is small and predictions take milliseconds, the traffic is sporadic, and Lambda
scales to zero, so the deployment costs practically nothing when nobody uses it (the only fixed cost is
a few cents per month for storing the image).  The URL is public, so what it can cost depends on how
often it is called.  `MAX_CONCURRENCY=5 ./deploy/deploy.sh` caps the number of concurrent executions
and with it the worst case.  The cap is off by default, because AWS only accepts it in accounts whose
concurrency quota leaves 100 executions unreserved, which new accounts often do not have.

Everything is defined in one CloudFormation stack, [`deploy/cloudformation.yaml`](deploy/cloudformation.yaml):

| resource | purpose |
|---|---|
| ECR repository | stores the container image (private; images are scanned on push; only the 3 newest are kept) |
| Lambda function | runs the image (arm64, 1 GB memory, 30 s timeout) |
| Lambda function URL | public HTTPS endpoint, no authentication, so that reviewers can call it |
| two Lambda permissions | allow anyone to invoke the function through its URL, and only through the URL |
| IAM role (GitHub deployments, optional) | lets the retraining workflow push an image and update the function code; only with `GITHUB_REPOSITORY` set |
| IAM role | lets the function write its own logs and add and read its own request records, nothing else |
| CloudWatch log group | function logs, kept for 14 days |
| DynamoDB table | the recent `/predict` requests behind the dashboard's live panel; billed per request, items expire after 30 days |

### Deploy it to your own AWS account

Requirements: an AWS account, the [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
with working credentials (`aws sts get-caller-identity` must succeed), and Docker.

```bash
./deploy/deploy.sh
```

The script creates the stack with the ECR repository, builds the image for arm64 and pushes it,
updates the stack with the Lambda function and its URL, prints the URL and runs the smoke test against
it.  Run it again after any change to deploy a new version.  Three optional environment variables
change the defaults: `AWS_REGION` (`us-east-1`), `SERVICE_NAME` (`llm-perf-predictor`, used for the
stack, the image repository and the function) and `MAX_CONCURRENCY` (no cap).

To delete everything again (function, URL, role, logs and the image repository with its images):

```bash
./deploy/teardown.sh
```

## API

| method and path | purpose |
|---|---|
| `GET /health` | liveness check; also says when the model was trained and which setup its predictions are valid for |
| `GET /models` | the model files the service knows by name, with their descriptors: 28 of the 29 benchmarked files (the duplicate that only served as a consistency check is left out) |
| `POST /predict` | latency estimate for one model and one request shape |
| `POST /explain` | the same estimate split into the factors that produce it (exact SHAP values of the boosted trees, as multipliers; for latency also the mechanistic formula term by term) |
| `POST /recommend` | all benchmarked models for a request shape and a latency target: predicted times, a `meets_target` flag and the recommended model |
| `GET /` | web page: prediction with its explanation, comparison of all models against a latency target, capacity and cost calculator |
| `GET /dashboard` | web page: model quality, what drives the predictions, monitoring, and a live panel with the most recent requests |
| `GET /activity` | the most recent `/predict` requests (at most 200) and their input drift against the training data |
| `GET /service` | service health: server errors and response time of the API requests of the last 24 hours, and the alerts they raise |
| `GET /version` | which model file (SHA-256) and which build are running; after an automatic deployment, the workflow run that built it |
| `GET /docs` | interactive OpenAPI documentation |

`POST /predict` takes either the name of a benchmarked model file (`model`) or, for a model that was
never benchmarked, its descriptors (`model_descriptor`).  `output_tokens` is the caller's assumption
about the answer length (`max_tokens` for the worst case); with the optional `output_tokens_low` the
answer also holds `latency_ms_low` for the short end of the range
([why](#what-is-known-before-a-request-runs)).  All times are means over the concurrent requests of a
batch.  Both `POST` endpoints return `warnings`
whenever an input is outside the range the models were trained on.  Above that range the tree models
stop growing with the input, so real times are probably longer than the estimate.

`decode_tokens_per_s` is derived from the difference of the two predictions.  It is `null` when
decoding makes up less than 30 % of the predicted latency: the difference is then too small compared
with the errors of the two predictions (notebook, section 6).  `POST /predict` then adds a warning
that says why; the candidates of `POST /recommend` show `null` without such a warning.  A request for
a single output token has no decoding speed, so the field is `null` there as well, without that
warning.

**A benchmarked model**

```bash
curl -s -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d '{"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800, "output_tokens": 150, "concurrency": 4}'
```

```json
{
  "ttft_ms": 796.5,
  "latency_ms": 1989.6,
  "decode_tokens_per_s": 124.9,
  "throughput_tokens_per_s": 301.6,
  "model": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
  "known_model": true,
  "warnings": []
}
```

**A range of answer lengths.**  The answer may be anything between 40 tokens and the request's `max_tokens` of 300:

```bash
curl -s -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d '{"model": "qwen2.5-1.5b-instruct-q4_k_m.gguf", "prompt_tokens": 800, "output_tokens": 300, "concurrency": 4, "output_tokens_low": 40}'
```

```json
{
  "ttft_ms": 796.5,
  "latency_ms": 3074.6,
  "decode_tokens_per_s": 131.3,
  "throughput_tokens_per_s": 390.3,
  "latency_ms_low": 1188.4,
  "model": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
  "known_model": true,
  "warnings": []
}
```

The request takes between 1.2 and 3.1 seconds, depending on how long the answer turns out to be.  The time to first token is the same as in the first example: it does not depend on the output length.

**A model that was never benchmarked**, described by seven numbers: `n_params_m`, `bits_per_weight` and `n_vocab` as llama-server reports them for the loaded file (`/v1/models`), the other four from the header of the model file.  `GET /docs` defines each of them, and `GET /models` shows the values of the benchmarked files.

```bash
curl -s -X POST http://localhost:8080/predict -H "Content-Type: application/json" -d '{"model_descriptor": {"n_params_m": 3821.1, "bits_per_weight": 4.9, "n_layer": 32, "n_embd": 3072, "n_ff": 8192, "n_head_kv": 32, "n_vocab": 32064}, "prompt_tokens": 800, "output_tokens": 150, "concurrency": 4}'
```

```json
{
  "ttft_ms": 1951.5,
  "latency_ms": 4887.1,
  "decode_tokens_per_s": 50.8,
  "throughput_tokens_per_s": 122.8,
  "model": "custom",
  "known_model": false,
  "warnings": [
    "this model file was not benchmarked; the estimate relies on its descriptors only",
    "n_params_m=3821.1 is outside the benchmarked range [361.82, 3212.75]",
    "n_vocab=32064 is outside the benchmarked range [49152, 256000]",
    "above the benchmarked range the tree models inside the estimators stop growing with the input, so real times are probably longer"
  ]
}
```

**Which model can answer this request within 3 seconds?**

```bash
curl -s -X POST http://localhost:8080/recommend -H "Content-Type: application/json" -d '{"prompt_tokens": 800, "output_tokens": 150, "concurrency": 4, "max_latency_ms": 3000}'
```

(answer shortened: the first 2 of 28 candidates; 22 of the 28 meet the target, and they come first)

```json
{
  "recommended": "qwen2.5-1.5b-instruct-q8_0.gguf",
  "candidates": [
    {
      "ttft_ms": 833.5,
      "latency_ms": 2049.9,
      "decode_tokens_per_s": 122.5,
      "throughput_tokens_per_s": 292.7,
      "model": "qwen2.5-1.5b-instruct-q8_0.gguf",
      "base_model": "qwen2.5-1.5b",
      "quant": "Q8_0",
      "n_params_m": 1777.09,
      "bits_per_weight": 8.502,
      "file_size_mib": 1806.8,
      "meets_target": true
    },
    {
      "ttft_ms": 803.4,
      "latency_ms": 2100.2,
      "decode_tokens_per_s": 114.9,
      "throughput_tokens_per_s": 285.7,
      "model": "qwen2.5-1.5b-q6_k.requant.gguf",
      "base_model": "qwen2.5-1.5b",
      "quant": "Q6_K",
      "n_params_m": 1777.09,
      "bits_per_weight": 6.565,
      "file_size_mib": 1396.3,
      "meets_target": true
    }
  ],
  "warnings": []
}
```

Invalid input (for example a concurrency above the 8 slots of the benchmarked server, a request
that does not fit into the 4096-token context, or a field the API does not know) is rejected with
HTTP 422 and a message that says why.  A request body above 16 KB is rejected with HTTP 413.

## Tests and CI

```bash
uv run pytest
```

| tests | what they protect |
|---|---|
| `tests/test_data.py`, `test_features.py`, `test_modeling.py` | cleaning rules, feature engineering, validation splits and every model family, on small synthetic data |
| `tests/test_benchmark_helpers.py` | the slot mapping of the benchmark harness |
| `tests/test_api.py` | the service contract: status codes, validation errors (unknown fields, NaN and infinity, oversized bodies), warnings, monotonic behaviour (longer answers and bigger models are slower); every explanation multiplies out to its prediction; the web pages are served and load nothing from other hosts |
| `tests/test_release_gate.py` | the release gate blocks a candidate that is worse on every request shape, passes one that is better, inside the noise or only negligibly worse, and gives no verdict when the test rows differ; the scheduled check alerts on an unhealthy service, on traffic outside the training range and on a live model that is not the committed one |
| `tests/test_parity.py` | the parity check of a deployment: passes for the model the service runs, fails for wrong expected values and for another model file |
| `tests/test_activity.py` | the request store: newest first, the DynamoDB item format, the request signature, errors of the store |
| `tests/test_service_health.py` | service health: every API request leaves one record whatever its outcome (answered, refused, exception inside the service), pages and read-only routes do not; the alert rules fire on server errors and on slow answers and stay quiet on refused requests, on too few requests and on first requests of a new process; the service and the daily check reach the same verdict |
| `tests/test_monitoring.py` | the drift checks: PSI on known distributions, and the report on the repository data raises its alert for split slots and for nothing else |
| `tests/test_model_quality.py` | a **quality gate**: the build fails if a retrained model is worse on unseen request shapes than the limits in the file |
| `tests/test_repository.py` | the repository is consistent: every file this README relies on exists, no document has unfinished text, the notebook is committed with the outputs of one complete run, and the shipped model is the one the notebook selected, with the same test error |

GitHub Actions (`.github/workflows/ci.yml`) installs the locked dependencies, checks that
`requirements.txt` is the export of `uv.lock`, runs the linter and the tests on the committed model,
runs the alert drill (below), prints the monitoring report, retrains the model from the committed data, runs the release gate
(the retrained model against the committed one), rebuilds the dashboard numbers and runs the tests
again (including the quality gate).  A second job builds the Docker image on arm64 and on amd64 and
runs the smoke test against the running container.

Two more workflows run on a schedule:

| workflow | when | what it does |
|---|---|---|
| `monitor.yml` | every day, and on request | calls `scripts/check_live_service.py` against the deployed service: fails, and GitHub then e-mails the repository owner, when the service is down, when it runs another model file than the committed one, when it answered too many of the API requests of the last 24 hours with a server error or too slowly ([service health](#service-health)), or when more than 20 % of the recent requests were outside the range the models were trained on |
| `retrain.yml` | when the benchmark data, the model configuration or the modelling code changes; monthly; on request | trains a candidate next to the committed model, runs the release gate against the committed model and against the model that is live, runs all tests on the candidate and keeps it as a build artifact; then deploys it and checks the live answers (see below), except on the monthly run |

**Release gate (`scripts/release_gate.py`).**  The headline errors are only known to about half a
percentage point (see the intervals under the results table), so "is the candidate worse?" cannot be
answered by comparing two such numbers.  The gate compares the two models request shape by request
shape instead: both were scored on the same 36 held-out shapes, their errors on a shape move
together, and the interval of the *difference* is several times narrower than the interval of either
error.  A candidate is blocked when, for either target, the difference is both real (the whole 95 %
interval of "candidate minus baseline", bootstrapped over shapes, is above zero) and relevant (more
than 5 % of the baseline's error).  The service publishes its per-shape errors in `/dashboard.json`,
so the gate can also compare against the model that is live.  If the test rows of the two sides
differ, for example after new benchmark data, the gate reports that the numbers are not comparable
instead of comparing them; the absolute limits of `tests/test_model_quality.py` still apply then.

Tried on three real trainings:

| candidate | latency MAPE | difference to the committed model (95 % interval) | verdict |
|---|---|---|---|
| the same configuration, retrained | 5.82 % | 0.00 | passed |
| half the trees (150 instead of 300) | 6.19 % | +0.37 points (+0.25 to +0.48) | blocked |
| 8 trees | 16.57 % | +10.75 points (+9.76 to +11.81) | blocked |

The gate also judged the one model change of this repository: when the models for the time to first
token lost the output-length features, the paired comparison against the model then in service gave
11.29 % against 12.67 %, a difference of -1.38 points with an interval of -2.27 to -0.55, entirely
below zero: an improvement that is not noise.

The middle row of the table is the point of the pairing: 6.19 % lies inside the interval of the committed model's
own error (5.3 to 6.4 %), so two separate numbers could not tell the models apart, while the paired
comparison shows a small but consistent loss.  Two limits: the held-out shapes serve both this
decision and the numbers in this README, so after many gated releases they would no longer be an
untouched test set; and the gate has blocked candidates only in these trials, never in a real run.

**Continuous deployment.**  When a candidate has passed the gate and the tests, and the run was
started by a change of the data or of the code that determines the model (or by hand with "deploy"
ticked), the `deploy` job of `retrain.yml` builds the image with the candidate, updates the Lambda
function and runs two checks against the live URL: the smoke test (does it answer sensibly) and a
parity check, [`scripts/check_live_parity.py`](scripts/check_live_parity.py) (does it answer with
exactly the model that was just built: the hash of the model file and the answers to six fixed
requests, compared with the values computed in the job).  If either fails, the previous image is put
back and checked again.  This path was exercised on purpose on 29 December 2026
([run 52526614268](https://github.com/xulinxi/llm-inference-performance-predictor/actions/runs/52526614268),
red by design): with the workflow input `rollback_drill` the parity check compares against deliberately
wrong expected answers.  The model hashes matched, the six answers did not ("PARITY FAILED: 12
problem(s)"), the job put the previous image back, and the service again reported the model file it had
before the deployment; a parity check from my machine afterwards passed.  There are no AWS keys
in GitHub: the job exchanges its GitHub identity token (OIDC) for one-hour credentials of a role that
only this repository's `main` branch can assume, and that role can push to the one image repository
and update the code of the one function, nothing else (`GitHubDeployRole` in
[`deploy/cloudformation.yaml`](deploy/cloudformation.yaml)).  To set it up in your own account:

```bash
# the repository exactly as GitHub writes it into its identity tokens ("owner/name", or "owner@id/name@id")
SUBJECT="$(gh api repos/<owner>/<repository>/actions/oidc/customization/sub --jq .sub_claim_prefix)"
GITHUB_REPOSITORY="${SUBJECT#repo:}" CREATE_GITHUB_OIDC_PROVIDER=true ./deploy/deploy.sh
gh secret set AWS_DEPLOY_ROLE_ARN --body "$(aws cloudformation describe-stacks --stack-name llm-perf-predictor \
  --query "Stacks[0].Outputs[?OutputKey=='GitHubDeployRoleArn'].OutputValue" --output text)"
```

Limits of the automation, on purpose or not yet done:

* The monthly run stops at "candidate ready": with unchanged data it would only swap the live model
  for an equivalent one.
* There is no manual approval between the gate and the deployment.  That is a choice: the point of
  the pipeline is that the gate, the two live checks and the rollback protect the service, and only
  the repository owner can push to `main`.  A team would add a protected GitHub environment with a
  required reviewer to the `deploy` job (the role's trust condition then names the environment).
* The workflow does not commit the candidate.  After an automatic deployment the live model is newer
  than `models/` in this repository.  `GET /version` of the service names the workflow run that built
  it, the candidate is kept as a build artifact for 30 days, and `monitor.yml` fails every day until
  the model that is live and the model that is committed are the same file again.  At the time of
  writing they are: the service runs the committed model, and the numbers in this README are its
  numbers.
* The third-party actions are pinned to commit hashes, because the `deploy` job can obtain AWS
  credentials.
* `monitor.yml` watches the service (is it up, does it answer without server errors and fast enough)
  and the inputs.  It reports the PSI of the recent requests but does not fail on it by default,
  because a demo that people try by hand never looks like the benchmark's request mix, and it cannot
  judge prediction quality, which needs measured times.

## Web page, dashboard, explanations, monitoring, experiment tracking

These parts go beyond what the course asks for.  They are the pieces a prediction service needs once
people other than its author use it.

**Web page (`GET /`).**  A form for one prediction with its explanation, a table of all 28 model files
against a latency target, and a capacity and cost calculator: for concurrency 1 to 8 it shows latency,
throughput, requests per minute and the price of a million output tokens at an hourly machine price
you enter.  The page is plain HTML and JavaScript in [`web/`](web/), calls the JSON endpoints of the
same service and loads nothing from other hosts, so it runs unchanged on Lambda.

**Explanations (`POST /explain`).**  Both shipped models end in boosted trees on a log scale, so every
estimate is a baseline multiplied by one factor per feature.  The factors are the exact SHAP values
of the trees (XGBoost computes them itself, no extra library), turned into multipliers: 1.10 means
"10 % longer than the average training request would suggest".  The answer also contains the
mechanistic formula term by term, in milliseconds: fixed cost, reading the prompts, decoding steps
and writing the tokens for latency; for the time to first token only the first two, the other two
are zero by construction.  A test checks that baseline times factors equals the prediction.

**Dashboard (`GET /dashboard`).**  Test error and measurement noise, all model families side by side,
mean absolute SHAP value per feature, the two monitoring checks below, the service health and the
live panel.  Its numbers are in
`web/dashboard.json`, written by `uv run python scripts/build_dashboard_data.py` from the trained
model, the notebook's model comparison and the benchmark data.

**Live panel (`GET /activity`).**  The last section of the dashboard is not static: every answered
`/predict` request is stored (time, request shape, model, estimate; nothing about the caller) and the
panel shows how many there were, which models were asked for, and the PSI of the last 200 requests
against the training data.  Locally the requests live in memory.  On AWS they go to a DynamoDB
table, because a Lambda process lives for minutes and several run side by side.  The two DynamoDB
calls are signed HTTPS requests written with the standard library
([`perf_predictor/activity.py`](perf_predictor/activity.py)): the AWS SDK would add about 80 MB to
the image and to every cold start.  If the table does not answer, the prediction is still returned.

<a id="service-health"></a>
**Service health (`GET /service`).**  The checks above ask whether the *model* is still valid.  This
one asks whether the *service* works: did it answer, and how fast.  A middleware in
[`predict.py`](predict.py) times every request to `POST /predict`, `/explain` and `/recommend` and
stores one record whatever the outcome: route, status code, response time, and whether it was the
first request of a new process.  That is the shape of the `http.server.request.duration` metric in
OpenTelemetry's HTTP conventions, a duration with the route and the status code attached (the
method is always POST here).  The records go to the same store as the live panel (a second
partition of the DynamoDB table), so this needs no new AWS resource, only one more small write per
API request.  The clock stops before that write, so the caller waits slightly longer than the
recorded time.  "Response time" is
the time this service needs to answer, tens of milliseconds, not the latency it predicts.

The dashboard shows the requests of the last 24 hours: how many, how many server errors, the 95th
percentile of the response time, and every stored request as a dot.  The same numbers raise the
alert of the daily check (`scripts/check_live_service.py`, `monitor.yml`):

| alert | rule | why this rule |
|---|---|---|
| server errors | 3 or more answers with a 5xx status in 24 hours; or, with 20 or more requests, more than 5 % of them | the service validates its input, so a 5xx is a defect or a failing dependency, never the caller's mistake; a count works when traffic is too low for a share to mean anything |
| slow answers | 95th percentile of the response time above 250 ms, over 20 or more requests | the first 23 requests the deployed service recorded (29 December 2026) took 31 ms in the median and 41 ms at the 95th percentile, 48 ms at most; the limit is six times that, far enough not to fire on an ordinary slow moment and close enough to catch a dependency that starts to hang |

What does *not* alert, by design: a 4xx answer (the service refused an invalid request, which is it
working), a period with too few requests to state a share or a percentile, and the first request of
a new process (shown as a ring in the chart, left out of the percentile).  The monitor's own
requests and the pages are not counted as traffic.

*Does the alert fire?*  The forced alert of `monitor.yml` proves that a failed check reaches a
person.  The alert drill proves that the check fails when it should.  It starts the service on the
local machine three times, sends each one 40 requests and runs the daily check against it; the
faults are put into the drill's own process, the service has no switch that makes it fail:

```bash
uv run python scripts/alert_drill.py
```

```text
== healthy: 40 requests, answers by status {200: 40}; check exit code 0, expected 0: as expected
   * 40 API requests in the last 24 hours: 0 answered with a 5xx status, 0 refused with a 4xx status
   * response time over 39 requests: median 1.9 ms, 95th percentile 2.3 ms (limit 250 ms)
== failing: 40 requests, answers by status {200: 32, 500: 8}; check exit code 1, expected 1: as expected
   * ALERT: 40 API requests in the last 24 hours: 8 answered with a 5xx status, 0 refused with a 4xx status (limits: fewer than 3, and at most 5% of 20 or more requests)
   * response time over 39 requests: median 2 ms, 95th percentile 4 ms (limit 250 ms)
== slow: 40 requests, answers by status {200: 40}; check exit code 1, expected 1: as expected
   * ALERT: response time over 39 requests: median 314 ms, 95th percentile 317 ms (limit 250 ms)
   * 40 API requests in the last 24 hours: 0 answered with a 5xx status, 0 refused with a 4xx status
drill passed: the alert fires on server errors and on slow answers, and not on a healthy service
```

The drill runs in CI on every push.

*What the service health check cannot see.*  The records are written by the service, so a request
that never reaches it leaves none: one that the platform throttled, one that arrived while a new
instance failed to start, and one cut off at the platform's 30-second timeout.  Starting a new
instance (4.4 s in the one case timed on 29 December 2026) also happens before the service sees the request; the daily check
measures it from outside and prints it.  Closing this gap takes the platform's own metrics
(CloudWatch alarms on the function's errors, throttles and duration), which is not set up.  Two more
limits follow from the traffic of a demo, a handful of requests a day: the percentile is often not
stated at all, and an alert on how fast an error budget burns over two time windows (the usual way
to alert on a service level objective, from Google's SRE workbook) would be computed from too few
events to mean anything, so the rules above are plain counts and shares.

**Monitoring (`monitoring/drift.py`).**

```bash
uv run python -m monitoring.drift                        # both checks on the data in this repository
uv run python -m monitoring.drift --requests log.jsonl   # input drift of logged /predict requests
```

* *Input drift.*  The population stability index (PSI) of prompt tokens, output tokens, concurrency
  and model size, in a window of requests against the training data.  The service writes one JSON
  line per `/predict` request to its log (request shape, model, estimate), which is what
  `--requests` reads.  On the 2,012 batches of the first, discarded benchmark sweep every PSI is
  below 0.02; on a simulated window with three times longer prompts it is 1.6 for prompt tokens.
* *Prediction quality.*  The error of the shipped model on measurements it was not trained on, with
  an alert when it is more than twice the test error:

  | measurements | batches | latency error | TTFT error | |
  |---|---|---|---|---|
  | slot experiment, adjacent slots (the trained setup) | 108 | 7.2 % | 15.4 % | ok |
  | slot experiment, other slot layouts, batch in one group | 153 | 7.7 % | 15.0 % | ok |
  | slot experiment, batch split into groups | 63 | 39.6 % | 22.8 % | alert |
  | first sweep (server-chosen slots), batch in one group | 1,788 | 9.5 % | 14.4 % | ok |
  | first sweep, batch split into groups | 188 | 35.5 % | 18.7 % | alert |

  The alerts are real.  When llama-server puts a batch into non-adjacent slots it decodes the groups
  one after another (notebook, section 2.4), and latency leaves what the model was trained on.  The
  inputs of those requests look normal, so no input statistic can see it: only a check against
  measured times does.  That is why the monitor has both checks.

**Experiment tracking (`experiments/track_mlflow.py`).**

```bash
uv run --with "mlflow>=3,<4" python experiments/track_mlflow.py
uv run --with "mlflow>=3,<4" mlflow ui --backend-store-uri sqlite:///mlruns.db
```

Logs one MLflow run per target and model family (8 families with default settings plus the two tuned,
shipped configurations: 18 runs) with hyper-parameters, grouped cross-validation error, test error,
fit time, the git commit and a hash of the data.  It takes about a minute and writes nothing into
`models/`.  MLflow is pulled in with `--with` and is not a dependency of the service or the tests.
The notebook remains the record of how the shipped models were selected.

## Limitations and next steps

* **One machine.**  All numbers come from one Apple M4 Max with llama.cpp's Metal backend.  The
  method carries over to other hardware, the numbers do not: on another machine the benchmark has to
  be run again (`data/README.md` says how), ideally with hardware descriptors as additional features.
* **The output length is an input, not a prediction.**  See
  [what is known before a request runs](#what-is-known-before-a-request-runs).
* **Means over a batch, not the slowest request.**  Both targets are means over the concurrent
  requests of a batch.  For latency that is harmless: the slowest request of a batch finishes at most
  1 % later than the mean in 95 % of the 2,352 batches with more than one request.  For the time
  to first token it is not: the median ratio of slowest to mean is 1.01, but in 24 % of the
  batches the slowest request waits more than 20 % longer than the mean, and in 5 % more than
  60 % longer.  A `max_ttft_ms` target in `POST /recommend` is therefore a target for the mean; for
  a per-request guarantee the model would have to be trained on the slowest request of each batch
  (the column exists in the data).
* **The estimate of the time to first token does not depend on the output length, by construction.**
  The first token is produced before any output exists, so the models for this target are built
  without the 6 features that involve the output length.  This was not so in the first version: with
  those features the same model is slightly worse (13.7 % against 13.3 % cross-validated, 11.8 % against
  11.3 % on the test shapes), and its estimate moves by 5 % in the median, and by up to 54 %, when only
  the output length goes from 20 to 380 tokens.  The rule was introduced after a review, when the test
  shapes had already been scored once (first version: plain XGBoost on all features, 12.7 %); the
  reason is the physics, and the model selection was repeated with its unchanged rule
  (notebook, section 5.2).
* **No model is hidden by the mean.**  Per base model the test error is between 4.6 and 7.9 %
  for latency and between 9.4 and 17.8 % for the time to first token (worst: `smollm2-1.7b`).
  These three checks are in [`experiments/model_checks.py`](experiments/model_checks.py).
* **Nobody tells the service how long a request really took.**  The service stores requests and
  estimates, not measured times, so in production only the inputs can be monitored (drift), not the
  accuracy.  Prediction quality is checked offline on fresh measurements (`monitoring/drift.py`).
* **Small models only.**  The largest benchmarked model has 3.2 billion parameters, the smallest 0.36.
* **Synthetic load.**  A batch consists of identical requests that arrive at the same instant.  Real
  traffic mixes request shapes and arrival times; modelling queueing on top of these predictions is the
  natural next step.
* **Adjacent slots.**  llama-server can only batch requests that sit in slots with consecutive ids.
  The benchmark pins request *i* to slot *i*, so the predictions describe requests that share one
  forward pass per token.  A server that chooses its slots itself (the default: least recently used)
  ends up with scattered slots some of the time (19 % of the batches with 2 or 4 requests in a first,
  unpinned benchmark run), and generation is then 1.7 to 3 times slower (notebook, section 2.4).  To
  get the predicted numbers in production, pin `id_slot` in the request or start the server with no
  more slots than there are concurrent requests.
* **What the server did just before is not an input.**  Slot layout is the largest reason why two
  measurements of the same request differ, but not the only one.  Two more were found and measured
  (notebook, section 2.6), and a caller cannot know either of them in advance:
  * llama-server keeps a host-memory prompt cache (`--cache-ram`, 8 GiB by default).  Before it starts
    on new requests, it saves what its slots still hold from the previous ones.  The wait depends on
    the *previous* batch, not on the current one (median 4.3 ms and 90th percentile
    21.7 ms in the benchmark, but 81 ms in the median after a batch that left more than
    1 GB of state, and up to 2.0 s in single cases) and is part of the measured time to
    first token.  The cache also costs memory, and more than its limit suggests: in the server runs
    that filled it, the memory footprint of the server ended a median 3.5 GB above "key/value cache +
    8 GiB".  A deployment that never reuses prompts can switch the cache off with `--cache-ram 0`: in
    a control experiment that removed the wait and about two thirds of the footprint.
  * In the first seconds after a server start, requests are faster than later in the same run: by
    7 to 8 % in the first three seconds over all models, and in the first six seconds by 10 %
    (latency) and 20 % (time to first token) for the models above 2 billion parameters.  Why is not
    established.

  The benchmark shuffles the request shapes in every server run (the four runs that were measured
  again share one order), so both act as noise, not as bias.  They are part of the reason why two
  measurements of the same request differ about twice as much in the time to first token
  (8.9 % in the median) as in the latency (4.5 %).
* **Run-to-run shift.**  Two server runs of the same model file differ as a whole by
  2.0 % in the median and by more than 5.9 % in one case out of ten.
  These numbers describe the data as published: 4 of the 85 runs were faster or slower than both
  other runs of their file by a factor of 1.10 or more (9 to 23 %) and were measured again (see
  [data/README.md](data/README.md)).  That replacement helped the reported errors a little: trained
  on the benchmark as it was first measured, the models reach 6.1 % and 11.6 % on the same test
  shapes instead of 5.8 % and 11.3 % (notebook, section 6).  The recorded CPU load does not explain
  the shifts.  The temperature of the machine and other users of the GPU are not ruled out, and
  neither is an input of the model.  Test shapes never share a server run with training shapes, so
  the test error contains this shift, while the cross-validated error mostly does not.
* **Seven base models.**  That is enough to learn how latency depends on the request shape, but few
  for learning how it depends on the architecture.  For a base model that was never benchmarked the
  error grows to 17.7 % (latency) and 27.5 % (time to first token), for a new quantization of a known
  base model to 10.7 % and 15.2 % (notebook, section 7).  A few measurements of the new model repair
  much of this, see the calibration experiment below.
* **No extrapolation.**  The tree models stop growing above the benchmarked ranges (prompts up to
  about 3000 tokens, outputs up to about 380, models up to 3.2 billion parameters), so estimates
  beyond them are probably too low.  The service answers anyway and says so in its `warnings`.
* **Speed only.**  The project predicts how fast a model answers, not how well.  A router would
  combine these predictions with a quality score per model.

### Calibration: what a few measurements of a new model buy

The largest error above is for a base model the benchmark has never seen.  A new model can be
measured, though, and a handful of requests takes seconds, so the practical question is how many
measurements it needs.  [`experiments/calibration.py`](experiments/calibration.py) answers it with the
existing data: each of the 7 base models is held out in turn, the two shipped model configurations
are trained on the 72 training request shapes of the other 6, and for every file of the held-out
model the predictions are corrected with *k* of its measured batches and scored on its 36 test
request shapes.  Those shapes are used neither for training nor for the correction, so both the
model and the request shapes are new.  The correction is one factor per model file, the median ratio
of measured to predicted time.  Each case is repeated with 30 random draws of the *k* batches.

Mean error (MAPE) on unseen request shapes of an unseen base model, by number of measured batches:

| target | 0 | 1 | 2 | 3 | 5 | 10 | 20 | benchmarked models |
|---|---|---|---|---|---|---|---|---|
| latency | 17.8 % | 13.1 % | 11.4 % | 10.7 % | 10.1 % | 9.5 % | 9.2 % | 5.8 % |
| time to first token | 27.5 % | 23.9 % | 17.3 % | 15.5 % | 14.7 % | 13.5 % | 13.1 % | 11.3 % |

![calibration curve](docs/img/calibration.png)

The column 0 repeats the leave-one-base-model-out check of the notebook (17.7 % and 27.5 %) with a
slightly different protocol: here the error is averaged per model file and only over the test shapes.

What this shows:

* **Five measured batches cut the error by about 40 %**: latency from 17.8 % to 10.1 %, time to
  first token from 27.5 % to 14.7 %.  Most of the gain comes from the first two or three.
* **The curve flattens after about ten, and a gap to the benchmarked models remains**: 9.2 % against
  5.8 % for latency and 13.1 % against 11.3 % for time to first token with 20 batches.  One factor
  fixes the overall speed of a new model, not how its speed depends on the request shape.
* **A second parameter does not help at this size.**  Fitting a slope as well (a line in log-log space)
  is worse with 5 batches (11.4 % against 10.1 % for latency, 18.0 % against 14.7 % for time to first
  token) and about the same with 20 (9.3 % against 9.2 %, 12.8 % against 13.1 %): with few points the extra freedom fits noise.
* It does not help every model.  `llama-3.2-3b` is already predicted within 7.5 % without any
  measurement, and five noisy measurements leave it at 8.1 %.
  The numbers per base model are in
  [`experiments/calibration_results.json`](experiments/calibration_results.json).

This is the "estimate first, then correct with a few measurements" recipe of profiling-based
performance predictors (see [Related work](#related-work)), tested here on held-out models.  It is an
offline experiment: the service does not accept calibration measurements yet.  Limits: 7 base models
on one machine, and the calibration batches come from the same benchmark run as the scored ones.

```bash
uv run python experiments/calibration.py     # a few seconds; rewrites the results file and the figure
```

## Related work

Predicting LLM inference performance is an active area with far larger systems than this project.
The list places the project; the errors quoted are the ones the authors report, on other hardware,
workloads and error definitions, so they cannot be ranked against the numbers above.

| Work | What it does | Difference to this project |
|---|---|---|
| [AIConfigurator](https://arxiv.org/abs/2601.06288), continued as NVIDIA [AISim](https://github.com/ai-dynamo/aisimulate) | predicts serving performance from a database of measured low-level operations and searches for a deployment configuration, without running the GPU | data-centre GPUs, several serving frameworks, multi-GPU; this project is one machine, measured end to end |
| [KernelSight-LM](https://arxiv.org/abs/2606.28565) | a simulator whose kernel model is an analytical (roofline) estimate with a learned efficiency term; a second prediction tier calibrates on the target hardware | the closest in method to the hybrid model here; the calibration experiment above tests the same second step for new *models* instead of new GPUs |
| [WattGPU](https://arxiv.org/abs/2607.02391) | predicts power draw and inter-token latency from public model metadata and GPU specifications only, evaluated on GPUs and models left out of training | generalizes across hardware, which this project cannot: it has one machine |
| [Vidur](https://arxiv.org/abs/2405.05465) | a simulator of an LLM serving cluster, including request arrivals and scheduling | models queueing; here all requests of a batch start together |
| [Predicted-latency routing in GKE Inference Gateway](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/use-predicted-latency-based-routing) and [llm-d](https://llm-d.ai/blog/predicted-latency-based-scheduling-for-llms) | a latency model trained online on live server state (queue, running requests, cache) picks the server for each request | the prediction drives a decision and learns from the measured result; this service predicts from the request and the model file only and never sees the real duration |

What this project adds is small and specific: a benchmark measured and validated by hand (the slot
layout finding, the noise floor), an honest split by request shape and by base model, and a
quantified answer to "how many measurements does a new model need".  Two ideas from the work above
that it does not have yet would be the next steps: the state of the server (queue, running requests)
as an input, and feeding measured durations back to check the predictions.

## License

The code and the trained model are released under the [MIT License](LICENSE).  The benchmark data in
`data/` is released under [CC BY 4.0](data/LICENSE): use it for anything, with credit.  The model files
that were benchmarked are not redistributed here and keep their own licenses.
