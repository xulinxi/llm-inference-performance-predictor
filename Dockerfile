# Prediction service image.  The same image runs
#   * locally:        docker run -p 8080:8080 llm-perf-predictor
#   * on AWS Lambda:  the Lambda Web Adapter (one COPY line below) forwards Lambda
#                     invocations to the web server, so no Lambda-specific code is needed.

# ---- stage 1: install the locked dependencies into /app/.venv
FROM python:3.12-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.7.19 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

# ---- stage 2: runtime image with the code and the trained model
FROM python:3.12-slim
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 /lambda-adapter /opt/extensions/lambda-adapter
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY perf_predictor ./perf_predictor
# build_info.json is written by the deployment (which commit, which workflow run); absent in a plain build
COPY predict.py build_info.jso[n] ./
COPY web ./web
COPY models/latency_model.joblib ./models/latency_model.joblib
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8080 \
    AWS_LWA_READINESS_CHECK_PATH=/health
# The service needs no write access and no privileges.  (AWS Lambda runs the image as its own
# unprivileged user in any case; this line is for every other place the image runs.)
RUN useradd --system --uid 10001 --no-create-home app
USER app
EXPOSE 8080
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8080"]
