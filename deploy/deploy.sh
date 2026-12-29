#!/usr/bin/env bash
# Build the image, push it to Amazon ECR and (re)deploy the Lambda function.
#
#   ./deploy/deploy.sh
#
# Requirements: AWS CLI v2 with working credentials, Docker running, a trained
# model in models/latency_model.joblib.  Everything is created by one
# CloudFormation stack; ./deploy/teardown.sh removes it again.
#
# Optional environment variables:
#   AWS_REGION        region to deploy to (default us-east-1)
#   SERVICE_NAME      name of the stack, the image repository and the function (default llm-perf-predictor)
#   MAX_CONCURRENCY   upper limit for concurrent executions of the public function (default -1: no limit)
#   GITHUB_REPOSITORY also create the role that lets this repository's retraining workflow deploy
#                     (default: none).  The value is the repository as GitHub writes it into its identity
#                     tokens: the output of
#                       gh api repos/OWNER/NAME/actions/oidc/customization/sub --jq .sub_claim_prefix
#                     without the leading "repo:" ("owner/name", or "owner@id/name@id" for newer
#                     repositories).  Add CREATE_GITHUB_OIDC_PROVIDER=true if the AWS account has no
#                     identity provider for GitHub Actions yet.
set -euo pipefail

cd "$(dirname "$0")/.."
REGION="${AWS_REGION:-us-east-1}"
SERVICE="${SERVICE_NAME:-llm-perf-predictor}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:--1}"
GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-}"
CREATE_GITHUB_OIDC_PROVIDER="${CREATE_GITHUB_OIDC_PROVIDER:-false}"
TEMPLATE="deploy/cloudformation.yaml"
TAG="$(date -u +%Y%m%d-%H%M%S)"

case "$SERVICE" in
  ""|*[!a-z0-9-]*)
    # the same name is used for the stack, the image repository, the function, the role and the log group:
    # CloudFormation stack names take letters, digits and hyphens only, ECR repository names no upper case
    echo "SERVICE_NAME may only contain lowercase letters, digits and hyphens, got '$SERVICE'"; exit 1 ;;
esac

stack_status() {
  aws cloudformation describe-stacks --region "$REGION" --stack-name "$SERVICE" \
    --query "Stacks[0].StackStatus" --output text 2>/dev/null || echo MISSING
}

stack_output() {
  aws cloudformation describe-stacks --region "$REGION" --stack-name "$SERVICE" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}

test -f models/latency_model.joblib || { echo "models/latency_model.joblib is missing, run train.py first"; exit 1; }
aws sts get-caller-identity --query Account --output text >/dev/null \
  || { echo "the AWS CLI has no working credentials (try: aws login)"; exit 1; }

# 1. First deployment only: create the stack with just the ECR repository.
STATUS="$(stack_status)"
case "$STATUS" in
  ROLLBACK_COMPLETE|ROLLBACK_FAILED|REVIEW_IN_PROGRESS|DELETE_FAILED)
    # What is left of a stack whose creation failed.  CloudFormation only allows deleting it.
    echo "stack $SERVICE is in state $STATUS (an earlier creation failed) and cannot be updated."
    echo "Look at the reason in the CloudFormation console, run ./deploy/teardown.sh, then deploy again."
    exit 1 ;;
  MISSING)
    echo "==> creating stack $SERVICE (ECR repository only)"
    aws cloudformation deploy --region "$REGION" --stack-name "$SERVICE" --template-file "$TEMPLATE" \
      --capabilities CAPABILITY_NAMED_IAM --no-fail-on-empty-changeset \
      --parameter-overrides "ServiceName=$SERVICE" ;;
esac
REPOSITORY_URI="$(stack_output RepositoryUri)"
case "$REPOSITORY_URI" in
  *.dkr.ecr.*.amazonaws.com/*) ;;
  *) echo "stack $SERVICE (state $(stack_status)) has no image repository, got '$REPOSITORY_URI'"; exit 1 ;;
esac
IMAGE_URI="$REPOSITORY_URI:$TAG"

# 2. Build for Lambda's arm64 runtime and push.  Lambda does not accept the
#    multi-manifest images that BuildKit produces when provenance is enabled.
echo "==> building and pushing $IMAGE_URI"
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${REPOSITORY_URI%%/*}"
COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
[ -z "$(git status --porcelain 2>/dev/null)" ] || COMMIT="$COMMIT+local-changes"
printf '{"source": "deploy/deploy.sh", "commit": "%s", "image_tag": "%s"}\n' "$COMMIT" "$TAG" > build_info.json
trap 'rm -f build_info.json' EXIT
docker buildx build --platform linux/arm64 --provenance=false --tag "$IMAGE_URI" --push .

# 3. Create or update the Lambda function, its role, log group and public URL.
echo "==> deploying the service"
aws cloudformation deploy --region "$REGION" --stack-name "$SERVICE" --template-file "$TEMPLATE" \
  --capabilities CAPABILITY_NAMED_IAM --no-fail-on-empty-changeset \
  --parameter-overrides "ServiceName=$SERVICE" "ImageUri=$IMAGE_URI" "MaxConcurrency=$MAX_CONCURRENCY" \
    "GitHubRepository=$GITHUB_REPOSITORY" "CreateGitHubOidcProvider=$CREATE_GITHUB_OIDC_PROVIDER"

SERVICE_URL="$(stack_output ServiceUrl)"
echo "==> service URL: $SERVICE_URL"
echo "==> smoke test"
python3 deploy/smoke_test.py "$SERVICE_URL"
