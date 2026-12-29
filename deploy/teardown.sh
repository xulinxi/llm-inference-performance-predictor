#!/usr/bin/env bash
# Delete everything deploy.sh created (the stack owns the ECR repository and its
# images, the Lambda function and its URL, the IAM role, the log group and the
# DynamoDB table of the dashboard's live panel).
#
#   ./deploy/teardown.sh
#
# Uses the same AWS_REGION and SERVICE_NAME as deploy.sh.
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
SERVICE="${SERVICE_NAME:-llm-perf-predictor}"

aws cloudformation delete-stack --region "$REGION" --stack-name "$SERVICE"
aws cloudformation wait stack-delete-complete --region "$REGION" --stack-name "$SERVICE"
echo "stack $SERVICE deleted"
