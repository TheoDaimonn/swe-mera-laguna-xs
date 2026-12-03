#!/usr/bin/env bash
# Starts vLLM with one data-parallel replica per visible GPU, so the same image
# works whether the evaluator exposes one or several 96 GB cards.
set -euo pipefail

gpus="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d '[:space:]')"
if [[ -z "$gpus" || "$gpus" -lt 1 ]]; then
    gpus=1
fi
echo "serve.sh: ${gpus} GPU(s) visible, starting vLLM with --data-parallel-size ${gpus}"

exec vllm serve "$@" --data-parallel-size "$gpus"
