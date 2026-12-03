ARG VLLM_VERSION=0.31.0
FROM vllm/vllm-openai:v${VLLM_VERSION}

ENV FLASHINFER_CUDA_ARCH_LIST=12.0a \
    HF_HOME=/opt/huggingface

# Bake the model weights into the image so the runtime does not download them.
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Qwen/Qwen3.8-27B-FP8', revision='c3a462cc3d38cf351f3b26cbd763469eeb74ef81', local_dir='/models/Qwen3.8-27B-FP8')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY serve.sh /usr/local/bin/serve.sh
RUN chmod +x /usr/local/bin/serve.sh

EXPOSE 8000

ENTRYPOINT ["/usr/local/bin/serve.sh"]
CMD ["/models/Qwen3.8-27B-FP8", "--host", "0.0.0.0", "--port", "8000", "--api-key", "dummy", "--served-model-name", "qwen38-27b-fp8", "--attention-backend", "flashinfer", "--block-size", "256", "--enable-prefix-caching", "--enable-prompt-tokens-details", "--kv-cache-dtype", "fp8", "--max-model-len", "131072", "--max-num-seqs", "64", "--limit-mm-per-prompt", "{\"image\": 0, \"video\": 0}", "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--default-chat-template-kwargs", "{\"enable_thinking\": false}", "--trust-remote-code"]
