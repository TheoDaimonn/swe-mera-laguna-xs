ARG VLLM_VERSION=0.31.0
FROM vllm/vllm-openai:v${VLLM_VERSION}

ENV FLASHINFER_CUDA_ARCH_LIST=12.0a \
    HF_HOME=/opt/huggingface

# Bake the model weights into the image so the runtime does not download them.
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='ornith-ai/Ornith-1.5-122B-NVFP4', revision='f049036f794622db10bb69855bf9819207334626', local_dir='/models/Ornith-1.5-122B-NVFP4')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY serve.sh /usr/local/bin/serve.sh
RUN chmod +x /usr/local/bin/serve.sh

EXPOSE 8000

# 77.7 GB of weights on a 96 GB card: raise memory utilization so the KV cache
# keeps ~12 GB; the hybrid linear-attention layout needs little KV per token.
ENTRYPOINT ["/usr/local/bin/serve.sh"]
CMD ["/models/Ornith-1.5-122B-NVFP4", "--host", "0.0.0.0", "--port", "8000", "--api-key", "dummy", "--served-model-name", "ornith-1.5-122b-nvfp4", "--attention-backend", "flashinfer", "--block-size", "256", "--enable-prefix-caching", "--enable-prompt-tokens-details", "--kv-cache-dtype", "fp8", "--gpu-memory-utilization", "0.95", "--max-model-len", "131072", "--max-num-seqs", "32", "--limit-mm-per-prompt", "{\"image\": 0, \"video\": 0}", "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml", "--default-chat-template-kwargs", "{\"enable_thinking\": false}", "--trust-remote-code"]
