ARG VLLM_VERSION=0.31.0
FROM vllm/vllm-openai:v${VLLM_VERSION}

ENV FLASHINFER_CUDA_ARCH_LIST=12.0a \
    HF_HOME=/opt/huggingface

# Bake the model weights into the image so the runtime does not download them.
RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='poolside/Laguna-XS-2.1', revision='c5f36269bbdbd3f27fddc9a9f9dbae0cf2cf57db', local_dir='/models/Laguna-XS-2.1')"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY serve.sh /usr/local/bin/serve.sh
RUN chmod +x /usr/local/bin/serve.sh

EXPOSE 8000

# generation_config.json carries a DFlash speculative_config pointing at a repo
# that is not baked in; ignore it and let the agent send sampling explicitly.
ENTRYPOINT ["/usr/local/bin/serve.sh"]
CMD ["/models/Laguna-XS-2.1", "--host", "0.0.0.0", "--port", "8000", "--api-key", "dummy", "--served-model-name", "laguna-xs-2.1", "--generation-config", "vllm", "--enable-prefix-caching", "--enable-prompt-tokens-details", "--kv-cache-dtype", "fp8", "--max-model-len", "131072", "--max-num-seqs", "64", "--reasoning-parser", "poolside_v1", "--enable-auto-tool-choice", "--tool-call-parser", "poolside_v1", "--default-chat-template-kwargs", "{\"enable_thinking\": false}", "--trust-remote-code"]
