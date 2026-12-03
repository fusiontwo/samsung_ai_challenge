# B2: SGLang BF16 weights + BF16 KV (official recommended image, digest-pinned).
FROM lmsysorg/sglang:v0.5.23-cu130@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
COPY entrypoint.sh /opt/submission/entrypoint.sh
RUN chmod +x /opt/submission/entrypoint.sh
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_DISABLE_USAGE_STATS=1
ENTRYPOINT ["/opt/submission/entrypoint.sh"]
