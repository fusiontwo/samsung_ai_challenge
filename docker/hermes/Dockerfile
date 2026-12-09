# HERMES submission image. Base pinned by digest (linux/amd64 manifest of vllm/vllm-openai:v0.34.0,
# index sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1).
FROM vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484

# Our package only (no deps: everything comes from the base image). Installs the vLLM plugin entry point.
COPY pyproject.toml /opt/hermes/src-pkg/pyproject.toml
COPY src /opt/hermes/src-pkg/src
RUN python3 -m pip install --no-deps --no-build-isolation --no-cache-dir /opt/hermes/src-pkg \
 && python3 -c "from importlib.metadata import entry_points as e; assert any(p.name=='hermes' for p in e(group='vllm.general_plugins'))"

# KVX CPU attention library (src/hermes/csrc/kvx_cpu_attn.cpp): fixed ISA flags (Zen3 = AVX2/FMA/F16C, no AVX-512),
# never -march=native (built on the dev host, runs on the evaluator), no fast-math.
RUN mkdir -p /opt/hermes/lib && g++ -O3 -mavx2 -mfma -mf16c -fPIC -shared -std=c++17 -I/usr/local/cuda/include \
      /opt/hermes/src-pkg/src/hermes/csrc/kvx_cpu_attn.cpp -L/usr/local/cuda/lib64 -lcudart -lpthread \
      -o /opt/hermes/lib/libkvx.so
# EMB-SO stream-ordered embedding gather (src/hermes/csrc/emb_gather.cpp): plain C++ (memcpy), no ISA flags.
RUN g++ -O3 -fPIC -shared -std=c++17 -I/usr/local/cuda/include /opt/hermes/src-pkg/src/hermes/csrc/emb_gather.cpp \
      -L/usr/local/cuda/lib64 -lcudart -lpthread -o /opt/hermes/lib/libembso.so

COPY configs/production /opt/hermes/configs/production
COPY docker/hermes/entrypoint.sh /opt/hermes/entrypoint.sh
RUN chmod 0755 /opt/hermes/entrypoint.sh

# Offline at runtime; no model, data, or credentials in the image.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    MODEL_PATH=/model SERVED_MODEL_NAME=submission PORT=8000 \
    HERMES_CONFIG=/opt/hermes/configs/production/submission.yaml
LABEL org.opencontainers.image.source="https://github.com/fusiontwo/samsung_ai_challenge"
EXPOSE 8000
ENTRYPOINT ["/opt/hermes/entrypoint.sh"]
