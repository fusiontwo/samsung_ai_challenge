| Component | License | Use |
|---|---|---|
| vLLM v0.34.0 (base image) | Apache-2.0 (`vllm.LICENSE`) | serving engine; patched at runtime by our plugin, not redistributed modified |
| Official challenge client 2627 @ ef2c45b | MIT (`official_challenge_2627.LICENSE`, header says "OpenBMB" — from InfiniteBench lineage) | vendored unmodified |
| Qwen3.5-9B weights | Apache-2.0 (`qwen3.5-9b.LICENSE`) | mounted at runtime, never redistributed |
| InfiniteBench data | per dataset card (xinrongzhang2022/InfiniteBench) | benchmark only, never in image or git |
| SGLang v0.5.23 (baseline image) | Apache-2.0 | baseline only |
