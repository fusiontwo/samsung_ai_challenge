# validate-image of hermes:v1.2.2 (sha256:1fd1ed17…), dev GPU, DEV_CONFIG experiments/dev/dev_submission.yaml

Run 2026-12-09 16:47:59-16:51 KST from the main checkout (HEAD f0b5675), started as soon as the dev GPU was free:

| check | result |
|---|---|
| history_secrets, fs_no_model_data, plugin_entry_point | PASS |
| offline_startup (network none, cap-drop ALL, /model ro) | PASS, 120 s |
| clean_startup_log, memory_plan_logged | PASS |
| restart | PASS, 50 s |
| plugin_matches_source | **FAIL** vs the working tree at HEAD |

Why the one FAIL: the check hashes every `.py` of the image's installed `hermes` package and compares with
`$ROOT/src/hermes` of the checkout the script runs from. The image was built from commit 7665adf (image label
`org.opencontainers.image.revision` = 7665adfba22a…); after that, five source files changed on `dev/hermes`
(`engine/pth_seg_patch.py`, `engine/vllm_plugin.py`, `kernels/pth_decode.py`, `scheduler/prefix_defer.py`,
`server/launch.py`: pin, step trace v2, decode kernel v2, serving prewarm). Exactly these five differ.

Re-check with the reference the check intends (the image's own source): the same script (unchanged since 7665adf,
together with the Makefile and the dev config) run from a worktree at 7665adf, sections that need no GPU —
`artifacts/validate/hermes_v1.2.2-20261209-165238-src7665adf-nogpu`: history_secrets, fs_no_model_data,
plugin_entry_point, **plugin_matches_source: PASS** (28/28 files identical). The GPU sections were not repeated
because another project took the dev GPU again at ~16:52; a full scripted re-run from the worktree waits for the GPU
(until 22:30 KST).
