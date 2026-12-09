# validate-image of hermes:v1.2.2 (sha256:1fd1ed17…), full scripted run from the build commit

Run 2026-12-09 18:00:52-18:04 KST, `DEV_CONFIG=experiments/dev/dev_submission.yaml make validate-image IMAGE=hermes:v1.2.2`
from a git worktree at 7665adf (the commit the image was built from; image label org.opencontainers.image.revision),
started by `validate_v122_wt_when_free.sh` as soon as >= 13 GiB of the dev GPU (RTX 5080 16 GB) was free (another
project had held it since ~16:52; nothing of that project was stopped or touched).

| check | result |
|---|---|
| history_secrets, fs_no_model_data, plugin_entry_point | PASS |
| plugin_matches_source (installed `hermes` package vs `src/hermes` at 7665adf) | PASS |
| offline_startup (network none, cap-drop ALL, /model ro) | PASS, 130 s |
| clean_startup_log, memory_plan_logged | PASS |
| restart | PASS, 56 s |

rc=0: all checks PASS. This supersedes the 16:48 run (`hermes_v1.2.2-20261209-164759`, whose only FAIL was
plugin_matches_source against the working tree at HEAD, i.e. post-build source changes) for the release decision.
Dev-box run: functional only (CPU-offloaded weights), no A100 performance claim.
