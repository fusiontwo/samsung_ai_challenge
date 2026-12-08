EXP-039a: r20 + TAIL_MID 0. The first non-final chunk had 0 dense tail rows and the code still called FA2 with an empty
query (CUDA "invalid argument"); SPA disabled itself (zero-error fallback) and the whole run was served dense: 0 errors,
24/24 outputs identical to dense, TTFT x1.013. Fixed (skip the empty tail call) + regression test; rerun as EXP-039.
