"""Official-like evaluator, metric-parity layer (see docs/evaluation/official_metric_semantics.md).

records, sse, rouge, client_metrics   what the organizers' public client measures and reports, recomputed from raw
                                      per-request records without importing the client or its scoring library;
                                      parity is proven in tests/evaluation/test_official_parity.py
validity                              OUR reading of the validity rules (10x SLO, 95% / 60% accuracy, zero errors)
                                      against a reference run; the public client implements none of it
sensitivity                           internal only: the verdict when the reference is assumed faster
fake_server                           scripted SSE server used to drive the unmodified client in the tests
"""
