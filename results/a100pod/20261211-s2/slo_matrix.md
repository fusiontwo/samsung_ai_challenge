A. Results
| Version | Hardware | Workload | Valid QPS | Raw QPS | TTFT Pass | TPOT Pass | Joint SLO | Peak GiB | Accuracy |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T1 official sample 0.1 rps (image, ref: R1 BF16 cold uncapped (official definition) | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 22.75 | mean 1.000, min 0.868 PASS |
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T5 interleave 0.1 rps, ref: R1 BF16 cold uncapped (official definition) | 0.0971 | 0.0971 | 60/60 | 60/60 | 100% | 22.79 | mean 1.003, min 0.920 PASS |
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T2 burst of the 60 sample requests [capacity], ref: R1 BF16 cold uncapped (official definition) | 0.2537 | 0.2537 | 60/60 | 60/60 | 100% | 22.75 | mean 1.001, min 0.941 PASS |
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T1 official sample 0.1 rps (v1.3.2-rc11, ref: R1 BF16 cold uncapped (official definition) | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 22.77 | mean 1.001, min 0.918 PASS |
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T1 official sample 0.1 rps (v1.3.2-rc11, ref: R1 BF16 cold uncapped (official definition) | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 22.77 | mean 1.005, min 0.955 PASS |
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T8 overload: 22 cold requests [capacity], ref: R1 BF16 cold uncapped (sequential) | 0.0504 | 0.0504 | 22/22 | 22/22 | 100% | 22.86 | mean 0.995, min 0.824 PASS |
| v1.3.0-exact | NVIDIA A100 80GB PCIe | T8 overload: 22 cold requests [capacity], ref: R1 BF16 cold uncapped (sequential) | 0.0505 | 0.0505 | 22/22 | 22/22 | 100% | 22.89 | mean 1.008, min 0.880 PASS |
| v1.3.0-exact | NVIDIA A100 80GB PCIe | T2 burst of the 60 sample requests (v1.3.0) [capacity], ref: R1 BF16 cold uncapped (official definition) | 0.2404 | 0.2404 | 60/60 | 60/60 | 100% | 22.88 | mean 1.002, min 0.815 PASS |
| exp-v133-mtp2full16 | NVIDIA A100 80GB PCIe | T2 burst of the 60 sample requests (mtp2full16) [capacity], ref: R1 BF16 cold uncapped (official definition) | 0.0000 | 0.2577 | 60/60 | 57/60 | 95% | 23.77 | mean 1.003, min 0.992 PASS |
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T6 compound bursts [capacity], ref: R1 BF16 cold uncapped (official definition) | 0.1679 | 0.1679 | 60/60 | 60/60 | 100% | 22.77 | mean 1.005, min 1.000 PASS |

B. SLO safety (reference x 0.8 / 0.7 / 0.6 = as if the reference were faster)
img-official-1: v1.3.2-parity, NVIDIA A100 80GB PCIe, T1 official sample 0.1 rps (image (class release; poisson 0.1 req/s (official client))
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.08x | 7.75x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 3.85x | 9.69x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.40x | 11.07x | 59/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.14x | 12.92x | 59/60 | FAIL |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.08x | 1.56x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 3.85x | 1.95x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.40x | 2.22x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.14x | 2.59x | 60/60 | PASS |

ilv-cand: v1.3.2-parity, NVIDIA A100 80GB PCIe, T5 interleave 0.1 rps (class release; poisson 0.1 req/s)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.00x | 2.96x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.01x | 3.70x | 59/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.7x | 11.43x | 4.23x | 54/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.6x | 13.34x | 4.93x | 52/60 | FAIL |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.00x | 2.87x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.01x | 3.58x | 59/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.7x | 11.43x | 4.10x | 54/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.6x | 13.34x | 4.78x | 52/60 | FAIL |

w03s-cand: v1.3.2-parity, NVIDIA A100 80GB PCIe, T2 burst of the 60 sample requests (class capacity; one burst of 60 at t=0)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.32x | 7.75x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.40x | 9.69x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 11.88x | 11.07x | 41/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 13.86x | 12.92x | 35/60 | CAPACITY |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.32x | 3.22x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.40x | 4.02x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 11.88x | 4.59x | 42/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 13.86x | 5.36x | 36/60 | CAPACITY |

fin-official-2: v1.3.2-parity, NVIDIA A100 80GB PCIe, T1 official sample 0.1 rps (v1.3.2-rc11 (class release; poisson 0.1 req/s (official client))
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.23x | 7.25x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 4.04x | 9.06x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.61x | 10.36x | 59/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.38x | 12.08x | 59/60 | FAIL |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.23x | 1.51x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 4.04x | 1.88x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.61x | 2.15x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.38x | 2.51x | 60/60 | PASS |

fin-official-3: v1.3.2-parity, NVIDIA A100 80GB PCIe, T1 official sample 0.1 rps (v1.3.2-rc11 (class release; poisson 0.1 req/s (official client))
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.30x | 6.75x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 4.12x | 8.44x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.71x | 9.64x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.50x | 11.25x | 59/60 | FAIL |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.30x | 1.49x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 4.12x | 1.86x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.71x | 2.12x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.50x | 2.48x | 60/60 | PASS |

nr-cand: v1.3.2-parity, NVIDIA A100 80GB PCIe, T8 overload: 22 cold requests (class capacity; poisson 0.1 req/s)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (sequential) | 7.75x | 6.00x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.8x | 9.69x | 7.50x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.7x | 11.08x | 8.57x | 16/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.6x | 12.93x | 10.00x | 15/22 | CAPACITY |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (sequential) | 7.75x | 5.68x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.8x | 9.69x | 7.10x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.7x | 11.08x | 8.11x | 16/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.6x | 12.93x | 9.46x | 15/22 | CAPACITY |

v130-nr: v1.3.0-exact, NVIDIA A100 80GB PCIe, T8 overload: 22 cold requests (class capacity; poisson 0.1 req/s)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (sequential) | 7.65x | 9.83x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.8x | 9.56x | 12.29x | 21/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.7x | 10.93x | 14.05x | 14/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.6x | 12.75x | 16.39x | 14/22 | CAPACITY |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (sequential) | 7.65x | 7.18x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.8x | 9.56x | 8.97x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.7x | 10.93x | 10.26x | 15/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.6x | 12.75x | 11.96x | 15/22 | CAPACITY |

v130-w03s: v1.3.0-exact, NVIDIA A100 80GB PCIe, T2 burst of the 60 sample requests (v1.3.0) (class capacity; one burst of 60 at t=0)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.71x | 5.75x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.89x | 7.19x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 12.44x | 8.21x | 42/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 14.52x | 9.58x | 23/60 | CAPACITY |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.71x | 3.67x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.89x | 4.59x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 12.44x | 5.25x | 42/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 14.52x | 6.12x | 23/60 | CAPACITY |

w03s-mtp2full16: exp-v133-mtp2full16, NVIDIA A100 80GB PCIe, T2 burst of the 60 sample requests (mtp2full16) (class capacity; one burst of 60 at t=0)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.45x | 386.86x | 57/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.56x | 483.57x | 52/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 12.07x | 552.65x | 46/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 14.08x | 644.76x | 28/60 | CAPACITY |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.45x | 3.48x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.56x | 4.36x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 12.07x | 4.98x | 48/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 14.08x | 5.81x | 30/60 | CAPACITY |

mmpp-cand: v1.3.2-parity, NVIDIA A100 80GB PCIe, T6 compound bursts (class capacity; mmpp 0.2 req/s (bursts of 6 w.p. 0.2 within 2 s))
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 2.54x | 5.00x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 3.18x | 6.25x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 3.63x | 7.14x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 4.24x | 8.33x | 60/60 | PASS |

TPOT of tiny answers not checked:
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 2.54x | 3.01x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 3.18x | 3.76x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 3.63x | 4.30x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 4.24x | 5.01x | 60/60 | PASS |
