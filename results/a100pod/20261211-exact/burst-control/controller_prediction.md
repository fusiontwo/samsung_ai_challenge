
## results/a100pod/20261211-exact/burst-control/server.log  [MEASURED predicted vs actual, controller trace]
   decode-only    n   5092 | pred    15.7 ms | MAE    2.1 ms | bias    +1.6 ms | P95 err    +1.0 ms | rel under-prediction p50 +0.00 p90 +0.06 p95 +0.08 p99 +3.56 max +36.00 (504 ms) | > +15%:  2.7%  > +30%:  2.1%
   mixed-partial  n     69 | pred   702.2 ms | MAE  242.8 ms | bias  -221.9 ms | P95 err    -9.0 ms | rel under-prediction p50 -0.35 p90 -0.12 p95 -0.02 p99 +0.11 max +0.69 (667 ms) | > +15%:  1.4%  > +30%:  1.4%
   mixed-full     n     80 | pred  1029.5 ms | MAE  216.3 ms | bias  -200.8 ms | P95 err   -62.0 ms | rel under-prediction p50 -0.19 p90 -0.10 p95 -0.06 p99 +0.17 max +0.17 (235 ms) | > +15%:  3.8%  > +30%:  0.0%
   prefill-only   n     43 | pred  1051.1 ms | MAE  161.3 ms | bias   -44.0 ms | P95 err  +293.0 ms | rel under-prediction p50 -0.05 p90 +0.37 p95 +0.45 p99 +0.80 max +1.22 (857 ms) | > +15%: 16.3%  > +30%: 16.3%
