
## results/a100pod/20261211-exact/burst-exact/server.log  [MEASURED predicted vs actual, controller trace]
   decode-only    n   6071 | pred    15.1 ms | MAE   15.3 ms | bias   +14.8 ms | P95 err    +1.0 ms | rel under-prediction p50 +0.00 p90 +0.07 p95 +0.07 p99 +47.93 max +93.57 (1310 ms) | > +15%:  2.8%  > +30%:  2.2%
   mixed-partial  n     60 | pred   723.1 ms | MAE  721.1 ms | bias  -680.3 ms | P95 err  -296.0 ms | rel under-prediction p50 -0.99 p90 -0.97 p95 -0.68 p99 +1.56 max +3.38 (663 ms) | > +15%:  3.3%  > +30%:  3.3%
   mixed-full     n     79 | pred   791.7 ms | MAE  718.4 ms | bias  -685.9 ms | P95 err  +203.0 ms | rel under-prediction p50 -0.99 p90 -0.98 p95 +0.27 p99 +0.33 max +0.35 (289 ms) | > +15%:  6.3%  > +30%:  3.8%
   prefill-only   n     52 | pred   867.9 ms | MAE  361.8 ms | bias  +117.2 ms | P95 err  +688.0 ms | rel under-prediction p50 +0.12 p90 +0.84 p95 +1.07 p99 +1.54 max +1.67 (868 ms) | > +15%: 50.0%  > +30%: 42.3%
