EXP-036b (aborted on purpose after 200 SPA calls; the client errors are from stopping the server, not from SPA).
server.log was lost when the stopped container was removed; the two SPA log lines, copied from the live log:

spa: 100 sparse chunk-layer calls, kept 50.7% of context blocks, 53.2% of dense attention keys, worst head coverage 0.583, 100 capped at RHO_MAX; shadow rel L2 per layer (mean/max): L3 0.0662/0.0718, L7 0.0725/0.0810, L11 0.0674/0.0828, L15 0.0744/0.0907, L19 0.0513/0.0668, L23 0.0422/0.0656, L27 0.0254/0.0354
spa: 200 sparse chunk-layer calls, kept 50.8% of context blocks, 53.5% of dense attention keys, worst head coverage 0.573, 200 capped at RHO_MAX; shadow rel L2 per layer (mean/max): L3 0.0667/0.0788, L7 0.0749/0.0831, L11 0.0706/0.0878, L15 0.0781/0.0989, L19 0.0544/0.0686, L23 0.0445/0.0656, L27 0.0274/0.0381

Criterion of that build: coverage normalized over the distant context [0, P-4096) only (excludes the local window),
TAU 0.95, RHO_MAX 0.5 -> every call capped at 50% of the blocks. Replaced by normalization over the whole context.
