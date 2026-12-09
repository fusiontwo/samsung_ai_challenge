# A100 window 5 (2026-12-09 14:54-~15:40 KST, RunPod SECURE A100-SXM4-80GB $2.19/h, driver 595.112.07)
The pod disappeared from the account between ~15:37 and 16:00 KST (not terminated by our scripts: the watcher had
not fired). Pulled before that: w03-v122-dec2, v122-dec2-official, w03-v122-r2, prof-v122 (summary only).
Lost: pin runs (campaign17c), pod ledger (reconstructed in ../ledger.tsv), campaign logs, prof raw trace, the files
below (values copied from the live console output):

pod CPU: AMD EPYC 7742 64-core x 2 sockets, 128 logical CPUs, 2 NUMA nodes, cgroup cpu.max 1360000/100000 (13.6 CPUs),
RAM 2003 GB total.

cpu_attn (benchmarks/cpu/int8_decode_attn.cpp, 150K ctx, 1 seq):
  8 thr 29.663 ms/layer call 10.5 GB/s | 16 thr 19.337 ms 16.1 GB/s | 128 thr 129.415 ms 2.4 GB/s | err 1.21e-08

pth_decode_bench2 (A100, ms per layer call, prod = (64,4,2,8,256,F,F)):
  [200000]x1            KV 416.0 MB  prod 0.598 (695 GB/s)  best 0.487 (855 GB/s)  (64,4,2,16,256,T,F)
  [120000]x1            KV 249.6 MB  prod 0.413 (604 GB/s)  best 0.300 (833 GB/s)  (32,4,2,32,512,T,T)
  [150000,120000]x2     KV 561.6 MB  prod 0.593 (947 GB/s)  best 0.581 (966 GB/s)  (64,4,3,16,512,T,T)
  [150000,80000,20000]  KV 520.0 MB  prod 0.579 (898 GB/s)  best 0.568 (915 GB/s)  (64,4,3,16,512,T,T)
  [100000]x4            KV 832.0 MB  prod 0.855 (973 GB/s)  best 0.712 (1169 GB/s) (64,4,3,16,256,T,T)
  sum over shapes: prod 4.115 ms, best (64,4,3,16,256,T,T) 3.568 ms (max abs diff vs prod 4.88e-04)
  top: (64,4,3,16,256,T,T) 3.568 | (64,4,3,16,512,T,T) 3.571 | (64,4,3,16,256,T,F) 3.605 | (64,4,2,16,256,T,T) 3.663
test_pth_decode (incl. variants): 10 passed in 29.51 s
