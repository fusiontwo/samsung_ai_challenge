| step class | n | prefill tok (median) | decode rows | wall ms | GPU busy ms | idle ms | idle % | kernels | gaps >100us (n / ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| decode | 12 | 0 | 2 | 17.4 | 14.4 | 3.1 | 17 | 448 | 5 / 0.9 |
| mixed-small | 12 | 1015 | 2 | 131.2 | 118.4 | 11.7 | 9 | 1096 | 18 / 6.0 |
| mixed-large | 9 | 2176 | 2 | 280.8 | 272.2 | 12.9 | 3 | 943 | 11 / 8.3 |
| prefill-large | 2 | 4896 | 0 | 641.9 | 630.1 | 11.8 | 2 | 908 | 12 / 7.9 |

GPU busy time by kernel family (median ms per step; top kernels of each step, overlapping kernels counted fully):

| kernel family | decode | mixed-small | mixed-large | prefill-large |
|---|---:|---:|---:|---:|
| GEMM (cuBLAS/cutlass) | 10.61 | 63.69 | 252.58 | 288.64 |
| attention prefill (FA2) | 0.00 | 34.93 | 122.18 | 280.50 |
| other | 0.00 | 2.54 | 12.87 | 13.90 |
| norm / activation / elementwise | 0.46 | 2.58 | 10.69 | 12.71 |
| (not in top list) | 0.00 | 5.39 | 15.72 | 11.24 |
| memcpy / memset | 0.04 | 1.92 | 1.07 | 5.16 |
| GDN | 0.28 | 1.83 | 8.51 | 9.74 |
| context dequantization | 0.00 | 2.09 | 1.28 | 3.10 |
| attention merge / pack | 0.00 | 0.35 | 1.64 | 5.16 |
| attention decode | 3.53 | 4.10 | 3.57 | 0.00 |

Largest idle gaps (ms, kernel before -> kernel after), worst step of each class:

- decode: 0.659 ms _prepare_rope_positions_kernel -> kernel_cutlass_kernel_flashinfernormkern; 0.263 ms _combine_sampled_and_draft_tokens_kernel -> _gather_block_tables_kernel; 0.259 ms Memcpy DtoD (Device -> Device) -> Memcpy DtoH (Device -> Pageable)
- mixed-small: 22.455 ms chunk_fwd_kernel_o -> _scatter_states_kernel; 1.19 ms Memcpy DtoH (Device -> Pageable) -> Memcpy HtoD (Pinned -> Device); 0.592 ms _apply_write_kernel -> _apply_write_kernel
- mixed-large: 8.627 ms Memcpy DtoH (Device -> Pageable) -> Memcpy HtoD (Pinned -> Device); 0.36 ms void at::native::vectorized_elementwise_ -> void at::native::vectorized_elementwise_; 0.311 ms void at::native::unrolled_elementwise_ke -> Memcpy HtoD (Pinned -> Device)
- prefill-large: 8.567 ms Memcpy DtoH (Device -> Pageable) -> Memcpy HtoD (Pinned -> Device); 0.577 ms get_aligned_state_indices_multi_group_ke -> Memcpy HtoD (Pinned -> Device); 0.286 ms void at::native::vectorized_elementwise_ -> void at::native::vectorized_elementwise_
