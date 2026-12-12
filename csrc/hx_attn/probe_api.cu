// Attention probe module (diagnostic only): run(kind, probe bits, ...) launches FA2 2.7.4's hd256 loop ("fa2") or
// HX-PV2 ("hx") with the probe bits of attn_probe.h. Parameter setup as hx_api.cu (FA2 2.7.4 flash_api.cpp).
#include <cmath>
#include "probe_common.h"
#include "ksq_fwd.h"

void probe_run(std::string kind, int64_t p, at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor out, at::Tensor lse,
         at::Tensor cu_q, at::Tensor cu_k, int64_t max_q, int64_t max_k, double softmax_scale, bool causal,
         at::Tensor rec) {
    TORCH_CHECK(q.dtype() == torch::kBFloat16 && k.dtype() == q.dtype() && v.dtype() == q.dtype() && out.dtype() == q.dtype());
    TORCH_CHECK(q.size(-1) == 256 && k.size(-1) == 256 && v.size(-1) == 256, "head dim 256 only");
    TORCH_CHECK(cu_q.dtype() == torch::kInt32 && cu_k.dtype() == torch::kInt32);
    TORCH_CHECK(lse.dtype() == torch::kFloat32 && lse.is_contiguous());
    TORCH_CHECK(rec.dtype() == torch::kInt64 && rec.is_contiguous() && rec.is_cuda());
    at::cuda::CUDAGuard guard{q.device()};
    const int b = cu_q.numel() - 1;
    const int h = q.size(1), h_k = k.size(1), total_q = q.size(0);
    const int n_m = (max_q + 127) / 128;
    TORCH_CHECK(rec.numel() >= (int64_t)n_m * b * h * (probe::kHdr + 8 * probe::kPhases), "record buffer too small");

    F::Flash_fwd_params params = {};
    params.is_bf16 = true;
    params.q_ptr = q.data_ptr(); params.k_ptr = k.data_ptr(); params.v_ptr = v.data_ptr();
    params.q_row_stride = q.stride(-3); params.k_row_stride = k.stride(-3); params.v_row_stride = v.stride(-3);
    params.q_head_stride = q.stride(-2); params.k_head_stride = k.stride(-2); params.v_head_stride = v.stride(-2);
    params.o_ptr = out.data_ptr(); params.o_row_stride = out.stride(-3); params.o_head_stride = out.stride(-2);
    params.cu_seqlens_q = static_cast<int *>(cu_q.data_ptr());
    params.cu_seqlens_k = static_cast<int *>(cu_k.data_ptr());
    params.seqused_k = nullptr;
    params.p_ptr = rec.data_ptr();   // probe records (Return_softmax is never set here)
    params.softmax_lse_ptr = lse.data_ptr();
    params.b = b; params.h = h; params.h_k = h_k; params.h_h_k_ratio = h / h_k;
    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    params.seqlen_q = max_q; params.seqlen_k = max_k;
    params.seqlen_q_rounded = round_multiple(max_q, 128); params.seqlen_k_rounded = round_multiple(max_k, 128);
    params.d = 256; params.d_rounded = 256; params.total_q = total_q;
    params.softcap = 0.f;
    params.scale_softmax = softmax_scale; params.scale_softmax_log2 = softmax_scale * M_LOG2E;
    params.p_dropout = 1.f; params.p_dropout_in_uint8_t = 255; params.rp_dropout = 1.f;
    params.scale_softmax_rp_dropout = softmax_scale;
    params.is_causal = causal;
    params.window_size_left = causal ? max_k : -1; params.window_size_right = causal ? 0 : -1;
    params.is_seqlens_k_cumulative = true; params.unpadded_lse = true; params.seqlenq_ngroups_swapped = false;
    params.alibi_slopes_ptr = nullptr;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    bool ok = false;
    if (kind == "fa2") { ok = launch_fa2_a(p, causal, params, stream) || launch_fa2_b(p, causal, params, stream); }
    else if (kind == "hx") { ok = launch_hx(p, causal, params, stream); }
    else if (kind.rfind("ppg", 0) == 0) { ok = p == 0 && launch_ppg(kind, causal, params, stream); }
    else if (kind.rfind("ksq", 0) == 0) { ok = p == 0 && launch_ksq(kind, causal, params, stream); }
    else { ok = launch_fa2_c(kind, p, causal, params, stream); }
    TORCH_CHECK(ok, "probe not built: ", kind, " bits ", p, causal ? " causal" : " non-causal");
}

std::vector<int64_t> probe_layout() {
    return {probe::kHdr, 8, probe::kPhases, (int64_t)PKTRef::kSmemSize, (int64_t)PKT::kSmemSize, (int64_t)PKT64::kSmemSize,
            (int64_t)PKT64Q2::kSmemSize, (int64_t)ksq::Traits<PKTRef>::kSmemSize};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run", &probe_run, "attention probe: kind fa2|hx, probe bits (attn_probe.h), varlen bf16 hd256 forward, record buffer");
    m.def("layout", &probe_layout, "[header words, warps, phases, FA2 smem, HX smem]");
}
