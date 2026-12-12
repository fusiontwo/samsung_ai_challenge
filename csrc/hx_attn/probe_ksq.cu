// KSQ (ksq_fwd.h): FA2 2.7.4 hd256 with key-split QK warp pairs. "ksq" and "ksq_lazyrs" are exact (bit-identical to
// FA2 / FA2 with the lazy rescale); "ksq_noxchg" drops the exchange: DIAGNOSTIC ONLY, wrong output.
#include "probe_common.h"
#include "ksq_fwd.h"

template <typename KT, bool Is_causal, int P>
__global__ void __launch_bounds__(KT::kNWarps * 32, 1) ksq_kernel(F::Flash_fwd_params params) {
    ksq::ksq_1rowblock<KT, Is_causal, /*Is_even_MN=*/false, /*Is_even_K=*/true, P>(params, blockIdx.y, blockIdx.z, blockIdx.x);
}

#define KSQ_CASE(C, PV) \
    if (causal == C && p == PV) { probe_launch<PKTRef>(&ksq_kernel<PKTRef, C, PV>, ksq::Traits<PKTRef>::kSmemSize, params, stream); return true; }

bool launch_ksq(const std::string &kind, bool causal, F::Flash_fwd_params &params, cudaStream_t stream) {
    const int p = kind == "ksq" ? 0 : kind == "ksq_lazyrs" ? ksq::LAZYRS : kind == "ksq_noxchg" ? ksq::NOXCHG : -1;
    KSQ_CASE(false, 0) KSQ_CASE(true, 0) KSQ_CASE(false, ksq::LAZYRS) KSQ_CASE(true, ksq::LAZYRS)
    KSQ_CASE(false, ksq::NOXCHG)
    return false;
}
