// PPG (ppg_fwd.h): FA2 2.7.4 hd256 with two ping-pong warp groups. "ppg" (turn order) and "ppg_free" (data
// dependencies only) are both exact: per-warp arithmetic is FA2's, only the synchronization differs.
#include "probe_common.h"
#include "ppg_fwd.h"

template <typename KT, bool Is_causal, bool kTurn>
__global__ void __launch_bounds__(KT::kNWarps * 32, 1) ppg_kernel(F::Flash_fwd_params params) {
    ppg::ppg_1rowblock<KT, Is_causal, /*Is_even_MN=*/false, /*Is_even_K=*/true, kTurn>(params, blockIdx.y, blockIdx.z, blockIdx.x);
}

bool launch_ppg(const std::string &kind, bool causal, F::Flash_fwd_params &params, cudaStream_t stream) {
    if (kind != "ppg" && kind != "ppg_free") { return false; }
    const bool turn = kind == "ppg";
    if (turn) {
        if (causal) { probe_launch<PKTRef>(&ppg_kernel<PKTRef, true, true>, PKTRef::kSmemSize, params, stream); }
        else { probe_launch<PKTRef>(&ppg_kernel<PKTRef, false, true>, PKTRef::kSmemSize, params, stream); }
    } else {
        if (causal) { probe_launch<PKTRef>(&ppg_kernel<PKTRef, true, false>, PKTRef::kSmemSize, params, stream); }
        else { probe_launch<PKTRef>(&ppg_kernel<PKTRef, false, false>, PKTRef::kSmemSize, params, stream); }
    }
    return true;
}
