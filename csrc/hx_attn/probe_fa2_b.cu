#include "probe_common.h"
using namespace probe;
bool launch_fa2_b(int p, bool causal, F::Flash_fwd_params &params, cudaStream_t stream) {
    if (causal) { return false; }
    switch (p) {
        PROBE_FA2(false, NOGMEM) PROBE_FA2(false, BAR3) PROBE_FA2(false, NOLDSM)
        PROBE_FA2(false, NOEXP | NOLDSM | NOGMEM) PROBE_FA2(false, NOQK | NOPV) PROBE_FA2(false, NOEXP | NOGMEM)
        default: return false;
    }
}
