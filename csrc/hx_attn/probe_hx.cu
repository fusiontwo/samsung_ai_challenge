#include "probe_common.h"
using namespace probe;
bool launch_hx(int p, bool causal, F::Flash_fwd_params &params, cudaStream_t stream) {
    if (causal) {
        switch (p) { PROBE_HX(true, TIMER) default: return false; }
    }
    switch (p) {
        PROBE_HX(false, 0) PROBE_HX(false, TIMER) PROBE_HX(false, NOBAR3) PROBE_HX(false, TIMER | NOBAR3) PROBE_HX(false, NORESCALE)
        default: return false;
    }
}
