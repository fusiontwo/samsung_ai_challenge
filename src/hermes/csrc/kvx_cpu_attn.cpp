// KVX (K3-exact): exact decode attention over host-resident FP8 e4m3 KV blocks, computed on the CPU.
//
// Used by src/hermes/engine/kvx.py. The GPU keeps only the tail of a long-output request's context; the released
// prompt blocks live in pinned host memory (explicit DMA copies, never mapped into the GPU). For every decode step
// and attention layer, this library computes the attention of the request's query over those host blocks and
// returns (o, lse); the GPU merges it exactly with the FlashInfer result over the tail (log-sum-exp merge).
//
// ISA: AVX2 + FMA + F16C only (Zen3 / EPYC 7543 has no AVX-512). FP8 e4m3 -> fp32 via the pseudo-FP16 trick
// (exact: every e4m3 value, normal or subnormal, maps to an FP16 value 2^-8 times it; F16C converts).
// Threads: a private persistent pool (not OpenMP: torch's own OpenMP pool must not be oversubscribed or blocked);
// workers spin briefly, then sleep on a condition variable, so they do not burn the container's CPU quota between
// layers. Synchronisation with the GPU: kvx_enqueue() adds a host function to a CUDA stream (cudaLaunchHostFunc);
// the host function makes no CUDA calls and blocks that stream until the result is in the pinned output buffers.
//
// Layout of one request's host KV for one layer: K and V separately, [n_pages][H=4][PAGE][D=256] uint8 (e4m3),
// i.e. vLLM's HND kernel pages copied byte for byte. Tokens [0, n_tok) are valid.
#include <immintrin.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {
constexpr int HQ = 16, HK = 4, G = 4, D = 256, TILE = 64;
constexpr int SPLIT = 4096;  // tokens per work unit (per kv head)

inline void deq16(const uint8_t* p, __m256& lo, __m256& hi) {
  __m128i b = _mm_loadu_si128((const __m128i*)p);
  __m256i w = _mm256_cvtepu8_epi16(b);
  __m256i s = _mm256_slli_epi16(_mm256_and_si256(w, _mm256_set1_epi16(0x80)), 8);
  __m256i m = _mm256_slli_epi16(_mm256_and_si256(w, _mm256_set1_epi16(0x7F)), 7);
  __m256i h = _mm256_or_si256(s, m);
  lo = _mm256_cvtph_ps(_mm256_castsi256_si128(h));
  hi = _mm256_cvtph_ps(_mm256_extracti128_si256(h, 1));
}
template<bool PTH>
inline void load16(const uint8_t* p, __m256& lo, __m256& hi) {
  if constexpr (PTH) {
    const __m128i values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(values));
    hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(values, 8)));
  } else {
    deq16(p, lo, hi);
  }
}
inline float hsum(__m256 v) {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_hadd_ps(a, a);
  a = _mm_hadd_ps(a, a);
  return _mm_cvtss_f32(a);
}

struct Row {            // one request (row of the decode batch) for one layer
  const uint8_t* k;
  const uint8_t* v;
  int64_t n_tok;
  int64_t q_row;        // row index into q / o / lse
  const float* ks = nullptr;  // PTH scales [n_pages, PAGE, HK]
  const float* vs = nullptr;
};

struct Job {
  std::vector<Row> rows;
  const float* q;       // [*, HQ, D] fp32 (raw query)
  float* o;             // [*, HQ, D] fp32 normalized output
  float* lse;           // [*, HQ] natural-log LSE of the scaled logits
  int page;
  float qmul;           // sm_scale * k_scale * 2^8
  float omul;           // v_scale * 2^8
  bool pth = false;
  // work decomposition
  std::vector<int64_t> unit_row, unit_h, unit_t0, unit_t1;
  std::vector<float> uo, um, ul;   // per unit partials: o[G][D], m[G], l[G]
  std::atomic<int64_t> next{0};
  std::atomic<int64_t> done{0};
};

// partial attention of kv head h over tokens [t0, t1) of one row; o unnormalized, (m, l) running max / sum
template<bool PTH>
void part(const Job& J, const Row& R, int h, int64_t t0, int64_t t1, const float* qs, float* o, float* m, float* l) {
  for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.f; }
  std::memset(o, 0, sizeof(float) * G * D);
  alignas(32) float s[G][TILE];
  const int64_t P = J.page;
  int64_t tb = t0;
  while (tb < t1) {
    const int64_t pg = tb / P, slot = tb % P;
    const int n = (int)std::min<int64_t>({(int64_t)TILE, t1 - tb, P - slot});
    const uint8_t* K = R.k + ((pg * HK + h) * P + slot) * D;   // n consecutive tokens of head h
    const uint8_t* V = R.v + ((pg * HK + h) * P + slot) * D;
    int t = 0;
    for (; t + 1 < n; t += 2) {
      const uint8_t* k0 = K + (int64_t)t * D;
      const uint8_t* k1 = k0 + D;
      __m256 a[G][2];
      for (int g = 0; g < G; g++) { a[g][0] = _mm256_setzero_ps(); a[g][1] = _mm256_setzero_ps(); }
      for (int d = 0; d < D; d += 16) {
        __m256 x0, x1, y0, y1;
        load16<PTH>(k0 + d, x0, x1);
        load16<PTH>(k1 + d, y0, y1);
        for (int g = 0; g < G; g++) {
          __m256 q0 = _mm256_load_ps(qs + g * D + d), q1 = _mm256_load_ps(qs + g * D + d + 8);
          a[g][0] = _mm256_fmadd_ps(q0, x0, a[g][0]); a[g][0] = _mm256_fmadd_ps(q1, x1, a[g][0]);
          a[g][1] = _mm256_fmadd_ps(q0, y0, a[g][1]); a[g][1] = _mm256_fmadd_ps(q1, y1, a[g][1]);
        }
      }
      for (int g = 0; g < G; g++) { s[g][t] = hsum(a[g][0]); s[g][t + 1] = hsum(a[g][1]); }
    }
    for (; t < n; t++) {
      const uint8_t* k0 = K + (int64_t)t * D;
      for (int g = 0; g < G; g++) {
        __m256 acc = _mm256_setzero_ps();
        for (int d = 0; d < D; d += 16) {
          __m256 x0, x1;
          load16<PTH>(k0 + d, x0, x1);
          acc = _mm256_fmadd_ps(_mm256_load_ps(qs + g * D + d), x0, acc);
          acc = _mm256_fmadd_ps(_mm256_load_ps(qs + g * D + d + 8), x1, acc);
        }
        s[g][t] = hsum(acc);
      }
    }
    float corr[G];
    for (int g = 0; g < G; g++) {
      float mx = m[g];
      for (int i = 0; i < n; i++) {
        if constexpr (PTH) s[g][i] *= R.ks[(tb + i) * HK + h];
        mx = std::max(mx, s[g][i]);
      }
      corr[g] = std::exp(m[g] - mx);
      float sum = 0.f;
      for (int i = 0; i < n; i++) {
        const float weight = std::exp(s[g][i] - mx);
        sum += weight;
        if constexpr (PTH) s[g][i] = weight * R.vs[(tb + i) * HK + h];
        else s[g][i] = weight;
      }
      l[g] = l[g] * corr[g] + sum;
      m[g] = mx;
    }
    for (int d = 0; d < D; d += 16) {
      __m256 c[G][2];
      for (int g = 0; g < G; g++) {
        __m256 cg = _mm256_set1_ps(corr[g]);
        c[g][0] = _mm256_mul_ps(_mm256_loadu_ps(o + g * D + d), cg);
        c[g][1] = _mm256_mul_ps(_mm256_loadu_ps(o + g * D + d + 8), cg);
      }
      for (int i = 0; i < n; i++) {
        __m256 v0, v1;
        load16<PTH>(V + (int64_t)i * D + d, v0, v1);
        for (int g = 0; g < G; g++) {
          __m256 p = _mm256_broadcast_ss(&s[g][i]);
          c[g][0] = _mm256_fmadd_ps(p, v0, c[g][0]);
          c[g][1] = _mm256_fmadd_ps(p, v1, c[g][1]);
        }
      }
      for (int g = 0; g < G; g++) {
        _mm256_storeu_ps(o + g * D + d, c[g][0]);
        _mm256_storeu_ps(o + g * D + d + 8, c[g][1]);
      }
    }
    tb += n;
  }
}

void run_unit(Job& J, int64_t u) {
  const Row& R = J.rows[J.unit_row[u]];
  const int h = (int)J.unit_h[u];
  alignas(32) float qs[G * D];
  const float* q = J.q + (R.q_row * HQ + h * G) * D;
  for (int i = 0; i < G * D; i++) qs[i] = q[i] * J.qmul;
  if (J.pth)
    part<true>(J, R, h, J.unit_t0[u], J.unit_t1[u], qs, &J.uo[u * G * D], &J.um[u * G], &J.ul[u * G]);
  else
    part<false>(J, R, h, J.unit_t0[u], J.unit_t1[u], qs, &J.uo[u * G * D], &J.um[u * G], &J.ul[u * G]);
}

// ---------------------------------------------------------------------------------------------- thread pool
struct Pool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv;
  Job* job = nullptr;
  uint64_t gen = 0;
  bool stop = false;
  int busy = 0;          // workers inside work() for the current job (guarded by mu)
  int spin_us = 50;

  void work(Job* J) {
    const int64_t nu = (int64_t)J->unit_row.size();
    for (;;) {
      int64_t u = J->next.fetch_add(1);
      if (u >= nu) break;
      run_unit(*J, u);
      J->done.fetch_add(1);
    }
  }
  void loop() {
    uint64_t seen = 0;
    for (;;) {
      Job* J = nullptr;
      {
        // bounded spin, then sleep
        auto t0 = std::chrono::steady_clock::now();
        for (;;) {
          {
            std::lock_guard<std::mutex> lk(mu);
            if (stop) return;
            if (gen != seen) { seen = gen; J = job; if (J) busy++; break; }
          }
          if (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() > spin_us) {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop || gen != seen; });
            if (stop) return;
            seen = gen; J = job;
            if (J) busy++;
            break;
          }
          _mm_pause();
        }
      }
      if (J) {
        work(J);
        std::lock_guard<std::mutex> lk(mu);
        busy--;
      }
    }
  }
  void start(int n) {
    for (int i = 0; i < n; i++) th.emplace_back([this] { loop(); });
  }
  void run(Job* J) {
    {
      std::lock_guard<std::mutex> lk(mu);
      job = J;
      gen++;
    }
    cv.notify_all();
    work(J);   // the caller works too
    const int64_t nu = (int64_t)J->unit_row.size();
    while (J->done.load() < nu) _mm_pause();
    // no worker may still hold J when we return (the job is freed right after)
    for (;;) {
      {
        std::lock_guard<std::mutex> lk(mu);
        if (busy == 0) { job = nullptr; return; }
      }
      _mm_pause();
    }
  }
};

Pool* g_pool = nullptr;
std::mutex g_run_mu;
std::atomic<int64_t> g_errors{0};
std::atomic<int64_t> g_jobs{0};
std::atomic<int64_t> g_ns{0};

void execute(Job& J) {
  auto t0 = std::chrono::steady_clock::now();
  // decompose
  for (size_t r = 0; r < J.rows.size(); r++)
    for (int h = 0; h < HK; h++)
      for (int64_t a = 0; a < J.rows[r].n_tok; a += SPLIT) {
        J.unit_row.push_back((int64_t)r); J.unit_h.push_back(h);
        J.unit_t0.push_back(a); J.unit_t1.push_back(std::min<int64_t>(a + SPLIT, J.rows[r].n_tok));
      }
  const size_t nu = J.unit_row.size();
  J.uo.assign(nu * G * D, 0.f); J.um.assign(nu * G, -INFINITY); J.ul.assign(nu * G, 0.f);
  {
    std::lock_guard<std::mutex> lk(g_run_mu);
    if (g_pool) g_pool->run(&J); else for (size_t u = 0; u < nu; u++) run_unit(J, (int64_t)u);
  }
  // merge units per (row, head)
  size_t u = 0;
  std::vector<float> acc(D);
  for (size_t r = 0; r < J.rows.size(); r++) {
    const Row& R = J.rows[r];
    for (int h = 0; h < HK; h++) {
      size_t u0 = u;
      while (u < nu && J.unit_row[u] == (int64_t)r && J.unit_h[u] == h) u++;
      for (int g = 0; g < G; g++) {
        float mx = -INFINITY;
        for (size_t x = u0; x < u; x++) mx = std::max(mx, J.um[x * G + g]);
        float den = 0.f;
        std::fill(acc.begin(), acc.end(), 0.f);
        for (size_t x = u0; x < u; x++) {
          if (!(J.ul[x * G + g] > 0.f)) continue;
          float w = std::exp(J.um[x * G + g] - mx);
          den += J.ul[x * G + g] * w;
          const float* po = &J.uo[(x * G + g) * D];
          for (int d = 0; d < D; d++) acc[d] += po[d] * w;
        }
        const int64_t qh = R.q_row * HQ + h * G + g;
        float* out = J.o + qh * D;
        if (den > 0.f) {
          const float inv = J.omul / den;
          for (int d = 0; d < D; d++) out[d] = acc[d] * inv;
          J.lse[qh] = mx + std::log(den);
        } else {   // no tokens: contributes nothing to the merge
          for (int d = 0; d < D; d++) out[d] = 0.f;
          J.lse[qh] = -INFINITY;
        }
      }
    }
  }
  g_jobs.fetch_add(1);
  g_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}

Job* make_job(const float* q, float* o, float* lse, const int64_t* kptr, const int64_t* vptr, const int64_t* ntok,
              const int64_t* qrow, int nrows, int page, float sm_scale, float k_scale, float v_scale) {
  Job* J = new Job();
  J->q = q; J->o = o; J->lse = lse; J->page = page;
  J->qmul = sm_scale * k_scale * 256.f;
  J->omul = v_scale * 256.f;
  for (int i = 0; i < nrows; i++)
    J->rows.push_back({(const uint8_t*)kptr[i], (const uint8_t*)vptr[i], ntok[i], qrow[i]});
  return J;
}

void CUDART_CB host_fn(void* arg) {
  Job* J = (Job*)arg;
  try { execute(*J); } catch (...) { g_errors.fetch_add(1); }
  delete J;
}
}  // namespace

extern "C" {
int kvx_init(int nthreads, int spin_us) {
  if (g_pool) return 0;
  g_pool = new Pool();
  g_pool->spin_us = spin_us;
  g_pool->start(std::max(0, nthreads - 1));   // + the calling thread
  return 0;
}

// synchronous (tests, self-check)
int kvx_attn(const float* q, float* o, float* lse, const int64_t* kptr, const int64_t* vptr, const int64_t* ntok,
             const int64_t* qrow, int nrows, int page, float sm_scale, float k_scale, float v_scale) {
  Job* J = make_job(q, o, lse, kptr, vptr, ntok, qrow, nrows, page, sm_scale, k_scale, v_scale);
  try { execute(*J); } catch (...) { delete J; g_errors.fetch_add(1); return -1; }
  delete J;
  return 0;
}

// Synchronous research path for I-14, using the same worker pool and LSE
// reduction. K and V are signed INT8 and scales are per token and head.
int kvx_pth_attn(const float* q, float* o, float* lse, const int64_t* kptr, const int64_t* vptr,
                 const int64_t* ksptr, const int64_t* vsptr, const int64_t* ntok, const int64_t* qrow,
                 int nrows, int page, float sm_scale) {
  try {
    Job job;
    job.q = q; job.o = o; job.lse = lse; job.page = page; job.qmul = sm_scale; job.omul = 1.0f; job.pth = true;
    for (int i = 0; i < nrows; i++)
      job.rows.push_back({reinterpret_cast<const uint8_t*>(kptr[i]), reinterpret_cast<const uint8_t*>(vptr[i]),
                          ntok[i], qrow[i], reinterpret_cast<const float*>(ksptr[i]),
                          reinterpret_cast<const float*>(vsptr[i])});
    execute(job);
  } catch (...) {
    g_errors.fetch_add(1);
    return -1;
  }
  return 0;
}

// asynchronous: runs when `stream` reaches this point; blocks the stream until o / lse are written
int kvx_enqueue(void* stream, const float* q, float* o, float* lse, const int64_t* kptr, const int64_t* vptr,
                const int64_t* ntok, const int64_t* qrow, int nrows, int page, float sm_scale, float k_scale,
                float v_scale) {
  Job* J = make_job(q, o, lse, kptr, vptr, ntok, qrow, nrows, page, sm_scale, k_scale, v_scale);
  cudaError_t e = cudaLaunchHostFunc((cudaStream_t)stream, host_fn, J);
  if (e != cudaSuccess) { delete J; g_errors.fetch_add(1); return (int)e; }
  return 0;
}

int64_t kvx_errors() { return g_errors.load(); }
int64_t kvx_jobs() { return g_jobs.load(); }
int64_t kvx_busy_ns() { return g_ns.load(); }
}
