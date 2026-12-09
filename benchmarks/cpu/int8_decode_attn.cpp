// CPU decode attention over int8 per-token-head KV records (vLLM int8_per_token_head layout: per (head, slot) one
// 520-byte record [K int8 x256 | K scale fp32 | V int8 x256 | V scale fp32]), Qwen3.5 GQA shape (16 q heads, 4 kv
// heads, d 256). Exact online softmax per work unit (kv head x token range), LSE merge across units.
// Purpose: measure what a CPU can sustain for GPU-CPU split attention (GC2 / NEO-style), on the dev box and on the
// A100 pod / EPYC hosts. ISA: AVX2 + FMA only (EPYC 7543 = Zen3 has no AVX-512). OpenMP over units.
// Build: g++ -O3 -mavx2 -mfma -fopenmp int8_decode_attn.cpp -o int8_decode_attn
// Run:   ./int8_decode_attn CTX [SEQS] [ITERS]      -> ms per layer call, GB/s of KV records read, max error
#include <immintrin.h>
#include <omp.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

constexpr int HQ = 16, HK = 4, G = 4, D = 256, REC = 2 * (D + 4), TILE = 64, UNIT = 2048;

static inline float hsum(__m256 v) {
  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  a = _mm_hadd_ps(a, a);
  a = _mm_hadd_ps(a, a);
  return _mm_cvtss_f32(a);
}
static inline __m256 ld8(const int8_t* p) {  // 8 int8 -> 8 fp32
  return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)p)));
}

// kv: [HK][n][REC] for one sequence and one layer; q: [HQ][D] fp32 (pre-scaled); unit partial out o[G][D], m[G], l[G]
static void part(const uint8_t* kv, int64_t n, int h, int64_t t0, int64_t t1, const float* q, float* o, float* m,
                 float* l) {
  for (int g = 0; g < G; g++) { m[g] = -INFINITY; l[g] = 0.f; }
  std::memset(o, 0, sizeof(float) * G * D);
  alignas(32) float s[G][TILE];
  const float* qs = q + h * G * D;
  for (int64_t tb = t0; tb < t1; tb += TILE) {
    const int nt = (int)std::min<int64_t>(TILE, t1 - tb);
    for (int t = 0; t < nt; t++) {
      const uint8_t* r = kv + ((int64_t)h * n + tb + t) * REC;
      const int8_t* k = (const int8_t*)r;
      float ks;
      std::memcpy(&ks, r + D, 4);
      __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
      for (int d = 0; d < D; d += 8) {
        __m256 x = ld8(k + d);
        a0 = _mm256_fmadd_ps(_mm256_load_ps(qs + 0 * D + d), x, a0);
        a1 = _mm256_fmadd_ps(_mm256_load_ps(qs + 1 * D + d), x, a1);
        a2 = _mm256_fmadd_ps(_mm256_load_ps(qs + 2 * D + d), x, a2);
        a3 = _mm256_fmadd_ps(_mm256_load_ps(qs + 3 * D + d), x, a3);
      }
      s[0][t] = hsum(a0) * ks; s[1][t] = hsum(a1) * ks; s[2][t] = hsum(a2) * ks; s[3][t] = hsum(a3) * ks;
    }
    float corr[G];
    for (int g = 0; g < G; g++) {
      float mx = m[g];
      for (int i = 0; i < nt; i++) mx = std::max(mx, s[g][i]);
      corr[g] = std::exp(m[g] - mx);
      float sum = 0.f;
      for (int i = 0; i < nt; i++) { s[g][i] = std::exp(s[g][i] - mx); sum += s[g][i]; }
      l[g] = l[g] * corr[g] + sum;
      m[g] = mx;
    }
    for (int g = 0; g < G; g++)
      for (int d = 0; d < D; d++) o[g * D + d] *= corr[g];
    for (int t = 0; t < nt; t++) {
      const uint8_t* r = kv + ((int64_t)h * n + tb + t) * REC;
      const int8_t* v = (const int8_t*)(r + D + 4);
      float vs;
      std::memcpy(&vs, r + 2 * D + 4, 4);
      __m256 p0 = _mm256_set1_ps(s[0][t] * vs), p1 = _mm256_set1_ps(s[1][t] * vs);
      __m256 p2 = _mm256_set1_ps(s[2][t] * vs), p3 = _mm256_set1_ps(s[3][t] * vs);
      for (int d = 0; d < D; d += 8) {
        __m256 x = ld8(v + d);
        _mm256_storeu_ps(o + 0 * D + d, _mm256_fmadd_ps(p0, x, _mm256_loadu_ps(o + 0 * D + d)));
        _mm256_storeu_ps(o + 1 * D + d, _mm256_fmadd_ps(p1, x, _mm256_loadu_ps(o + 1 * D + d)));
        _mm256_storeu_ps(o + 2 * D + d, _mm256_fmadd_ps(p2, x, _mm256_loadu_ps(o + 2 * D + d)));
        _mm256_storeu_ps(o + 3 * D + d, _mm256_fmadd_ps(p3, x, _mm256_loadu_ps(o + 3 * D + d)));
      }
    }
  }
}

int main(int argc, char** argv) {
  const int64_t n = argc > 1 ? atoll(argv[1]) : 150000;
  const int seqs = argc > 2 ? atoi(argv[2]) : 1;
  const int iters = argc > 3 ? atoi(argv[3]) : 20;
  std::mt19937 rng(1);
  std::vector<std::vector<uint8_t>> kv(seqs, std::vector<uint8_t>((size_t)HK * n * REC));
  std::vector<float> q(HQ * D);
  for (auto& x : q) x = std::uniform_real_distribution<float>(-1, 1)(rng) / 16.f;
  for (int s = 0; s < seqs; s++) {
#pragma omp parallel for
    for (int64_t i = 0; i < HK * n; i++) {
      std::mt19937 r((uint32_t)(i * 2654435761u + s));
      uint8_t* p = kv[s].data() + i * REC;
      for (int d = 0; d < D; d++) p[d] = (uint8_t)(r() & 0xff), p[D + 4 + d] = (uint8_t)(r() & 0xff);
      float ks = 0.02f + (r() % 100) * 1e-4f, vs = 0.01f;
      std::memcpy(p + D, &ks, 4);
      std::memcpy(p + 2 * D + 4, &vs, 4);
    }
  }
  const int64_t units_per = (n + UNIT - 1) / UNIT;
  const int64_t nu = (int64_t)seqs * HK * units_per;
  std::vector<float> uo(nu * G * D), um(nu * G), ul(nu * G), out((size_t)seqs * HQ * D);
  auto run = [&]() {
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t u = 0; u < nu; u++) {
      const int s = (int)(u / (HK * units_per)), h = (int)((u / units_per) % HK);
      const int64_t t0 = (u % units_per) * UNIT, t1 = std::min(n, t0 + UNIT);
      part(kv[s].data(), n, h, t0, t1, q.data(), &uo[u * G * D], &um[u * G], &ul[u * G]);
    }
    for (int s = 0; s < seqs; s++)
      for (int h = 0; h < HK; h++)
        for (int g = 0; g < G; g++) {
          float mx = -INFINITY;
          for (int64_t k = 0; k < units_per; k++) mx = std::max(mx, um[((s * HK + h) * units_per + k) * G + g]);
          float den = 0.f;
          float* o = &out[((size_t)s * HQ + h * G + g) * D];
          std::memset(o, 0, sizeof(float) * D);
          for (int64_t k = 0; k < units_per; k++) {
            const int64_t u = (s * HK + h) * units_per + k;
            const float w = std::exp(um[u * G + g] - mx);
            den += ul[u * G + g] * w;
            for (int d = 0; d < D; d++) o[d] += uo[(u * G + g) * D + d] * w;
          }
          for (int d = 0; d < D; d++) o[d] /= den;
        }
  };
  run();
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; i++) run();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
  // reference for sequence 0, q head 0 (double, direct softmax)
  double mx = -1e300;
  std::vector<double> sc(n);
  for (int64_t t = 0; t < n; t++) {
    const uint8_t* r = kv[0].data() + (int64_t)t * REC;
    float ks; std::memcpy(&ks, r + D, 4);
    double a = 0;
    for (int d = 0; d < D; d++) a += (double)q[d] * (double)(int8_t)r[d];
    sc[t] = a * ks; mx = std::max(mx, sc[t]);
  }
  double den = 0, err = 0;
  std::vector<double> o(D, 0.0);
  for (int64_t t = 0; t < n; t++) {
    const uint8_t* r = kv[0].data() + (int64_t)t * REC;
    float vs; std::memcpy(&vs, r + 2 * D + 4, 4);
    const double w = std::exp(sc[t] - mx);
    den += w;
    for (int d = 0; d < D; d++) o[d] += w * vs * (double)(int8_t)r[D + 4 + d];
  }
  for (int d = 0; d < D; d++) err = std::max(err, std::fabs(o[d] / den - out[d]));
  const double bytes = (double)seqs * HK * n * REC;
  printf("ctx %lld seqs %d threads %d: %.3f ms per layer call, %.1f GB/s of KV records, 8 layers %.2f ms, "
         "max abs err %.2e\n", (long long)n, seqs, omp_get_max_threads(), ms, bytes / (ms * 1e-3) / 1e9, 8 * ms, err);
  return 0;
}
