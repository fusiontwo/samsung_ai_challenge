// EMB-SO: stream-ordered gather of input-embedding rows from a pinned host table (exact byte copies).
//
// Used by src/hermes/engine/emb_so.py. With `embed_on_cpu: copy` the 248320 x 4096 BF16 table lives in pinned host
// memory. The synchronous path (vllm_plugin embed_input_ids) copies the token ids to the CPU with a blocking D2H
// before every forward, so the CPU thread that launches the step waits for the GPU and every operation it launches
// after that wait (H2D, input copies, graph replay) starts on an idle GPU. Here the CPU thread never waits:
//   stream: [D2H ids -> pinned ids buffer] -> [host function: gather rows -> pinned staging buffer] -> [H2D staging]
// emb_enqueue() adds the host function with cudaLaunchHostFunc; the host function makes no CUDA calls and blocks
// only that stream, until the rows are in the staging buffer. Exactness: memcpy of the same rows index_select reads.
// Out-of-range ids are counted (emb_errors) and row 0 is copied instead (vLLM validates ids before the model; the
// Python side checks the counter and raises).
//
// Threads: a private persistent pool (not OpenMP: torch's own OpenMP pool must not be oversubscribed or blocked),
// used only for gathers of >= par_min rows (prefill chunks); workers spin briefly, then sleep on a condition variable.
// ISA: plain C++ (memcpy), no -march flags.
#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {
constexpr int64_t CHUNK = 64;  // rows per work unit

struct Job {
  const uint8_t* table;
  int64_t vocab;
  int64_t row_bytes;
  const void* ids;
  int ids64;  // 1: int64 ids, 0: int32 ids
  uint8_t* out;
  int64_t n;
  std::atomic<int64_t> next{0};
  std::atomic<int64_t> done{0};
};

std::atomic<int64_t> g_errors{0};
std::atomic<int64_t> g_jobs{0};
std::atomic<int64_t> g_rows{0};
std::atomic<int64_t> g_ns{0};
int64_t g_par_min = 1024;

inline int64_t id_at(const Job& J, int64_t i) {
  return J.ids64 ? static_cast<const int64_t*>(J.ids)[i] : static_cast<int64_t>(static_cast<const int32_t*>(J.ids)[i]);
}

inline int64_t n_units(const Job& J) { return (J.n + CHUNK - 1) / CHUNK; }

void run_unit(const Job& J, int64_t u) {
  const int64_t a = u * CHUNK, b = std::min(J.n, a + CHUNK);
  for (int64_t i = a; i < b; i++) {
    int64_t t = id_at(J, i);
    if (t < 0 || t >= J.vocab) {
      g_errors.fetch_add(1);
      t = 0;
    }
    std::memcpy(J.out + i * J.row_bytes, J.table + t * J.row_bytes, static_cast<size_t>(J.row_bytes));
  }
}

void work(Job* J) {
  const int64_t nu = n_units(*J);
  for (;;) {
    const int64_t u = J->next.fetch_add(1);
    if (u >= nu) break;
    run_unit(*J, u);
    J->done.fetch_add(1);
  }
}

struct Pool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv;
  Job* job = nullptr;
  uint64_t gen = 0;
  int busy = 0;
  bool stop = false;
  int spin_us = 30;

  void loop() {
    uint64_t seen = 0;
    for (;;) {
      Job* J = nullptr;
      auto t0 = std::chrono::steady_clock::now();
      for (;;) {
        {
          std::lock_guard<std::mutex> lk(mu);
          if (stop) return;
          if (gen != seen) {
            seen = gen;
            J = job;
            if (J) busy++;
            break;
          }
        }
        if (std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() > spin_us) {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return stop || gen != seen; });
          if (stop) return;
          seen = gen;
          J = job;
          if (J) busy++;
          break;
        }
        _mm_pause();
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
    work(J);  // the caller works too
    const int64_t nu = n_units(*J);
    while (J->done.load() < nu) _mm_pause();
    // no worker may still hold J when we return (the job is freed right after)
    for (;;) {
      {
        std::lock_guard<std::mutex> lk(mu);
        if (busy == 0) {
          job = nullptr;
          return;
        }
      }
      _mm_pause();
    }
  }
};

Pool* g_pool = nullptr;
std::mutex g_run_mu;

void execute(Job& J) {
  const auto t0 = std::chrono::steady_clock::now();
  if (g_pool && !g_pool->th.empty() && J.n >= g_par_min) {
    std::lock_guard<std::mutex> lk(g_run_mu);
    g_pool->run(&J);
  } else {
    const int64_t nu = n_units(J);
    for (int64_t u = 0; u < nu; u++) run_unit(J, u);
  }
  g_jobs.fetch_add(1);
  g_rows.fetch_add(J.n);
  g_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}

Job* make_job(const void* table, int64_t vocab, int64_t row_bytes, const void* ids, int ids64, void* out, int64_t n) {
  Job* J = new Job();
  J->table = static_cast<const uint8_t*>(table);
  J->vocab = vocab;
  J->row_bytes = row_bytes;
  J->ids = ids;
  J->ids64 = ids64;
  J->out = static_cast<uint8_t*>(out);
  J->n = n;
  return J;
}

void CUDART_CB host_fn(void* arg) {
  Job* J = static_cast<Job*>(arg);
  try {
    execute(*J);
  } catch (...) {
    g_errors.fetch_add(1);
  }
  delete J;
}
}  // namespace

extern "C" {
// nthreads: pool size including the calling thread (1 = no pool); par_min_rows: smallest gather that uses the pool
int emb_init(int nthreads, int spin_us, int64_t par_min_rows) {
  if (g_pool) return 0;
  g_par_min = std::max<int64_t>(1, par_min_rows);
  g_pool = new Pool();
  g_pool->spin_us = spin_us;
  g_pool->start(std::max(0, nthreads - 1));
  return 0;
}

// synchronous (tests)
int emb_gather(const void* table, int64_t vocab, int64_t row_bytes, const void* ids, int ids64, void* out, int64_t n) {
  Job* J = make_job(table, vocab, row_bytes, ids, ids64, out, n);
  try {
    execute(*J);
  } catch (...) {
    delete J;
    g_errors.fetch_add(1);
    return -1;
  }
  delete J;
  return 0;
}

// asynchronous: runs when `stream` reaches this point; blocks that stream until the rows are in `out`
int emb_enqueue(void* stream, const void* table, int64_t vocab, int64_t row_bytes, const void* ids, int ids64,
                void* out, int64_t n) {
  Job* J = make_job(table, vocab, row_bytes, ids, ids64, out, n);
  const cudaError_t e = cudaLaunchHostFunc(static_cast<cudaStream_t>(stream), host_fn, J);
  if (e != cudaSuccess) {
    delete J;
    g_errors.fetch_add(1);
    return static_cast<int>(e);
  }
  return 0;
}

int64_t emb_errors() { return g_errors.load(); }
int64_t emb_jobs() { return g_jobs.load(); }
int64_t emb_rows() { return g_rows.load(); }
int64_t emb_busy_ns() { return g_ns.load(); }
}
