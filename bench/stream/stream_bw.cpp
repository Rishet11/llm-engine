// STREAM-style memory bandwidth benchmark (copy / scale / add / triad) plus a pure read-reduction kernel.
//
// The read-reduction kernels (static and dynamic chunk scheduling) are the roofline for LLM token generation: decoding streams every weight byte once per token and
// does very little arithmetic per byte, so tokens/s <= read bandwidth / bytes read per token.
//
//   stream_bw [--mb 512] [--iters 15] [--threads 1,2,4,8 | --max-threads 8] [--csv FILE]
//
// Three arrays a,b,c of --mb MiB each (default 512 MiB each = 1.5 GiB total, >> the 32 MiB L3 per CCX), doubles.
// Each kernel is run --iters times after one warm-up pass; the best (and mean) rate is reported. Bytes follow the STREAM
// convention (write-allocate traffic is not counted): copy/scale 2 arrays, add/triad 3 arrays, read 1 array.
// Memory is first-touched by the thread that later processes the same static chunk (OpenMP static schedule). Threads are
// not pinned, matching llama.cpp's default (cpu_mask 0, non-strict).
#include <omp.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static double read_sum(const double * a, size_t n) {
    double total = 0.0;
#pragma omp parallel reduction(+ : total)
    {
        const int nt = omp_get_num_threads(), t = omp_get_thread_num();
        const size_t chunk = (n + nt - 1) / nt;
        const size_t lo = std::min(n, (size_t) t * chunk), hi = std::min(n, lo + chunk);
        size_t i = lo;
        __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
        for (; i + 16 <= hi; i += 16) {          // 4 independent accumulators, 128 bytes per iteration
            s0 = _mm256_add_pd(s0, _mm256_loadu_pd(a + i));
            s1 = _mm256_add_pd(s1, _mm256_loadu_pd(a + i + 4));
            s2 = _mm256_add_pd(s2, _mm256_loadu_pd(a + i + 8));
            s3 = _mm256_add_pd(s3, _mm256_loadu_pd(a + i + 12));
        }
        double tail = 0.0;
        for (; i < hi; i++) tail += a[i];
        s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        alignas(32) double v[4];
        _mm256_store_pd(v, s0);
        total += v[0] + v[1] + v[2] + v[3] + tail;
    }
    return total;
}

// Same reduction but with dynamic chunk scheduling (threads grab 1 MiB chunks from an atomic counter): robust against a thread
// being descheduled by another process on a shared VM, like llama.cpp's own chunked matmul work distribution.
static double read_sum_dyn(const double * a, size_t n) {
    constexpr size_t CH = (1u << 20) / sizeof(double);
    const size_t nchunks = (n + CH - 1) / CH;
    std::atomic<size_t> next(0);
    double total = 0.0;
#pragma omp parallel reduction(+ : total)
    {
        __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
        double tail = 0.0;
        for (size_t c = next.fetch_add(1, std::memory_order_relaxed); c < nchunks; c = next.fetch_add(1, std::memory_order_relaxed)) {
            size_t i = c * CH;
            const size_t hi = std::min(n, i + CH);
            for (; i + 16 <= hi; i += 16) {
                s0 = _mm256_add_pd(s0, _mm256_loadu_pd(a + i));
                s1 = _mm256_add_pd(s1, _mm256_loadu_pd(a + i + 4));
                s2 = _mm256_add_pd(s2, _mm256_loadu_pd(a + i + 8));
                s3 = _mm256_add_pd(s3, _mm256_loadu_pd(a + i + 12));
            }
            for (; i < hi; i++) tail += a[i];
        }
        s0 = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        alignas(32) double v[4];
        _mm256_store_pd(v, s0);
        total += v[0] + v[1] + v[2] + v[3] + tail;
    }
    return total;
}

int main(int argc, char ** argv) {
    size_t mb = 512;
    int iters = 15;
    std::vector<int> threads;
    std::string csv;
    int max_threads = omp_get_num_procs();
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto val = [&]() { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); } return std::string(argv[++i]); };
        if (k == "--mb") mb = strtoul(val().c_str(), nullptr, 10);
        else if (k == "--iters") iters = atoi(val().c_str());
        else if (k == "--max-threads") max_threads = atoi(val().c_str());
        else if (k == "--csv") csv = val();
        else if (k == "--threads") {
            std::string s = val();
            size_t p = 0;
            while (p < s.size()) { size_t q = s.find(',', p); threads.push_back(atoi(s.substr(p, q == std::string::npos ? q : q - p).c_str())); if (q == std::string::npos) break; p = q + 1; }
        } else { fprintf(stderr, "unknown arg %s\n", k.c_str()); return 1; }
    }
    if (threads.empty()) for (int t = 1; t <= max_threads; t++) threads.push_back(t);

    const size_t n = mb * 1024 * 1024 / sizeof(double);
    double * a = (double *) aligned_alloc(64, n * sizeof(double));
    double * b = (double *) aligned_alloc(64, n * sizeof(double));
    double * c = (double *) aligned_alloc(64, n * sizeof(double));
    if (!a || !b || !c) { fprintf(stderr, "allocation failed\n"); return 1; }

    FILE * fcsv = csv.empty() ? nullptr : fopen(csv.c_str(), "w");
    if (fcsv) fprintf(fcsv, "threads,kernel,best_gbps,mean_gbps,min_gbps,iters,array_mib\n");
    printf("STREAM-style bandwidth: 3 arrays x %zu MiB (%.2f GiB total), %d iterations (+1 warm-up), best/mean GB/s (1e9 B/s)\n",
           mb, 3.0 * mb / 1024.0, iters);
    printf("%7s | %10s %10s %10s %10s | %10s %10s\n", "threads", "copy", "scale", "add", "triad", "read-sum", "read-dyn");
    const double scalar = 3.0;
    double sink = 0.0;
    for (int nt : threads) {
        omp_set_num_threads(nt);
        // first touch with the same static partition the kernels use
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }

        enum { COPY, SCALE, ADD, TRIAD, READ, READ_DYN, NK };
        const double bytes[NK] = {2.0 * n * 8, 2.0 * n * 8, 3.0 * n * 8, 3.0 * n * 8, 1.0 * n * 8, 1.0 * n * 8};
        const char * names[NK] = {"copy", "scale", "add", "triad", "read", "read_dyn"};
        std::vector<double> times[NK];
        for (int it = 0; it <= iters; it++) {
            double t0, t1;
            t0 = now();
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) c[i] = a[i];
            t1 = now(); if (it) times[COPY].push_back(t1 - t0);

            t0 = now();
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) b[i] = scalar * c[i];
            t1 = now(); if (it) times[SCALE].push_back(t1 - t0);

            t0 = now();
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
            t1 = now(); if (it) times[ADD].push_back(t1 - t0);

            t0 = now();
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i++) a[i] = b[i] + scalar * c[i];
            t1 = now(); if (it) times[TRIAD].push_back(t1 - t0);

            t0 = now();
            sink += read_sum(a, n);
            t1 = now(); if (it) times[READ].push_back(t1 - t0);

            t0 = now();
            sink += read_sum_dyn(a, n);
            t1 = now(); if (it) times[READ_DYN].push_back(t1 - t0);
        }
        double best[NK], mean[NK], worst[NK];
        for (int k = 0; k < NK; k++) {
            double tmin = 1e30, tsum = 0, tmax = 0;
            for (double t : times[k]) { tmin = std::min(tmin, t); tmax = std::max(tmax, t); tsum += t; }
            best[k] = bytes[k] / tmin / 1e9;
            mean[k] = bytes[k] / (tsum / times[k].size()) / 1e9;
            worst[k] = bytes[k] / tmax / 1e9;
            if (fcsv) fprintf(fcsv, "%d,%s,%.3f,%.3f,%.3f,%d,%zu\n", nt, names[k], best[k], mean[k], worst[k], iters, mb);
        }
        printf("%7d | %10.2f %10.2f %10.2f %10.2f | %10.2f %10.2f   (read-dyn mean %.2f, min %.2f)\n", nt, best[COPY], best[SCALE],
               best[ADD], best[TRIAD], best[READ], best[READ_DYN], mean[READ_DYN], worst[READ_DYN]);
        fflush(stdout);
    }
    // keep the compiler honest + sanity check the arithmetic: values are deterministic functions of the loop
    printf("checksum sink=%.6e a[0]=%.6e b[0]=%.6e c[0]=%.6e\n", sink, a[0], b[0], c[0]);
    if (fcsv) fclose(fcsv);
    free(a); free(b); free(c);
    return std::isfinite(sink) ? 0 : 2;
}
