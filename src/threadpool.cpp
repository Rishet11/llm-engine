#include "threadpool.h"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define LLM_CPU_RELAX() _mm_pause()
#elif defined(__aarch64__)
#define LLM_CPU_RELAX() __asm__ __volatile__("yield")
#else
#define LLM_CPU_RELAX() ((void)0)
#endif

namespace llm {

namespace {
constexpr int kSpinIterations = 20000;  // ~ a few hundred microseconds before a worker parks
}

ThreadPool::ThreadPool(int n_threads) : n_threads_(n_threads < 1 ? 1 : n_threads) {
    workers_.reserve(static_cast<size_t>(n_threads_ - 1));
    for (int t = 1; t < n_threads_; ++t) workers_.emplace_back([this, t] { worker_loop(t); });
}

ThreadPool::~ThreadPool() {
    stop_.store(true, std::memory_order_seq_cst);
    {
        std::lock_guard<std::mutex> lk(mu_);
    }
    cv_.notify_all();
    for (auto& w : workers_) w.join();
}

void ThreadPool::dispatch(Call call, void* ctx) {
    call_ = call;
    ctx_ = ctx;
    remaining_.store(n_threads_ - 1, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_seq_cst);  // publishes call_/ctx_/remaining_
    if (sleepers_.load(std::memory_order_seq_cst) > 0) {
        {
            std::lock_guard<std::mutex> lk(mu_);  // pairs with the predicate check in worker_loop
        }
        cv_.notify_all();
    }
    call(ctx, 0, n_threads_);
    while (remaining_.load(std::memory_order_acquire) != 0) LLM_CPU_RELAX();
}

void ThreadPool::worker_loop(int tid) {
    uint32_t seen = 0;
    for (;;) {
        uint32_t e;
        int spins = 0;
        while ((e = epoch_.load(std::memory_order_acquire)) == seen) {
            if (stop_.load(std::memory_order_relaxed)) return;
            if (++spins < kSpinIterations) {
                LLM_CPU_RELAX();
                continue;
            }
            std::unique_lock<std::mutex> lk(mu_);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lk, [&] { return epoch_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_seq_cst); });
            sleepers_.fetch_sub(1, std::memory_order_seq_cst);
            spins = 0;
        }
        if (stop_.load(std::memory_order_relaxed)) return;
        seen = e;
        call_(ctx_, tid, n_threads_);
        remaining_.fetch_sub(1, std::memory_order_release);
    }
}

}  // namespace llm
