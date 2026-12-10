// Persistent thread pool with a spin-then-park wake-up and a spin join, so that a parallel
// region costs about a microsecond when the workers are hot (decode issues ~100 per token).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace llm {

class ThreadPool {
public:
    // n_threads counts the calling thread, i.e. n_threads-1 workers are created.
    explicit ThreadPool(int n_threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return n_threads_; }

    // Runs fn(thread_index, n_threads) on every thread (the caller is thread 0) and returns when
    // all of them are done. Must not be called concurrently or re-entrantly.
    template <typename F>
    void run(F&& fn) {
        if (n_threads_ == 1) {
            fn(0, 1);
            return;
        }
        using Fn = typename std::remove_reference<F>::type;
        Fn* p = &fn;
        dispatch(
            [](void* ctx, int tid, int nth) { (*static_cast<Fn*>(ctx))(tid, nth); }, p);
    }

    // Dynamic work distribution helper: calls fn(i, thread_index) for every i in [0, n_items),
    // items are handed out one at a time from a shared counter.
    template <typename F>
    void parallel_for(int n_items, F&& fn) {
        if (n_items <= 0) return;
        if (n_threads_ == 1 || n_items == 1) {
            for (int i = 0; i < n_items; ++i) fn(i, 0);
            return;
        }
        counter_.store(0, std::memory_order_relaxed);
        run([&](int tid, int) {
            for (;;) {
                const int i = counter_.fetch_add(1, std::memory_order_relaxed);
                if (i >= n_items) break;
                fn(i, tid);
            }
        });
    }

private:
    using Call = void (*)(void*, int, int);
    void dispatch(Call call, void* ctx);
    void worker_loop(int tid);

    int n_threads_;
    std::vector<std::thread> workers_;

    // state shared with workers; padded to avoid false sharing between the hot counters
    alignas(64) std::atomic<uint32_t> epoch_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> counter_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    Call call_ = nullptr;
    void* ctx_ = nullptr;

    std::mutex mu_;
    std::condition_variable cv_;
};

}  // namespace llm
