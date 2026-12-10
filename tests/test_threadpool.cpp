#include <atomic>
#include <chrono>
#include <numeric>
#include <thread>
#include <vector>

#include "test_util.h"
#include "threadpool.h"

using namespace llm;

TEST(run_visits_every_thread_once) {
    for (int nth : {1, 2, 3, 8}) {
        ThreadPool pool(nth);
        CHECK_EQ(pool.size(), nth);
        for (int rep = 0; rep < 200; ++rep) {
            std::vector<std::atomic<int>> hits(static_cast<size_t>(nth));
            for (auto& h : hits) h = 0;
            pool.run([&](int tid, int n) {
                CHECK_EQ(n, nth);
                hits[static_cast<size_t>(tid)].fetch_add(1);
            });
            for (auto& h : hits) CHECK_EQ(h.load(), 1);
        }
    }
}

TEST(parallel_for_covers_all_items_exactly_once) {
    ThreadPool pool(6);
    for (int n_items : {0, 1, 2, 5, 6, 7, 100, 4097}) {
        std::vector<std::atomic<int>> seen(static_cast<size_t>(n_items) + 1);
        for (auto& s : seen) s = 0;
        pool.parallel_for(n_items, [&](int i, int tid) {
            CHECK(tid >= 0 && tid < 6);
            seen[static_cast<size_t>(i)].fetch_add(1);
        });
        for (int i = 0; i < n_items; ++i) CHECK_EQ(seen[static_cast<size_t>(i)].load(), 1);
        CHECK_EQ(seen[static_cast<size_t>(n_items)].load(), 0);
    }
}

TEST(workers_park_and_wake_correctly) {
    // Long idle gaps force the workers into the condition-variable path; no wake-up may be lost.
    ThreadPool pool(4);
    std::atomic<long> total{0};
    for (int rep = 0; rep < 12; ++rep) {
        if (rep % 3 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(40));
        pool.parallel_for(64, [&](int i, int) { total.fetch_add(i); });
    }
    CHECK_EQ(total.load(), 12L * (63 * 64 / 2));
}

TEST(results_are_visible_after_run_returns) {
    ThreadPool pool(5);
    std::vector<long> part(5, 0);
    for (int rep = 0; rep < 500; ++rep) {
        pool.run([&](int tid, int) { part[static_cast<size_t>(tid)] = rep * 10 + tid; });
        for (int t = 0; t < 5; ++t) CHECK_EQ(part[static_cast<size_t>(t)], rep * 10 + t);
    }
}

TEST_MAIN()
