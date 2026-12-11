// Minimal unit-test harness (no external dependencies).
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace testutil {

struct Registry {
    std::vector<std::pair<std::string, std::function<void()>>> tests;
    int failures = 0;
    int checks = 0;
    int skipped = 0;
    static Registry& get() {
        static Registry r;
        return r;
    }
};

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        Registry::get().tests.emplace_back(name, std::move(fn));
    }
};

inline int run_all(int argc, char** argv) {
    auto& r = Registry::get();
    int ran = 0;
    for (auto& t : r.tests) {
        if (argc > 1 && t.first.find(argv[1]) == std::string::npos) continue;
        const int before = r.failures;
        std::printf("[ RUN  ] %s\n", t.first.c_str());
        std::fflush(stdout);
        t.second();
        std::printf("[ %s ] %s\n", r.failures == before ? " OK " : "FAIL", t.first.c_str());
        ++ran;
    }
    std::printf("%d test(s) run, %d check(s), %d failure(s), %d SKIPPED\n", ran, r.checks, r.failures, r.skipped);
    if (r.skipped) std::printf("WARNING: %d check group(s) were SKIPPED because their input files are missing (see the SKIPPED lines above)\n", r.skipped);
    return r.failures == 0 ? 0 : 1;
}

}  // namespace testutil

// Records a skipped check group (e.g. real-model goldens when the models are absent) and prints a visible line. Setting the
// environment variable LLM_REQUIRE_MODELS=1 turns every skip into a failure.
#define SKIP(msg)                                                                         \
    do {                                                                                  \
        ++testutil::Registry::get().skipped;                                              \
        std::printf("  SKIPPED: %s\n", std::string(msg).c_str());                         \
        const char* req_ = std::getenv("LLM_REQUIRE_MODELS");                             \
        if (req_ && *req_ && *req_ != '0') {                                              \
            ++testutil::Registry::get().failures;                                         \
            std::printf("  FAILED: LLM_REQUIRE_MODELS is set\n");                         \
        }                                                                                 \
    } while (0)

#define TEST(name)                                                         \
    static void test_##name();                                             \
    static testutil::Registrar registrar_##name(#name, test_##name);       \
    static void test_##name()

#define CHECK(cond)                                                                       \
    do {                                                                                  \
        ++testutil::Registry::get().checks;                                               \
        if (!(cond)) {                                                                    \
            ++testutil::Registry::get().failures;                                         \
            std::printf("  CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
        }                                                                                 \
    } while (0)

#define CHECK_EQ(a, b)                                                                    \
    do {                                                                                  \
        ++testutil::Registry::get().checks;                                               \
        if (!((a) == (b))) {                                                              \
            ++testutil::Registry::get().failures;                                         \
            std::printf("  CHECK_EQ failed at %s:%d: %s == %s\n", __FILE__, __LINE__, #a, #b); \
        }                                                                                 \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                             \
    do {                                                                                  \
        ++testutil::Registry::get().checks;                                               \
        const double da_ = static_cast<double>(a), db_ = static_cast<double>(b);          \
        if (!(std::fabs(da_ - db_) <= static_cast<double>(tol))) {                        \
            ++testutil::Registry::get().failures;                                         \
            std::printf("  CHECK_NEAR failed at %s:%d: %s=%.9g vs %s=%.9g (tol %g)\n",    \
                        __FILE__, __LINE__, #a, da_, #b, db_, static_cast<double>(tol));  \
        }                                                                                 \
    } while (0)

#define CHECK_THROWS(expr)                                                                \
    do {                                                                                  \
        ++testutil::Registry::get().checks;                                               \
        bool threw_ = false;                                                              \
        try { (void)(expr); } catch (const std::exception&) { threw_ = true; }            \
        if (!threw_) {                                                                    \
            ++testutil::Registry::get().failures;                                         \
            std::printf("  CHECK_THROWS failed at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        }                                                                                 \
    } while (0)

#define TEST_MAIN() \
    int main(int argc, char** argv) { return testutil::run_all(argc, argv); }
