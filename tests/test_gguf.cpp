#include <cstdio>
#include <cstring>

#include "gguf_builder.h"
#include "llm/gguf.h"
#include "test_util.h"

using namespace llm;
using testutil::GGUFBuilder;

TEST(gguf_metadata_all_types) {
    GGUFBuilder b;
    b.kv_str("general.architecture", "llama")
        .kv_u32("llama.block_count", 16)
        .kv_i32("neg", -5)
        .kv_u64("big", 1ull << 40)
        .kv_f32("eps", 1e-5f)
        .kv_f64("d", 0.125)
        .kv_bool("flag", true)
        .kv_str_arr("tokens", {"a", "bb", "", "ccc"})
        .kv_i32_arr("types", {1, 3, -2})
        .kv_f32_arr("scores", {0.5f, -1.5f});
    const auto img = b.build();
    auto f = GGUFFile::from_memory(img.data(), img.size());
    CHECK_EQ(f->version(), 3u);
    CHECK_EQ(f->get_string("general.architecture"), std::string("llama"));
    CHECK_EQ(f->get_int("llama.block_count", 0), 16);
    CHECK_EQ(f->get_int("neg", 0), -5);
    CHECK_EQ(f->get_int("big", 0), 1ll << 40);
    CHECK_NEAR(f->get_double("eps", 0), 1e-5, 1e-12);
    CHECK_NEAR(f->get_double("d", 0), 0.125, 0);
    CHECK_EQ(f->get_bool("flag", false), true);
    CHECK_EQ(f->get_int("missing", 42), 42);
    const auto& toks = f->get("tokens");
    CHECK(toks.is_array());
    CHECK_EQ(toks.count, 4u);
    CHECK_EQ(toks.str_arr[1], std::string("bb"));
    CHECK_EQ(toks.str_arr[2], std::string(""));
    const auto& ty = f->get("types");
    CHECK_EQ(ty.arr_int(0), 1);
    CHECK_EQ(ty.arr_int(2), -2);
    CHECK_NEAR(f->get("scores").arr_double(1), -1.5, 0);
    CHECK_THROWS(ty.arr_int(3));
    CHECK_THROWS(f->get("nonexistent"));
    CHECK_EQ(f->keys().front(), std::string("general.architecture"));
}

TEST(gguf_tensors_alignment_and_offsets) {
    for (uint32_t align : {32u, 64u}) {
        GGUFBuilder b;
        b.alignment(align);
        std::vector<float> a(6), c(10);
        for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(i) + 0.5f;
        for (size_t i = 0; i < c.size(); ++i) c[i] = -static_cast<float>(i);
        b.tensor_f32("a.weight", {3, 2}, a);
        b.tensor_f32("c.weight", {10}, c);
        // one q8_0 tensor: 1 row of 64 elements = 2 blocks of 34 bytes
        std::vector<uint8_t> q(68, 7);
        b.tensor("q.weight", {64, 1}, DType::Q8_0, q.data(), q.size());
        const auto img = b.build();
        auto f = GGUFFile::from_memory(img.data(), img.size());
        CHECK_EQ(f->alignment(), align);
        CHECK_EQ(f->data_offset() % align, 0u);
        const auto* ta = f->find_tensor("a.weight");
        const auto* tc = f->find_tensor("c.weight");
        const auto* tq = f->find_tensor("q.weight");
        CHECK(ta && tc && tq);
        CHECK_EQ(ta->ne[0], 3);
        CHECK_EQ(ta->ne[1], 2);
        CHECK_EQ(ta->nbytes, 24u);
        CHECK_EQ(tc->offset % align, 0u);
        CHECK_EQ(tq->nbytes, 68u);
        CHECK(tq->type == DType::Q8_0);
        float v;
        std::memcpy(&v, ta->data + 4 * 5, 4);
        CHECK_NEAR(v, 5.5, 0);
        std::memcpy(&v, tc->data + 4 * 9, 4);
        CHECK_NEAR(v, -9.0, 0);
        CHECK_EQ(tq->data[67], 7);
        CHECK(f->find_tensor("nope") == nullptr);
    }
}

TEST(gguf_rejects_malformed) {
    GGUFBuilder b;
    b.kv_str("k", "v");
    std::vector<float> a(8, 1.f);
    b.tensor_f32("t", {8}, a);
    auto img = b.build();
    // truncated anywhere must throw, never crash
    for (size_t cut : {size_t(0), size_t(3), size_t(10), size_t(30), img.size() - 1, img.size() - 20}) {
        CHECK_THROWS(GGUFFile::from_memory(img.data(), cut));
    }
    // bad magic
    auto bad = img;
    bad[0] = 'X';
    CHECK_THROWS(GGUFFile::from_memory(bad.data(), bad.size()));
    // bad version
    bad = img;
    bad[4] = 9;
    CHECK_THROWS(GGUFFile::from_memory(bad.data(), bad.size()));
    // absurd tensor count
    bad = img;
    uint64_t huge = 1ull << 60;
    std::memcpy(&bad[8], &huge, 8);
    CHECK_THROWS(GGUFFile::from_memory(bad.data(), bad.size()));
    // absurd kv count
    bad = img;
    std::memcpy(&bad[16], &huge, 8);
    CHECK_THROWS(GGUFFile::from_memory(bad.data(), bad.size()));
    // the good image still parses
    CHECK(GGUFFile::from_memory(img.data(), img.size()) != nullptr);
}

TEST(gguf_rejects_bad_tensor_geometry) {
    {   // q4_0 row length not a multiple of 32
        GGUFBuilder b;
        std::vector<uint8_t> d(36, 0);
        b.tensor("t", {48}, DType::Q4_0, d.data(), d.size());
        const auto img = b.build();
        CHECK_THROWS(GGUFFile::from_memory(img.data(), img.size()));
    }
    {   // duplicate keys
        GGUFBuilder b;
        b.kv_u32("x", 1).kv_u32("x", 2);
        const auto img = b.build();
        CHECK_THROWS(GGUFFile::from_memory(img.data(), img.size()));
    }
    {   // tensor data shorter than declared
        GGUFBuilder b;
        std::vector<float> a(4, 1.f);
        b.tensor("t", {16}, DType::F32, a.data(), 16);  // declares 64 bytes, supplies 16
        const auto img = b.build();
        CHECK_THROWS(GGUFFile::from_memory(img.data(), img.size()));
    }
}

TEST(gguf_open_file_mmap) {
    GGUFBuilder b;
    b.kv_str("general.architecture", "qwen2");
    std::vector<float> a(32, 3.0f);
    b.tensor_f32("w", {32}, a);
    const std::string path = "/tmp/llm_test_gguf_open.gguf";
    b.write_file(path);
    {
        auto f = GGUFFile::open(path);
        CHECK_EQ(f->get_string("general.architecture"), std::string("qwen2"));
        const auto* t = f->find_tensor("w");
        CHECK(t != nullptr);
        float v;
        std::memcpy(&v, t->data + 4 * 31, 4);
        CHECK_NEAR(v, 3.0, 0);
        f->advise_willneed();
    }
    CHECK_THROWS(GGUFFile::open("/tmp/definitely/not/here.gguf"));
    std::remove(path.c_str());
}

TEST(dtype_table) {
    CHECK_EQ(dtype_row_bytes(DType::Q4_0, 64), 36u);
    CHECK_EQ(dtype_row_bytes(DType::Q8_0, 64), 68u);
    CHECK_EQ(dtype_row_bytes(DType::F16, 10), 20u);
    CHECK_EQ(dtype_row_bytes(DType::F32, 10), 40u);
    CHECK_THROWS(dtype_row_bytes(DType::Q4_0, 33));
    CHECK(!dtype_info(9999u).known);
}

TEST_MAIN()
