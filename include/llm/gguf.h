// GGUF container reader (versions 2 and 3), backed by a read-only mmap of the file.
//
// The loader parses the header, the metadata key/value store (including arrays and nested
// string arrays) and the tensor directory, validates every offset/size against the file
// length, and exposes tensor data as zero-copy pointers into the mapping.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace llm {

// Raised for any malformed / unsupported / inconsistent GGUF input.
struct GGUFError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Numeric ids match ggml's `ggml_type` so that files interoperate with llama.cpp.
enum class DType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    TQ1_0 = 34,
    TQ2_0 = 35,
};

struct DTypeInfo {
    const char* name;     // e.g. "q4_0"
    int block_size;       // elements per block
    size_t type_size;     // bytes per block
    bool known;
};

// Returns block geometry for any ggml type id (known=false for ids this table does not list).
DTypeInfo dtype_info(uint32_t type_id);
inline DTypeInfo dtype_info(DType t) { return dtype_info(static_cast<uint32_t>(t)); }
// Bytes needed for `n` contiguous elements of type `t` (n must be a multiple of the block size).
size_t dtype_row_bytes(DType t, int64_t n);

// GGUF metadata value types.
enum class GGUFValueType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5, FLOAT32 = 6, BOOL = 7,
    STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12,
};

struct GGUFValue {
    GGUFValueType type = GGUFValueType::UINT32;

    // Scalars (bool is stored in u64 as 0/1).
    uint64_t u64 = 0;
    int64_t i64 = 0;
    double f64 = 0.0;
    std::string str;

    // Arrays.
    GGUFValueType elem_type = GGUFValueType::UINT32;
    uint64_t count = 0;                 // number of elements
    std::vector<std::string> str_arr;   // when elem_type == STRING
    const uint8_t* arr_data = nullptr;  // numeric arrays: raw little-endian data inside the mapping

    bool is_array() const { return type == GGUFValueType::ARRAY; }
    bool is_string() const { return type == GGUFValueType::STRING; }
    bool is_integer() const;
    bool is_float() const {
        return type == GGUFValueType::FLOAT32 || type == GGUFValueType::FLOAT64;
    }

    // Typed scalar accessors (convert between integer / float widths, throw on type mismatch).
    int64_t as_int() const;
    uint64_t as_uint() const;
    double as_double() const;
    bool as_bool() const;
    const std::string& as_string() const;

    // Numeric array element access (bounds checked).
    int64_t arr_int(size_t i) const;
    double arr_double(size_t i) const;
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    int64_t ne[4] = {1, 1, 1, 1};  // ne[0] is the innermost (contiguous) dimension
    DType type = DType::F32;
    uint64_t offset = 0;           // relative to the start of the data section
    size_t nbytes = 0;
    const uint8_t* data = nullptr; // pointer into the mmap
    int64_t n_elements() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

class GGUFFile {
public:
    // Memory-maps and parses `path`. Throws GGUFError on any problem.
    static std::unique_ptr<GGUFFile> open(const std::string& path);
    // Parses an in-memory image (the buffer must outlive the object). Used by tests.
    static std::unique_ptr<GGUFFile> from_memory(const uint8_t* data, size_t size);
    ~GGUFFile();
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    uint32_t version() const { return version_; }
    uint32_t alignment() const { return alignment_; }
    uint64_t data_offset() const { return data_offset_; }
    size_t file_size() const { return size_; }
    const std::string& path() const { return path_; }

    bool has(const std::string& key) const { return kv_.count(key) != 0; }
    const GGUFValue* find(const std::string& key) const;
    const GGUFValue& get(const std::string& key) const;  // throws if missing
    const std::vector<std::string>& keys() const { return key_order_; }

    // Convenience typed getters with defaults.
    std::string get_string(const std::string& key, const std::string& def = "") const;
    int64_t get_int(const std::string& key, int64_t def) const;
    double get_double(const std::string& key, double def) const;
    bool get_bool(const std::string& key, bool def) const;

    const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }
    const GGUFTensorInfo* find_tensor(const std::string& name) const;

    // Advise the kernel about the access pattern (best effort).
    void advise_willneed() const;

private:
    GGUFFile() = default;
    void parse();

    std::string path_;
    const uint8_t* base_ = nullptr;
    size_t size_ = 0;
    bool mapped_ = false;
    uint32_t version_ = 0;
    uint32_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GGUFValue> kv_;
    std::vector<std::string> key_order_;
    std::vector<GGUFTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

}  // namespace llm
