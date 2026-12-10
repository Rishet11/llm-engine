#include "llm/gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstring>
#include <limits>

namespace llm {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "GGUF reader assumes a little-endian host");

// ---------------------------------------------------------------------------------------------
// Type table
// ---------------------------------------------------------------------------------------------

DTypeInfo dtype_info(uint32_t id) {
    switch (id) {
        case 0:  return {"f32", 1, 4, true};
        case 1:  return {"f16", 1, 2, true};
        case 2:  return {"q4_0", 32, 18, true};
        case 3:  return {"q4_1", 32, 20, true};
        case 6:  return {"q5_0", 32, 22, true};
        case 7:  return {"q5_1", 32, 24, true};
        case 8:  return {"q8_0", 32, 34, true};
        case 9:  return {"q8_1", 32, 36, true};
        case 10: return {"q2_K", 256, 84, true};
        case 11: return {"q3_K", 256, 110, true};
        case 12: return {"q4_K", 256, 144, true};
        case 13: return {"q5_K", 256, 176, true};
        case 14: return {"q6_K", 256, 210, true};
        case 15: return {"q8_K", 256, 292, true};
        case 16: return {"iq2_xxs", 256, 66, true};
        case 17: return {"iq2_xs", 256, 74, true};
        case 18: return {"iq3_xxs", 256, 98, true};
        case 19: return {"iq1_s", 256, 50, true};
        case 20: return {"iq4_nl", 32, 18, true};
        case 21: return {"iq3_s", 256, 110, true};
        case 22: return {"iq2_s", 256, 82, true};
        case 23: return {"iq4_xs", 256, 136, true};
        case 24: return {"i8", 1, 1, true};
        case 25: return {"i16", 1, 2, true};
        case 26: return {"i32", 1, 4, true};
        case 27: return {"i64", 1, 8, true};
        case 28: return {"f64", 1, 8, true};
        case 29: return {"iq1_m", 256, 56, true};
        case 30: return {"bf16", 1, 2, true};
        case 34: return {"tq1_0", 256, 54, true};
        case 35: return {"tq2_0", 256, 66, true};
        default: return {"unknown", 1, 0, false};
    }
}

size_t dtype_row_bytes(DType t, int64_t n) {
    const DTypeInfo info = dtype_info(t);
    if (!info.known || n % info.block_size != 0) {
        throw GGUFError("dtype_row_bytes: invalid element count for type " + std::string(info.name));
    }
    return static_cast<size_t>(n / info.block_size) * info.type_size;
}

// ---------------------------------------------------------------------------------------------
// Value helpers
// ---------------------------------------------------------------------------------------------

bool GGUFValue::is_integer() const {
    switch (type) {
        case GGUFValueType::UINT8: case GGUFValueType::INT8: case GGUFValueType::UINT16:
        case GGUFValueType::INT16: case GGUFValueType::UINT32: case GGUFValueType::INT32:
        case GGUFValueType::UINT64: case GGUFValueType::INT64: case GGUFValueType::BOOL:
            return true;
        default:
            return false;
    }
}

int64_t GGUFValue::as_int() const {
    if (!is_integer()) throw GGUFError("GGUF value is not an integer");
    switch (type) {
        case GGUFValueType::INT8: case GGUFValueType::INT16: case GGUFValueType::INT32:
        case GGUFValueType::INT64:
            return i64;
        default:
            return static_cast<int64_t>(u64);
    }
}

uint64_t GGUFValue::as_uint() const { return static_cast<uint64_t>(as_int()); }

double GGUFValue::as_double() const {
    if (is_float()) return f64;
    if (is_integer()) return static_cast<double>(as_int());
    throw GGUFError("GGUF value is not numeric");
}

bool GGUFValue::as_bool() const {
    if (type == GGUFValueType::BOOL) return u64 != 0;
    return as_int() != 0;
}

const std::string& GGUFValue::as_string() const {
    if (type != GGUFValueType::STRING) throw GGUFError("GGUF value is not a string");
    return str;
}

static size_t scalar_size(GGUFValueType t) {
    switch (t) {
        case GGUFValueType::UINT8: case GGUFValueType::INT8: case GGUFValueType::BOOL: return 1;
        case GGUFValueType::UINT16: case GGUFValueType::INT16: return 2;
        case GGUFValueType::UINT32: case GGUFValueType::INT32: case GGUFValueType::FLOAT32: return 4;
        case GGUFValueType::UINT64: case GGUFValueType::INT64: case GGUFValueType::FLOAT64: return 8;
        default: return 0;
    }
}

int64_t GGUFValue::arr_int(size_t i) const {
    if (!is_array() || elem_type == GGUFValueType::STRING || elem_type == GGUFValueType::FLOAT32 ||
        elem_type == GGUFValueType::FLOAT64) {
        throw GGUFError("GGUF array is not an integer array");
    }
    if (i >= count) throw GGUFError("GGUF array index out of range");
    const uint8_t* p = arr_data + i * scalar_size(elem_type);
    switch (elem_type) {
        case GGUFValueType::UINT8: case GGUFValueType::BOOL: return *p;
        case GGUFValueType::INT8: return static_cast<int8_t>(*p);
        case GGUFValueType::UINT16: { uint16_t v; std::memcpy(&v, p, 2); return v; }
        case GGUFValueType::INT16: { int16_t v; std::memcpy(&v, p, 2); return v; }
        case GGUFValueType::UINT32: { uint32_t v; std::memcpy(&v, p, 4); return v; }
        case GGUFValueType::INT32: { int32_t v; std::memcpy(&v, p, 4); return v; }
        case GGUFValueType::UINT64: { uint64_t v; std::memcpy(&v, p, 8); return static_cast<int64_t>(v); }
        case GGUFValueType::INT64: { int64_t v; std::memcpy(&v, p, 8); return v; }
        default: throw GGUFError("unexpected array element type");
    }
}

double GGUFValue::arr_double(size_t i) const {
    if (!is_array()) throw GGUFError("GGUF value is not an array");
    if (i >= count) throw GGUFError("GGUF array index out of range");
    if (elem_type == GGUFValueType::FLOAT32) {
        float v;
        std::memcpy(&v, arr_data + i * 4, 4);
        return v;
    }
    if (elem_type == GGUFValueType::FLOAT64) {
        double v;
        std::memcpy(&v, arr_data + i * 8, 8);
        return v;
    }
    return static_cast<double>(arr_int(i));
}

// ---------------------------------------------------------------------------------------------
// Bounds-checked cursor
// ---------------------------------------------------------------------------------------------

namespace {

class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    size_t pos() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }
    const uint8_t* ptr() const { return base_ + pos_; }

    void skip(size_t n) {
        need(n);
        pos_ += n;
    }
    template <typename T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string read_string(uint64_t max_len = (1ull << 31)) {
        const uint64_t n = read<uint64_t>();
        if (n > max_len) throw GGUFError("GGUF string length is implausibly large");
        need(static_cast<size_t>(n));
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(n));
        pos_ += static_cast<size_t>(n);
        return s;
    }

private:
    void need(size_t n) const {
        if (n > size_ - pos_) throw GGUFError("unexpected end of GGUF file (truncated or corrupt)");
    }
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

GGUFValue read_scalar(Cursor& c, GGUFValueType t) {
    GGUFValue v;
    v.type = t;
    switch (t) {
        case GGUFValueType::UINT8:   v.u64 = c.read<uint8_t>(); break;
        case GGUFValueType::INT8:    v.i64 = c.read<int8_t>(); break;
        case GGUFValueType::UINT16:  v.u64 = c.read<uint16_t>(); break;
        case GGUFValueType::INT16:   v.i64 = c.read<int16_t>(); break;
        case GGUFValueType::UINT32:  v.u64 = c.read<uint32_t>(); break;
        case GGUFValueType::INT32:   v.i64 = c.read<int32_t>(); break;
        case GGUFValueType::UINT64:  v.u64 = c.read<uint64_t>(); break;
        case GGUFValueType::INT64:   v.i64 = c.read<int64_t>(); break;
        case GGUFValueType::FLOAT32: v.f64 = c.read<float>(); break;
        case GGUFValueType::FLOAT64: v.f64 = c.read<double>(); break;
        case GGUFValueType::BOOL: {
            const uint8_t b = c.read<uint8_t>();
            if (b > 1) throw GGUFError("GGUF bool value out of range");
            v.u64 = b;
            break;
        }
        case GGUFValueType::STRING: v.str = c.read_string(); break;
        default: throw GGUFError("unsupported GGUF scalar value type");
    }
    return v;
}

GGUFValue read_value(Cursor& c, GGUFValueType t) {
    if (t != GGUFValueType::ARRAY) return read_scalar(c, t);

    GGUFValue v;
    v.type = GGUFValueType::ARRAY;
    const uint32_t et = c.read<uint32_t>();
    if (et > static_cast<uint32_t>(GGUFValueType::FLOAT64) || et == static_cast<uint32_t>(GGUFValueType::ARRAY)) {
        throw GGUFError("unsupported GGUF array element type " + std::to_string(et));
    }
    v.elem_type = static_cast<GGUFValueType>(et);
    v.count = c.read<uint64_t>();
    if (v.elem_type == GGUFValueType::STRING) {
        // Each string needs at least 8 bytes of length prefix.
        if (v.count > c.remaining() / 8) throw GGUFError("GGUF string array count exceeds file size");
        v.str_arr.reserve(static_cast<size_t>(v.count));
        for (uint64_t i = 0; i < v.count; ++i) v.str_arr.push_back(c.read_string());
    } else {
        const size_t es = scalar_size(v.elem_type);
        if (v.count > c.remaining() / es) throw GGUFError("GGUF array count exceeds file size");
        v.arr_data = c.ptr();
        c.skip(static_cast<size_t>(v.count) * es);
    }
    return v;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// GGUFFile
// ---------------------------------------------------------------------------------------------

std::unique_ptr<GGUFFile> GGUFFile::open(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) throw GGUFError("cannot open '" + path + "': " + std::strerror(errno));
    struct stat st;
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        throw GGUFError("cannot stat '" + path + "'");
    }
    const size_t size = static_cast<size_t>(st.st_size);
    if (size < 24) {
        ::close(fd);
        throw GGUFError("'" + path + "' is too small to be a GGUF file");
    }
    void* addr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);  // the mapping keeps the file alive
    if (addr == MAP_FAILED) throw GGUFError("mmap of '" + path + "' failed: " + std::strerror(errno));

    std::unique_ptr<GGUFFile> f(new GGUFFile());
    f->path_ = path;
    f->base_ = static_cast<const uint8_t*>(addr);
    f->size_ = size;
    f->mapped_ = true;
    f->parse();  // on throw, ~GGUFFile unmaps
    return f;
}

std::unique_ptr<GGUFFile> GGUFFile::from_memory(const uint8_t* data, size_t size) {
    std::unique_ptr<GGUFFile> f(new GGUFFile());
    f->path_ = "<memory>";
    f->base_ = data;
    f->size_ = size;
    f->mapped_ = false;
    f->parse();
    return f;
}

GGUFFile::~GGUFFile() {
    if (mapped_ && base_) ::munmap(const_cast<uint8_t*>(base_), size_);
}

void GGUFFile::advise_willneed() const {
    if (mapped_) ::madvise(const_cast<uint8_t*>(base_), size_, MADV_WILLNEED);
}

void GGUFFile::parse() {
    Cursor c(base_, size_);
    if (c.remaining() < 4 || std::memcmp(base_, "GGUF", 4) != 0) {
        throw GGUFError("'" + path_ + "' is not a GGUF file (bad magic)");
    }
    c.skip(4);
    version_ = c.read<uint32_t>();
    if (version_ != 2 && version_ != 3) {
        throw GGUFError("unsupported GGUF version " + std::to_string(version_) + " (supported: 2, 3)");
    }
    const uint64_t n_tensors = c.read<uint64_t>();
    const uint64_t n_kv = c.read<uint64_t>();
    // Each KV needs >= 12 bytes (key len, type, smallest value), each tensor info >= 24.
    if (n_kv > c.remaining() / 12) throw GGUFError("GGUF metadata count exceeds file size");
    if (n_tensors > c.remaining() / 24) throw GGUFError("GGUF tensor count exceeds file size");

    kv_.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.read_string(1 << 20);
        const uint32_t vt = c.read<uint32_t>();
        if (vt > static_cast<uint32_t>(GGUFValueType::FLOAT64)) {
            throw GGUFError("unknown GGUF value type " + std::to_string(vt) + " for key '" + key + "'");
        }
        GGUFValue v = read_value(c, static_cast<GGUFValueType>(vt));
        if (kv_.count(key)) throw GGUFError("duplicate GGUF key '" + key + "'");
        key_order_.push_back(key);
        kv_.emplace(std::move(key), std::move(v));
    }

    if (const GGUFValue* a = find("general.alignment")) {
        const int64_t al = a->as_int();
        if (al <= 0 || (al & (al - 1)) != 0 || al > (1 << 20)) {
            throw GGUFError("invalid general.alignment " + std::to_string(al));
        }
        alignment_ = static_cast<uint32_t>(al);
    }

    tensors_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensorInfo t;
        t.name = c.read_string(1 << 16);
        t.n_dims = c.read<uint32_t>();
        if (t.n_dims == 0 || t.n_dims > 4) {
            throw GGUFError("tensor '" + t.name + "' has unsupported rank " + std::to_string(t.n_dims));
        }
        for (uint32_t d = 0; d < t.n_dims; ++d) {
            const uint64_t ne = c.read<uint64_t>();
            if (ne == 0 || ne > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) * 64) {
                throw GGUFError("tensor '" + t.name + "' has an invalid dimension");
            }
            t.ne[d] = static_cast<int64_t>(ne);
        }
        const uint32_t type_id = c.read<uint32_t>();
        const DTypeInfo info = dtype_info(type_id);
        if (!info.known) {
            throw GGUFError("tensor '" + t.name + "' has unknown type id " + std::to_string(type_id));
        }
        t.type = static_cast<DType>(type_id);
        t.offset = c.read<uint64_t>();
        if (t.ne[0] % info.block_size != 0) {
            throw GGUFError("tensor '" + t.name + "': row length " + std::to_string(t.ne[0]) +
                            " is not a multiple of the " + info.name + " block size");
        }
        // Overflow-checked size computation.
        __int128 nb = static_cast<__int128>(t.ne[0] / info.block_size) * static_cast<__int128>(info.type_size);
        for (int d = 1; d < 4; ++d) nb *= t.ne[d];
        if (nb > static_cast<__int128>(size_)) {
            throw GGUFError("tensor '" + t.name + "' is larger than the file");
        }
        t.nbytes = static_cast<size_t>(nb);
        if (t.offset % alignment_ != 0) {
            throw GGUFError("tensor '" + t.name + "' offset is not aligned to " + std::to_string(alignment_));
        }
        if (tensor_index_.count(t.name)) throw GGUFError("duplicate tensor '" + t.name + "'");
        tensor_index_.emplace(t.name, tensors_.size());
        tensors_.push_back(std::move(t));
    }

    const uint64_t al = alignment_;
    data_offset_ = (static_cast<uint64_t>(c.pos()) + al - 1) / al * al;
    if (data_offset_ > size_) throw GGUFError("GGUF data section starts beyond the end of the file");
    const uint64_t data_size = size_ - data_offset_;
    for (auto& t : tensors_) {
        if (t.offset > data_size || t.nbytes > data_size - t.offset) {
            throw GGUFError("tensor '" + t.name + "' extends beyond the end of the file");
        }
        t.data = base_ + data_offset_ + t.offset;
    }
}

const GGUFValue* GGUFFile::find(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

const GGUFValue& GGUFFile::get(const std::string& key) const {
    const GGUFValue* v = find(key);
    if (!v) throw GGUFError("missing GGUF metadata key '" + key + "'");
    return *v;
}

std::string GGUFFile::get_string(const std::string& key, const std::string& def) const {
    const GGUFValue* v = find(key);
    return v ? v->as_string() : def;
}
int64_t GGUFFile::get_int(const std::string& key, int64_t def) const {
    const GGUFValue* v = find(key);
    return v ? v->as_int() : def;
}
double GGUFFile::get_double(const std::string& key, double def) const {
    const GGUFValue* v = find(key);
    return v ? v->as_double() : def;
}
bool GGUFFile::get_bool(const std::string& key, bool def) const {
    const GGUFValue* v = find(key);
    return v ? v->as_bool() : def;
}

const GGUFTensorInfo* GGUFFile::find_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

}  // namespace llm
