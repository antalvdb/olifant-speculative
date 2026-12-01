// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Antal van den Bosch
//
// Reader for an Olifant IGTree stored as GGUF (see scripts/ibase_to_gguf.py).
//
// Header-only, no dependencies beyond the C++17 standard library. The file is
// mapped read-only (read into memory on Windows); one olifant_igtree can be
// shared by any number of threads.
//
//   olifant_igtree tree;
//   std::string err;
//   if (!tree.load("olifant-eurlex.gguf", err)) { ... }
//   int32_t window[4] = {...};            // oldest token first; pad with tree.pad_token()
//   olifant_igtree::prediction p = tree.predict(window);
//   if (p.token >= 0 && p.prob() >= 0.8 && p.count >= 3) { ... }

#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fstream>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

class olifant_igtree {
  public:
    struct prediction {
        int32_t  token = -1;  // predicted next token, -1 if none
        uint32_t count = 0;   // training examples behind the predicted token (0 without counts)
        uint32_t total = 0;   // training examples at the matched node (0 without counts)
        uint32_t depth = 0;   // number of context tokens matched, 0 .. window_size
        double prob() const { return total ? double(count) / double(total) : 0.0; }
    };

    olifant_igtree() = default;
    olifant_igtree(const olifant_igtree &) = delete;
    olifant_igtree & operator=(const olifant_igtree &) = delete;
    ~olifant_igtree() { unload(); }

    // With `preload`, the whole file is read once at load time. Without it,
    // the first lookups of a large tree on a cold disk each wait for a page.
    bool load(const std::string & path, std::string & err, bool preload = true) {
        unload();
#ifdef _WIN32
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) { err = "cannot open " + path; return false; }
        buf_.resize(size_t(f.tellg()));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char *>(buf_.data()), std::streamsize(buf_.size()))) { err = "cannot read " + path; return false; }
        map_ = buf_.data();
        size_ = buf_.size();
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + path; return false; }
        struct stat st;
        if (::fstat(fd, &st) != 0) { ::close(fd); err = "cannot stat " + path; return false; }
        size_ = size_t(st.st_size);
        void * p = ::mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) { map_ = nullptr; err = "cannot map " + path; return false; }
        map_ = static_cast<const uint8_t *>(p);
#endif
        if (!parse(err)) { unload(); return false; }
#ifndef _WIN32
        if (preload) {
            ::posix_madvise(const_cast<uint8_t *>(map_), size_, POSIX_MADV_WILLNEED);
            volatile uint8_t sink = 0;
            for (size_t i = 0; i < size_; i += 4096) { sink = sink ^ map_[i]; }
        }
#else
        (void) preload;
#endif
        return true;
    }

    // `window` holds window_size() token IDs, oldest first.
    prediction predict(const int32_t * window) const {
        uint32_t node = 0;
        uint32_t depth = 0;
        for (; depth < window_; depth++) {
            const int32_t tok = window[order_[depth]];
            uint32_t lo = child_offset_[node];
            uint32_t hi = child_offset_[node + 1];
            bool found = false;
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                const int32_t  t   = edge_token_[mid];
                if (t < tok) {
                    lo = mid + 1;
                } else if (t > tok) {
                    hi = mid;
                } else {
                    node = mid;
                    found = true;
                    break;
                }
            }
            if (!found) {
                break;
            }
        }
        prediction r;
        r.token = default_token_[node];
        r.depth = depth;
        if (has_counts_) {
            r.count = default_count_[node];
            r.total = total_count_[node];
        }
        return r;
    }

    uint32_t window_size() const { return window_; }
    uint32_t vocab_size() const { return vocab_size_; }
    uint64_t node_count() const { return n_nodes_; }
    int32_t  pad_token() const { return pad_token_; }
    bool     has_counts() const { return has_counts_; }
    // hash of the vocabulary the tree was built for: fold every token string,
    // in ID order, with vocab_hash_add(), starting from vocab_hash_init()
    uint64_t vocab_hash() const { return vocab_hash_; }
    static uint64_t vocab_hash_init() { return 0xcbf29ce484222325ull; }
    static uint64_t vocab_hash_add(uint64_t h, const char * text) {   // FNV-1a, 64 bits
        for (const char * c = text; *c; c++) { h = (h ^ uint8_t(*c)) * 0x100000001b3ull; }
        return (h ^ uint8_t('\n')) * 0x100000001b3ull;
    }
    const std::string & name() const { return name_; }

  private:
    const uint8_t * map_ = nullptr;
    size_t size_ = 0;

    uint32_t window_ = 0, vocab_size_ = 0;
    uint64_t n_nodes_ = 0;
    int32_t  pad_token_ = -1;
    bool     has_counts_ = false;
    uint64_t vocab_hash_ = 0;
    std::string name_;
#ifdef _WIN32
    std::vector<uint8_t> buf_;
#endif
    std::vector<uint32_t> order_;

    const int32_t *  edge_token_ = nullptr;
    const int32_t *  default_token_ = nullptr;
    const uint32_t * child_offset_ = nullptr;
    const uint32_t * default_count_ = nullptr;
    const uint32_t * total_count_ = nullptr;

    void unload() {
#ifdef _WIN32
        buf_.clear();
#else
        if (map_) {
            ::munmap(const_cast<uint8_t *>(map_), size_);
        }
#endif
        map_ = nullptr;
        size_ = 0;
        edge_token_ = default_token_ = nullptr;
        child_offset_ = default_count_ = total_count_ = nullptr;
    }

    // Minimal GGUF v3 parser: only what the converter writes.
    struct cursor {
        const uint8_t * p;
        const uint8_t * end;
        bool ok = true;
        template <typename T> T get() {
            T v{};
            if (size_t(end - p) < sizeof(T)) { ok = false; return v; }
            std::memcpy(&v, p, sizeof(T));
            p += sizeof(T);
            return v;
        }
        std::string str() {
            const uint64_t n = get<uint64_t>();
            if (!ok || uint64_t(end - p) < n) { ok = false; return {}; }
            std::string s(reinterpret_cast<const char *>(p), size_t(n));
            p += n;
            return s;
        }
    };

    static size_t scalar_size(uint32_t type) {
        switch (type) {
            case 0: case 1: case 7: return 1;      // uint8, int8, bool
            case 2: case 3: return 2;              // uint16, int16
            case 4: case 5: case 6: return 4;      // uint32, int32, float32
            case 10: case 11: case 12: return 8;   // uint64, int64, float64
            default: return 0;
        }
    }

    bool parse(std::string & err) {
        cursor c{map_, map_ + size_};
        if (size_ < 24 || std::memcmp(map_, "GGUF", 4) != 0) { err = "not a GGUF file"; return false; }
        c.p += 4;
        const uint32_t version = c.get<uint32_t>();
        const uint64_t n_tensors = c.get<uint64_t>();
        const uint64_t n_kv = c.get<uint64_t>();
        if (version < 2) { err = "unsupported GGUF version"; return false; }

        uint32_t alignment = 32;
        std::string arch;
        for (uint64_t i = 0; i < n_kv && c.ok; i++) {
            const std::string key = c.str();
            const uint32_t type = c.get<uint32_t>();
            if (type == 8) {                               // string
                const std::string v = c.str();
                if (key == "general.architecture") arch = v;
                else if (key == "general.name") name_ = v;
            } else if (type == 9) {                        // array
                const uint32_t et = c.get<uint32_t>();
                const uint64_t n = c.get<uint64_t>();
                if (et == 8) {
                    for (uint64_t j = 0; j < n && c.ok; j++) c.str();
                } else if (key == "igtree.feature_order" && et == 5) {
                    for (uint64_t j = 0; j < n && c.ok; j++) order_.push_back(uint32_t(c.get<int32_t>()));
                } else {
                    const size_t sz = scalar_size(et);
                    if (!sz || n > uint64_t(c.end - c.p) / sz) { c.ok = false; break; }
                    c.p += n * sz;
                }
            } else {
                const size_t sz = scalar_size(type);
                if (!sz || size_t(c.end - c.p) < sz) { c.ok = false; break; }
                uint64_t v = 0;
                std::memcpy(&v, c.p, sz);
                c.p += sz;
                if (key == "general.alignment") alignment = uint32_t(v);
                else if (key == "igtree.window_size") window_ = uint32_t(v);
                else if (key == "igtree.vocab_size") vocab_size_ = uint32_t(v);
                else if (key == "igtree.node_count") n_nodes_ = v;
                else if (key == "igtree.vocab_hash") vocab_hash_ = v;
                else if (key == "igtree.pad_token_id") pad_token_ = int32_t(uint32_t(v));
                else if (key == "igtree.has_counts") has_counts_ = v != 0;
            }
        }
        if (!c.ok) { err = "truncated GGUF metadata"; return false; }
        if (arch != "olifant-igtree") { err = "not an Olifant IGTree file (architecture '" + arch + "')"; return false; }
        if (alignment == 0 || window_ == 0 || order_.size() != window_ || n_nodes_ == 0) {
            err = "incomplete IGTree metadata";
            return false;
        }
        for (uint32_t o : order_) {
            if (o >= window_) { err = "invalid feature order"; return false; }
        }
        if (n_nodes_ >= UINT32_MAX) { err = "too many nodes"; return false; }   // node indices are 32 bits
        if (vocab_size_ == 0 || vocab_size_ > uint32_t(INT32_MAX)) { err = "invalid vocabulary size"; return false; }

        struct tensor_info { std::string name; uint64_t n; uint64_t offset; };
        std::vector<tensor_info> infos;
        for (uint64_t i = 0; i < n_tensors && c.ok; i++) {
            tensor_info t;
            t.name = c.str();
            const uint32_t n_dims = c.get<uint32_t>();
            t.n = 1;
            for (uint32_t d = 0; d < n_dims && c.ok; d++) {
                const uint64_t dim = c.get<uint64_t>();
                if (dim != 0 && t.n > UINT64_MAX / dim) { err = "tensor " + t.name + " is too large"; return false; }
                t.n *= dim;
            }
            const uint32_t type = c.get<uint32_t>();
            t.offset = c.get<uint64_t>();
            if (type != 26) { err = "tensor " + t.name + " is not int32"; return false; }
            infos.push_back(std::move(t));
        }
        if (!c.ok) { err = "truncated GGUF tensor table"; return false; }
        const size_t header = size_t(c.p - map_);
        const size_t data = header + (alignment - header % alignment) % alignment;
        if (data > size_) { err = "truncated GGUF file"; return false; }
        const uint64_t n_data = size_ - data;

        auto find = [&](const char * name, uint64_t n, const void *& out) {
            for (const auto & t : infos) {
                if (t.name == name) {
                    if (t.n != n || t.offset > n_data || n > (n_data - t.offset) / 4) return false;
                    out = map_ + data + t.offset;
                    return true;
                }
            }
            return false;
        };
        const void * p = nullptr;
        if (!find("igtree.edge_token", n_nodes_, p)) { err = "missing igtree.edge_token"; return false; }
        edge_token_ = static_cast<const int32_t *>(p);
        if (!find("igtree.default_token", n_nodes_, p)) { err = "missing igtree.default_token"; return false; }
        default_token_ = static_cast<const int32_t *>(p);
        if (!find("igtree.child_offset", n_nodes_ + 1, p)) { err = "missing igtree.child_offset"; return false; }
        child_offset_ = static_cast<const uint32_t *>(p);
        if (has_counts_) {
            if (!find("igtree.default_count", n_nodes_, p)) { err = "missing igtree.default_count"; return false; }
            default_count_ = static_cast<const uint32_t *>(p);
            if (!find("igtree.total_count", n_nodes_, p)) { err = "missing igtree.total_count"; return false; }
            total_count_ = static_cast<const uint32_t *>(p);
        }
        return validate(err);
    }

    // The arrays come from a file: check everything predict() relies on, so
    // that a damaged file is refused here and cannot make a lookup read
    // outside the arrays or return a token the model does not have.
    // One pass over three of the arrays, at load time.
    bool validate(std::string & err) const {
        if (child_offset_[0] != 1 || child_offset_[n_nodes_] != n_nodes_) {
            err = "inconsistent child offsets";
            return false;
        }
        for (uint64_t i = 0; i < n_nodes_; i++) {
            const uint32_t lo = child_offset_[i];
            const uint32_t hi = child_offset_[i + 1];
            if (lo > hi || lo <= i || hi > n_nodes_) { // children follow their parent (breadth-first order)
                err = "inconsistent child offsets";
                return false;
            }
            for (uint32_t j = lo + 1; j < hi; j++) {   // binary search needs sorted, distinct edges
                if (edge_token_[j - 1] >= edge_token_[j]) {
                    err = "children of a node are not sorted by token";
                    return false;
                }
            }
            if (default_token_[i] >= int32_t(vocab_size_)) {
                err = "predicted token outside the vocabulary";
                return false;
            }
        }
        return true;
    }
};
