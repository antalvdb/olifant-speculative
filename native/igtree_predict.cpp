// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Antal van den Bosch
//
// Test program for olifant_igtree.h.
//
//   igtree_predict model.gguf < windows.txt > predictions.txt
//
// Input: one window per line, window_size token IDs separated by spaces,
// oldest first. Output: "token count total depth" per line.
//
//   igtree_predict model.gguf --info     prints the metadata
//   igtree_predict model.gguf --bench    reads windows, reports predictions per second

#include "olifant_igtree.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s model.gguf [--info|--bench] < windows.txt\n", argv[0]);
        return 2;
    }
    olifant_igtree tree;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!tree.load(argv[1], err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::string mode = argc > 2 ? argv[2] : "";
    if (mode == "--info") {
        std::printf("name %s\nnodes %llu\nwindow %u\nvocab_size %u\npad_token %d\ncounts %d\nvocab_hash %016llx\nload_ms %.2f\n",
                    tree.name().c_str(), (unsigned long long) tree.node_count(), tree.window_size(),
                    tree.vocab_size(), tree.pad_token(), int(tree.has_counts()), (unsigned long long) tree.vocab_hash(), load_ms);
        return 0;
    }

    const uint32_t w = tree.window_size();
    std::vector<int32_t> windows;
    int v;
    while (std::scanf("%d", &v) == 1) {
        windows.push_back(v);
    }
    const size_t n = windows.size() / w;

    if (mode == "--bench") {
        uint64_t sum = 0;
        const auto b0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 10; rep++) {
            for (size_t i = 0; i < n; i++) {
                sum += uint64_t(tree.predict(&windows[i * w]).token + 1);
            }
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - b0).count();
        std::printf("%zu windows x 10: %.0f predictions per second (%.0f ns each), checksum %llu, load %.2f ms\n",
                    n, 10.0 * n / s, 1e9 * s / (10.0 * n), (unsigned long long) sum, load_ms);
        return 0;
    }

    for (size_t i = 0; i < n; i++) {
        const auto p = tree.predict(&windows[i * w]);
        std::printf("%d %u %u %u\n", p.token, p.count, p.total, p.depth);
    }
    return 0;
}
