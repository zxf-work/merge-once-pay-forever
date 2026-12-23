// Portable seeded permutation / sampling. std::mt19937_64 output is fully specified by the
// C++ standard, but std::shuffle, std::sample and std::uniform_int_distribution are
// implementation-defined (libstdc++ and libc++ differ), so the harness uses its own
// Fisher-Yates shuffle whose bounded integers are `mt19937_64() % n` (plain modulo; the
// bias is < n / 2^64, i.e. negligible for n < 2^40). Same seed -> bit-identical order on every
// machine and standard library.
#pragma once
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace mb {

struct PortableRng {
    std::mt19937_64 g;
    explicit PortableRng(uint64_t seed) : g(seed) {}
    // uniform integer in [0, n), n >= 1
    uint64_t bounded(uint64_t n) { return g() % n; }
    // in-place Fisher-Yates (Durstenfeld, from the end)
    template <class T>
    void shuffle(std::vector<T>& a) {
        for (size_t i = a.size(); i > 1; --i) {
            size_t j = (size_t)bounded(i);
            std::swap(a[i - 1], a[j]);
        }
    }
    // k distinct elements without replacement: partial Fisher-Yates from the front over a copy
    template <class T>
    std::vector<T> sample(const std::vector<T>& src, size_t k) {
        std::vector<T> a(src);
        if (k > a.size()) k = a.size();
        for (size_t i = 0; i < k; ++i) {
            size_t j = i + (size_t)bounded(a.size() - i);
            std::swap(a[i], a[j]);
        }
        a.resize(k);
        return a;
    }
};

}  // namespace mb
