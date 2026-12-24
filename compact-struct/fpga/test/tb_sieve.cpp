#include <cstdint>
#include <cstdio>
#include <cstring>

#include "../host/walk.h"

#define FB_MAX 64

struct Relation {
    uint32_t value;
    uint32_t cofactor;
    uint32_t a;
    uint32_t b;
    uint32_t count;
    uint16_t cols[FB_MAX];
    int32_t exps[FB_MAX];
};

struct Stats {
    uint32_t emitted;
    uint32_t smooth;
    uint32_t cofactor;
    uint32_t overflow;
};

void compact_sieve(const uint32_t *, uint32_t, uint32_t, uint64_t, uint64_t,
                   uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                   Relation *, Stats *);

inline uint64_t reference_mul_mod(uint64_t a, uint64_t b, uint64_t modulus) {
    return (uint64_t)(((__uint128_t)a * b) % modulus);
}

inline uint64_t reference_pow_mod(uint64_t base, uint64_t exponent, uint64_t modulus) {
    uint64_t result = 1;
    base %= modulus;
    while (exponent != 0) {
        if (exponent & 1) result = reference_mul_mod(result, base, modulus);
        base = reference_mul_mod(base, base, modulus);
        exponent >>= 1;
    }
    return result;
}

int main() {
    const uint64_t p = 2311;
    const uint64_t order = p - 1;
    const uint64_t g = 3;
    const uint64_t h = reference_pow_mod(g, 796, p);
    const uint32_t bound = 13;
    const uint32_t candidates = 128;
    const uint64_t seed = 20261209;
    const WalkParams walk = make_walk(p, order, g, h, seed);

    uint32_t factor_base[FB_MAX];
    uint32_t fb_count = 0;
    for (uint32_t value = 2; value <= bound && fb_count < FB_MAX; ++value) {
        bool prime = true;
        for (uint32_t d = 2; d * d <= value; ++d) {
            if (value % d == 0) { prime = false; break; }
        }
        if (prime) factor_base[fb_count++] = value;
    }

    Relation relations[candidates];
    std::memset(relations, 0, sizeof(relations));
    Stats stats{};
    compact_sieve(factor_base, fb_count, candidates, p, order,
                  walk.a0, walk.b, walk.stride, walk.x0, walk.step,
                  relations, &stats);

    uint32_t false_count = 0;
    uint32_t wraps = 0;
    uint64_t expected_a = walk.a0;
    uint64_t expected_x = walk.x0;
    for (uint32_t i = 0; i < stats.emitted; ++i) {
        uint64_t direct_x = reference_mul_mod(reference_pow_mod(g, expected_a, p),
                                              reference_pow_mod(h, walk.b, p), p);
        uint64_t product = relations[i].cofactor;
        for (uint32_t j = 0; j < relations[i].count; ++j) {
            product = reference_mul_mod(
                product, reference_pow_mod(factor_base[relations[i].cols[j]],
                                           relations[i].exps[j], p), p);
        }
        if (expected_x != direct_x || relations[i].a != expected_a ||
            relations[i].b != walk.b || relations[i].value != direct_x ||
            product != direct_x) {
            ++false_count;
        }
        expected_a += walk.stride;
        if (expected_a >= order) {
            expected_a -= order;
            ++wraps;
        }
        expected_x = reference_mul_mod(expected_x, walk.step, p);
    }

    bool walk_ok = walk_gcd(walk.stride, order) == 1 &&
                   walk.step == reference_pow_mod(g, walk.stride, p) && wraps != 0;
    printf("emitted=%u smooth=%u cofactor=%u overflow=%u false=%u stride=%llu wraps=%u\n",
           stats.emitted, stats.smooth, stats.cofactor, stats.overflow, false_count,
           (unsigned long long)walk.stride, wraps);
    return false_count == 0 && stats.emitted == candidates && walk_ok ? 0 : 1;
}
