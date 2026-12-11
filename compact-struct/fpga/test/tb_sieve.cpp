#include <cstdint>
#include <cstdio>
#include <cstring>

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
                   uint64_t, uint64_t, uint64_t, Relation *, Stats *);

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t pow_mod(uint64_t base, uint64_t exponent, uint64_t modulus) {
    uint64_t result = 1;
    base %= modulus;
    while (exponent != 0) {
        if (exponent & 1) result = (result * base) % modulus;
        base = (base * base) % modulus;
        exponent >>= 1;
    }
    return result;
}

int main() {
    const uint64_t p = 2311;
    const uint64_t order = p - 1;
    const uint64_t g = 3;
    const uint64_t h = pow_mod(g, 796, p);
    const uint32_t bound = 13;
    const uint32_t candidates = 128;
    const uint64_t seed = 20261209;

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
    compact_sieve(factor_base, fb_count, candidates, p, order, g, h, seed,
                  relations, &stats);

    uint32_t false_count = 0;
    for (uint32_t i = 0; i < stats.emitted; ++i) {
        uint64_t state = splitmix64(seed + i * 0x9e3779b97f4a7c15ULL);
        uint32_t a = (uint32_t)(state % order);
        state = splitmix64(state + 1);
        uint32_t b = (uint32_t)(state % order);
        uint64_t expected_x = pow_mod(g, a, p) * pow_mod(h, b, p) % p;
        uint64_t product = relations[i].cofactor;
        for (uint32_t j = 0; j < relations[i].count; ++j) {
            product = product * pow_mod(factor_base[relations[i].cols[j]],
                                        relations[i].exps[j], p) % p;
        }
        if (relations[i].a != a || relations[i].b != b ||
            relations[i].value != expected_x || product != expected_x) {
            ++false_count;
        }
    }

    printf("emitted=%u smooth=%u cofactor=%u overflow=%u false=%u\n",
           stats.emitted, stats.smooth, stats.cofactor, stats.overflow, false_count);
    return false_count == 0 && stats.emitted == candidates ? 0 : 1;
}
