#ifndef COMPACT_FPGA_WALK_H
#define COMPACT_FPGA_WALK_H

#include <cstdint>

struct WalkParams {
    uint64_t a0;
    uint64_t b;
    uint64_t stride;
    uint64_t x0;
    uint64_t step;
};

inline uint64_t walk_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint64_t walk_mul_mod(uint64_t a, uint64_t b, uint64_t modulus) {
    return (uint64_t)(((__uint128_t)a * b) % modulus);
}

inline uint64_t walk_pow_mod(uint64_t base, uint64_t exponent, uint64_t modulus) {
    uint64_t result = 1;
    base %= modulus;
    while (exponent != 0) {
        if (exponent & 1) result = walk_mul_mod(result, base, modulus);
        base = walk_mul_mod(base, base, modulus);
        exponent >>= 1;
    }
    return result;
}

inline uint64_t walk_gcd(uint64_t a, uint64_t b) {
    while (b != 0) {
        uint64_t remainder = a % b;
        a = b;
        b = remainder;
    }
    return a;
}

inline WalkParams make_walk(uint64_t p, uint64_t order, uint64_t g,
                            uint64_t h, uint64_t seed) {
    uint64_t state = walk_splitmix64(seed);
    WalkParams walk{};
    walk.a0 = state % order;
    state = walk_splitmix64(state + 1);
    walk.b = state % order;
    state = walk_splitmix64(state + 1);
    walk.stride = state % order;
    while (walk_gcd(walk.stride, order) != 1) {
        ++walk.stride;
        if (walk.stride == order) walk.stride = 1;
    }
    walk.x0 = walk_mul_mod(walk_pow_mod(g, walk.a0, p),
                           walk_pow_mod(h, walk.b, p), p);
    walk.step = walk_pow_mod(g, walk.stride, p);
    return walk;
}

#endif
