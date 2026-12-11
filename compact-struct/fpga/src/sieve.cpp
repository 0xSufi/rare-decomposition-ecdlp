#include <cstdint>

#define FB_MAX 64
#define REL_MAX 262144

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

void compact_sieve(const uint32_t *factor_base,
                   uint32_t fb_count,
                   uint32_t candidates,
                   uint64_t p,
                   uint64_t order,
                   uint64_t g,
                   uint64_t h,
                   uint64_t seed,
                   Relation *relations,
                   Stats *stats) {
#pragma HLS INTERFACE m_axi port=factor_base offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi port=relations offset=slave bundle=gmem1
#pragma HLS INTERFACE m_axi port=stats offset=slave bundle=gmem2
#pragma HLS INTERFACE s_axilite port=fb_count bundle=control
#pragma HLS INTERFACE s_axilite port=candidates bundle=control
#pragma HLS INTERFACE s_axilite port=p bundle=control
#pragma HLS INTERFACE s_axilite port=order bundle=control
#pragma HLS INTERFACE s_axilite port=g bundle=control
#pragma HLS INTERFACE s_axilite port=h bundle=control
#pragma HLS INTERFACE s_axilite port=seed bundle=control
#pragma HLS INTERFACE s_axilite port=return bundle=control
#pragma HLS INLINE off

    uint16_t local_cols[FB_MAX];
    int32_t local_exps[FB_MAX];
#pragma HLS ARRAY_PARTITION variable=local_cols complete dim=1
#pragma HLS ARRAY_PARTITION variable=local_exps complete dim=1

    uint32_t emitted = 0;
    uint32_t smooth = 0;
    uint32_t cofactor_count = 0;
    uint32_t overflow = 0;

    for (uint32_t index = 0; index < candidates; ++index) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=262144
        uint64_t state = splitmix64(seed + index * 0x9e3779b97f4a7c15ULL);
        uint32_t a = (uint32_t)(state % order);
        state = splitmix64(state + 1);
        uint32_t b = (uint32_t)(state % order);

        uint64_t x = (pow_mod(g, a, p) * pow_mod(h, b, p)) % p;
        uint32_t residual = (uint32_t)x;
        uint8_t count = 0;

        for (uint32_t i = 0; i < fb_count; ++i) {
#pragma HLS LOOP_TRIPCOUNT min=1 max=64
            uint32_t prime = factor_base[i];
            while (residual % prime == 0) {
                residual /= prime;
                if (count == 0 || local_cols[count - 1] != (uint16_t)i) {
                    local_cols[count] = (uint16_t)i;
                    local_exps[count] = 1;
                    ++count;
                } else {
                    ++local_exps[count - 1];
                }
                if (residual == 1) break;
            }
            if (residual == 1) break;
        }

        if (residual == 1) ++smooth; else ++cofactor_count;

        if (emitted < REL_MAX) {
            Relation relation;
            relation.value = (uint32_t)x;
            relation.cofactor = residual;
            relation.a = a;
            relation.b = b;
            relation.count = count;
            for (uint32_t j = 0; j < count; ++j) {
                relation.cols[j] = local_cols[j];
                relation.exps[j] = local_exps[j];
            }
            relations[emitted] = relation;
            ++emitted;
        } else {
            ++overflow;
        }
    }

    stats->emitted = emitted;
    stats->smooth = smooth;
    stats->cofactor = cofactor_count;
    stats->overflow = overflow;
}
