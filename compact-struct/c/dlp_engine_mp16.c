/* 1024-bit compiled-C reference for version-5 multi-limb relation records.
 *
 * Matches mp_engine.py's full-width splitmix64 exponent stream and packed
 * layout. Sixteen-limb values are multiplied into explicit 2048-bit products
 * and reduced without nonstandard integer types wider than 128 bits. This is
 * a correctness backend, not a tuned high-field arithmetic implementation.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define FB_MAX_TERMS 64
#define FB_INDEX_MAX 65536u
#define MAGIC 0x444c5031u
#define MP_LIMBS 16
#define MP_PRODUCT_LIMBS 32

typedef unsigned __int128 u128;

typedef struct {
    uint64_t limb[MP_LIMBS];
} u1024;

typedef struct {
    uint64_t limb[MP_PRODUCT_LIMBS];
} u2048;

#pragma pack(push, 1)
typedef struct {
    uint64_t value[MP_LIMBS];
    uint64_t cofactor[MP_LIMBS];
    uint64_t a[MP_LIMBS];
    uint64_t b[MP_LIMBS];
    uint32_t count;
    uint32_t cols[FB_MAX_TERMS];
    int32_t exps[FB_MAX_TERMS];
} RelationMP;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t candidates;
    uint32_t emitted;
    uint32_t smooth;
    uint32_t cofactor;
    uint32_t overflow;
    uint32_t fb_count;
    uint32_t relation_count_size;
    uint32_t cols_size;
    uint32_t exps_size;
    double warmup_seconds;
    double kernel_seconds;
    double process_seconds;
} Header;
#pragma pack(pop)

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static u1024 from_u64(uint64_t value) {
    u1024 result = {{0, 0, 0, 0}};
    result.limb[0] = value;
    return result;
}

static int is_zero(u1024 value) {
    for (int index = 0; index < MP_LIMBS; ++index) {
        if (value.limb[index]) return 0;
    }
    return 1;
}

static int compare(u1024 a, u1024 b) {
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        if (a.limb[index] > b.limb[index]) return 1;
        if (a.limb[index] < b.limb[index]) return -1;
    }
    return 0;
}

static int compare_u64(u1024 a, uint64_t b) {
    for (int index = MP_LIMBS - 1; index >= 1; --index) {
        if (a.limb[index]) return 1;
    }
    if (a.limb[0] > b) return 1;
    if (a.limb[0] < b) return -1;
    return 0;
}

static u1024 subtract(u1024 a, u1024 b) {
    u1024 result;
    u128 borrow = 0;
    for (int index = 0; index < MP_LIMBS; ++index) {
        u128 left = a.limb[index];
        u128 right = (u128)b.limb[index] + borrow;
        result.limb[index] = (uint64_t)(left - right);
        borrow = left < right;
    }
    return result;
}

static u1024 shift_left_one(u1024 value) {
    u1024 result;
    uint64_t carry = 0;
    for (int index = 0; index < MP_LIMBS; ++index) {
        uint64_t next = value.limb[index] >> 63;
        result.limb[index] = (value.limb[index] << 1) | carry;
        carry = next;
    }
    return result;
}

static u1024 shift_right_one(u1024 value) {
    u1024 result;
    uint64_t carry = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        uint64_t next = value.limb[index] & 1;
        result.limb[index] = (value.limb[index] >> 1) | (carry << 63);
        carry = next;
    }
    return result;
}

static u1024 add_small(u1024 value, uint64_t addend) {
    u128 carry = addend;
    for (int index = 0; index < MP_LIMBS && carry; ++index) {
        u128 sum = (u128)value.limb[index] + carry;
        value.limb[index] = (uint64_t)sum;
        carry = sum >> 64;
    }
    return value;
}

static int bit_length(u1024 value) {
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        if (value.limb[index]) {
            return 64 * index + 64 - __builtin_clzll(value.limb[index]);
        }
    }
    return 0;
}

static int parse_u1024(const char *text, u1024 *result) {
    if (!text || !*text) return 0;
    u1024 value = {{0, 0, 0, 0}};
    for (const char *cursor = text; *cursor; ++cursor) {
        if (*cursor < '0' || *cursor > '9') return 0;
        u128 carry = (uint32_t)(*cursor - '0');
        for (int index = 0; index < MP_LIMBS; ++index) {
            u128 current = (u128)value.limb[index] * 10 + carry;
            value.limb[index] = (uint64_t)current;
            carry = current >> 64;
        }
        if (carry) return 0;
    }
    *result = value;
    return 1;
}

static u2048 multiply(u1024 a, u1024 b) {
    u2048 product = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int left = 0; left < MP_LIMBS; ++left) {
        u128 carry = 0;
        for (int right = 0; right < MP_LIMBS; ++right) {
            int position = left + right;
            u128 current = (u128)a.limb[left] * b.limb[right] +
                           product.limb[position] + carry;
            product.limb[position] = (uint64_t)current;
            carry = current >> 64;
        }
        int position = left + MP_LIMBS;
        while (carry && position < MP_PRODUCT_LIMBS) {
            u128 current = (u128)product.limb[position] + carry;
            product.limb[position] = (uint64_t)current;
            carry = current >> 64;
            ++position;
        }
        if (carry) abort();
    }
    return product;
}

static u1024 reduce_bits(const uint64_t *limbs, int bit_count, u1024 modulus) {
    u1024 remainder = {{0, 0, 0, 0}};
    for (int index = bit_count - 1; index >= 0; --index) {
        unsigned bit = (limbs[index / 64] >> (index % 64)) & 1;
        u1024 distance = subtract(modulus, remainder);
        if (compare(remainder, distance) >= 0) {
            remainder = subtract(remainder, distance);
        } else {
            remainder = shift_left_one(remainder);
        }
        if (bit) {
            remainder = add_small(remainder, 1);
            if (compare(remainder, modulus) == 0) remainder = from_u64(0);
        }
    }
    return remainder;
}

static u1024 mul_mod(u1024 a, u1024 b, u1024 modulus) {
    if (compare_u64(modulus, UINT64_MAX) <= 0) {
        u128 product = (u128)a.limb[0] * b.limb[0];
        return from_u64((uint64_t)(product % modulus.limb[0]));
    }
    u2048 product = multiply(a, b);
    return reduce_bits(product.limb, 64 * MP_PRODUCT_LIMBS, modulus);
}

static uint64_t montgomery_inverse(u1024 modulus) {
    uint64_t inverse = 1;
    for (int iteration = 0; iteration < 6; ++iteration) {
        inverse *= 2 - modulus.limb[0] * inverse;
    }
    return 0 - inverse;
}

static u1024 montgomery_reduce(u2048 product, u1024 modulus, uint64_t inverse) {
    uint64_t accumulator[MP_PRODUCT_LIMBS + 1];
    for (int index = 0; index < MP_PRODUCT_LIMBS; ++index) {
        accumulator[index] = product.limb[index];
    }
    accumulator[MP_PRODUCT_LIMBS] = 0;
    for (int left = 0; left < MP_LIMBS; ++left) {
        uint64_t factor = accumulator[left] * inverse;
        u128 carry = 0;
        for (int right = 0; right < MP_LIMBS; ++right) {
            int position = left + right;
            u128 current = (u128)factor * modulus.limb[right] +
                           accumulator[position] + carry;
            accumulator[position] = (uint64_t)current;
            carry = current >> 64;
        }
        int position = left + MP_LIMBS;
        while (carry && position <= MP_PRODUCT_LIMBS) {
            u128 current = (u128)accumulator[position] + carry;
            accumulator[position] = (uint64_t)current;
            carry = current >> 64;
            ++position;
        }
        if (carry) abort();
    }
    u1024 result = {{accumulator[16], accumulator[17], accumulator[18], accumulator[19],
                    accumulator[20], accumulator[21], accumulator[22], accumulator[23],
                    accumulator[24], accumulator[25], accumulator[26], accumulator[27],
                    accumulator[28], accumulator[29], accumulator[30], accumulator[31]}};
    if (accumulator[32] || compare(result, modulus) >= 0) {
        result = subtract(result, modulus);
    }
    return result;
}

static u1024 montgomery_multiply(u1024 a, u1024 b, u1024 modulus, uint64_t inverse) {
    return montgomery_reduce(multiply(a, b), modulus, inverse);
}

static u1024 to_montgomery(u1024 value, u1024 modulus) {
    u2048 shifted = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) {
        shifted.limb[index + MP_LIMBS] = value.limb[index];
    }
    return reduce_bits(shifted.limb, 64 * MP_PRODUCT_LIMBS, modulus);
}

static u1024 pow_mod(u1024 base, u1024 exponent, u1024 modulus) {
    base = reduce_bits(base.limb, 1024, modulus);
    if (!(modulus.limb[0] & 1)) {
        u1024 result = from_u64(1);
        while (!is_zero(exponent)) {
            if (exponent.limb[0] & 1) result = mul_mod(result, base, modulus);
            base = mul_mod(base, base, modulus);
            exponent = shift_right_one(exponent);
        }
        return result;
    }

    uint64_t inverse = montgomery_inverse(modulus);
    u1024 montgomery_base = to_montgomery(base, modulus);
    u1024 montgomery_result = to_montgomery(from_u64(1), modulus);
    while (!is_zero(exponent)) {
        if (exponent.limb[0] & 1) {
            montgomery_result = montgomery_multiply(
                montgomery_result, montgomery_base, modulus, inverse);
        }
        montgomery_base = montgomery_multiply(
            montgomery_base, montgomery_base, modulus, inverse);
        exponent = shift_right_one(exponent);
    }
    u2048 final = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) final.limb[index] = montgomery_result.limb[index];
    return montgomery_reduce(final, modulus, inverse);
}

static void prepare_powers(u1024 base, u1024 modulus, u1024 *powers) {
    int bits = bit_length(modulus);
    uint64_t inverse = montgomery_inverse(modulus);
    u1024 power = to_montgomery(base, modulus);
    for (int index = 0; index < bits; ++index) {
        powers[index] = power;
        if (index + 1 < bits) power = montgomery_multiply(power, power, modulus, inverse);
    }
}

static u1024 pow_mod_fixed(u1024 base, const u1024 *powers,
                           u1024 exponent, u1024 modulus) {
    if (!(modulus.limb[0] & 1)) return pow_mod(base, exponent, modulus);
    uint64_t inverse = montgomery_inverse(modulus);
    u1024 montgomery_result = to_montgomery(from_u64(1), modulus);
    for (int index = 0; index < 64 * MP_LIMBS; ++index) {
        if ((exponent.limb[index / 64] >> (index % 64)) & 1) {
            montgomery_result = montgomery_multiply(
                montgomery_result, powers[index], modulus, inverse);
        }
    }
    u2048 final = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) final.limb[index] = montgomery_result.limb[index];
    return montgomery_reduce(final, modulus, inverse);
}

static uint64_t mod_small(u1024 value, uint64_t divisor) {
    u128 remainder = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        remainder = ((remainder << 64) | value.limb[index]) % divisor;
    }
    return (uint64_t)remainder;
}

static u1024 div_small(u1024 value, uint64_t divisor) {
    u1024 quotient = {{0, 0, 0, 0}};
    u128 remainder = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        u128 current = (remainder << 64) | value.limb[index];
        quotient.limb[index] = (uint64_t)(current / divisor);
        remainder = current % divisor;
    }
    return quotient;
}

static void candidate_exponents(u1024 order, uint64_t seed, uint32_t index,
                                u1024 *a_out, u1024 *b_out) {
    int limbs = (bit_length(order) + 63) / 64;
    uint64_t state = splitmix64(seed + (uint64_t)index * 0x9e3779b97f4a7c15ULL);
    u1024 exponents[2] = {{{0, 0, 0, 0}}, {{0, 0, 0, 0}}};
    for (int exponent = 0; exponent < 2; ++exponent) {
        for (int limb = 0; limb < limbs; ++limb) {
            exponents[exponent].limb[limb] = state;
            state = splitmix64(state + 1);
        }
    }
    *a_out = reduce_bits(exponents[0].limb, 1024, order);
    *b_out = reduce_bits(exponents[1].limb, 1024, order);
}

static void store_limbs(u1024 value, uint64_t output[MP_LIMBS]) {
    for (int index = 0; index < MP_LIMBS; ++index) output[index] = value.limb[index];
}

static double monotonic_seconds(struct timespec *begin) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (now.tv_sec - begin->tv_sec) +
           (now.tv_nsec - begin->tv_nsec) / 1e9;
}

static uint32_t *sieve_primes(uint32_t bound, u1024 p, uint32_t *count_out) {
    if (bound < 2) { *count_out = 0; return NULL; }
    size_t size = (size_t)bound + 1;
    uint8_t *mark = calloc(size, 1);
    uint32_t *primes = malloc((size / 2 + 16) * sizeof(uint32_t));
    if (!mark || !primes) {
        fprintf(stderr, "out of memory for sieve bound=%u\n", bound);
        exit(1);
    }
    uint32_t count = 0;
    for (uint32_t value = 2; value <= bound; ++value) {
        if (!mark[value]) {
            if (compare_u64(p, value) > 0 && count < FB_INDEX_MAX) {
                primes[count++] = value;
            }
            if ((uint64_t)value * value <= bound) {
                for (uint64_t multiple = (uint64_t)value * value;
                     multiple <= bound; multiple += value) {
                    mark[(uint32_t)multiple] = 1;
                }
            }
        }
    }
    free(mark);
    *count_out = count;
    return primes;
}

int main(int argc, char **argv) {
    struct timespec begin;
    clock_gettime(CLOCK_MONOTONIC, &begin);

    u1024 p = {{2311, 0, 0, 0}}, g = {{2, 0, 0, 0}}, h = {{1, 0, 0, 0}};
    uint64_t seed = 20261209;
    uint32_t bound = 13, candidates = 4096;
    const char *output_path = NULL;
    const char *output_format = "bin";

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--p") && i + 1 < argc) {
            if (!parse_u1024(argv[++i], &p)) return 2;
        } else if (!strcmp(argv[i], "--g") && i + 1 < argc) {
            if (!parse_u1024(argv[++i], &g)) return 2;
        } else if (!strcmp(argv[i], "--h") && i + 1 < argc) {
            if (!parse_u1024(argv[++i], &h)) return 2;
        } else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--bound") && i + 1 < argc) {
            bound = (uint32_t)strtoull(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--candidates") && i + 1 < argc) {
            candidates = (uint32_t)strtoull(argv[++i], NULL, 10);
        } else if (!strcmp(argv[i], "--output") && i + 1 < argc) {
            output_path = argv[++i];
        } else if (!strcmp(argv[i], "--output-format") && i + 1 < argc) {
            output_format = argv[++i];
        } else if (!strcmp(argv[i], "--cache-capacity") && i + 1 < argc) {
            (void)strtoull(argv[++i], NULL, 10);
        } else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (compare_u64(p, 3) < 0 || is_zero(g) || compare(g, p) >= 0 ||
        compare(h, p) >= 0 || bound < 2 || candidates == 0) return 2;
    if (strcmp(output_format, "bin")) {
        fprintf(stderr, "only --output-format bin is supported\n");
        return 2;
    }

    u1024 order = subtract(p, from_u64(1));
    uint32_t fb_count = 0;
    uint32_t *primes = sieve_primes(bound, p, &fb_count);
    if (!fb_count) {
        fprintf(stderr, "empty factor base\n");
        return 2;
    }

    RelationMP *records = calloc(candidates, sizeof(RelationMP));
    if (!records) {
        fprintf(stderr, "out of memory for %u records\n", candidates);
        return 1;
    }
    u1024 *g_powers = NULL, *h_powers = NULL;
    if (p.limb[0] & 1) {
        size_t power_bytes = (size_t)bit_length(order) * sizeof(u1024);
        g_powers = malloc(power_bytes);
        h_powers = malloc(power_bytes);
        if (!g_powers || !h_powers) {
            fprintf(stderr, "out of memory for fixed-base tables\n");
            free(g_powers);
            free(h_powers);
            free(records);
            free(primes);
            return 1;
        }
        prepare_powers(g, p, g_powers);
        prepare_powers(h, p, h_powers);
    }

    uint32_t smooth = 0, cofactor_count = 0, overflow = 0;
    for (uint32_t index = 0; index < candidates; ++index) {
        u1024 a, b;
        candidate_exponents(order, seed, index, &a, &b);
        u1024 ga = pow_mod_fixed(g, g_powers, a, p);
        u1024 hb = pow_mod_fixed(h, h_powers, b, p);
        u1024 x = mul_mod(ga, hb, p);
        u1024 residual = x;
        uint32_t terms[FB_MAX_TERMS][2];
        uint32_t count = 0;
        for (uint32_t f = 0; f < fb_count && compare_u64(residual, 1) > 0; ++f) {
            uint64_t prime = primes[f];
            while (mod_small(residual, prime) == 0) {
                residual = div_small(residual, prime);
                if (count == 0 || terms[count - 1][0] != f) {
                    if (count == FB_MAX_TERMS) {
                        ++overflow;
                        goto next_candidate;
                    }
                    terms[count][0] = f;
                    terms[count][1] = 1;
                    ++count;
                } else {
                    ++terms[count - 1][1];
                }
                if (compare_u64(residual, 1) == 0) break;
            }
        }

    next_candidate:
        if (compare_u64(residual, 1) == 0) ++smooth; else ++cofactor_count;
        RelationMP *relation = records + index;
        store_limbs(x, relation->value);
        store_limbs(residual, relation->cofactor);
        store_limbs(a, relation->a);
        store_limbs(b, relation->b);
        relation->count = count;
        for (uint32_t term = 0; term < count; ++term) {
            relation->cols[term] = terms[term][0];
            relation->exps[term] = (int32_t)terms[term][1];
        }
    }

    double process_seconds = monotonic_seconds(&begin);
    Header header;
    memset(&header, 0, sizeof(header));
    header.magic = MAGIC;
    header.version = 5;
    header.candidates = candidates;
    header.emitted = candidates;
    header.smooth = smooth;
    header.cofactor = cofactor_count;
    header.overflow = overflow;
    header.fb_count = fb_count;
    header.relation_count_size = FB_MAX_TERMS;
    header.cols_size = 4u * FB_MAX_TERMS;
    header.exps_size = 4u * FB_MAX_TERMS;
    header.warmup_seconds = 0.0;
    header.kernel_seconds = process_seconds;
    header.process_seconds = process_seconds;

    FILE *target = output_path ? fopen(output_path, "wb") : stdout;
    if (!target) { perror("output"); return 1; }
    fwrite(&header, sizeof(header), 1, target);
    fwrite(primes, sizeof(uint32_t), fb_count, target);
    fwrite(records, sizeof(RelationMP), candidates, target);
    if (output_path) fclose(target);
    printf("{\"device\":\"c-mp16\",\"binary_output\":true,\"version\":5,\"candidates\":%u,"
           "\"emitted\":%u,\"smooth\":%u,\"cofactor\":%u,\"overflow\":%u,"
           "\"process_seconds\":%.9f}\n",
           candidates, candidates, smooth, cofactor_count, overflow, process_seconds);

    free(g_powers);
    free(h_powers);
    free(primes);
    free(records);
    return 0;
}
