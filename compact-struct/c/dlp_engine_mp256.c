/* 16384-bit compiled-C reference for version-9 multi-limb relation records.
 *
 * Matches mp_engine.py's full-width splitmix64 exponent stream and packed
 * layout. 256-limb values are multiplied into explicit 32768-bit products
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
#define MP_LIMBS 256
#define MP_PRODUCT_LIMBS 512

typedef unsigned __int128 u128;

typedef struct {
    uint64_t limb[MP_LIMBS];
} u16384;

typedef struct {
    uint64_t limb[MP_PRODUCT_LIMBS];
} u32768;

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

static u16384 from_u64(uint64_t value) {
    u16384 result = {{0, 0, 0, 0}};
    result.limb[0] = value;
    return result;
}

static int is_zero(u16384 value) {
    for (int index = 0; index < MP_LIMBS; ++index) {
        if (value.limb[index]) return 0;
    }
    return 1;
}

static int compare(u16384 a, u16384 b) {
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        if (a.limb[index] > b.limb[index]) return 1;
        if (a.limb[index] < b.limb[index]) return -1;
    }
    return 0;
}

static int compare_u64(u16384 a, uint64_t b) {
    for (int index = MP_LIMBS - 1; index >= 1; --index) {
        if (a.limb[index]) return 1;
    }
    if (a.limb[0] > b) return 1;
    if (a.limb[0] < b) return -1;
    return 0;
}

static u16384 subtract(u16384 a, u16384 b) {
    u16384 result;
    u128 borrow = 0;
    for (int index = 0; index < MP_LIMBS; ++index) {
        u128 left = a.limb[index];
        u128 right = (u128)b.limb[index] + borrow;
        result.limb[index] = (uint64_t)(left - right);
        borrow = left < right;
    }
    return result;
}

static u16384 shift_left_one(u16384 value) {
    u16384 result;
    uint64_t carry = 0;
    for (int index = 0; index < MP_LIMBS; ++index) {
        uint64_t next = value.limb[index] >> 63;
        result.limb[index] = (value.limb[index] << 1) | carry;
        carry = next;
    }
    return result;
}

static u16384 shift_right_one(u16384 value) {
    u16384 result;
    uint64_t carry = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        uint64_t next = value.limb[index] & 1;
        result.limb[index] = (value.limb[index] >> 1) | (carry << 63);
        carry = next;
    }
    return result;
}

static u16384 add_small(u16384 value, uint64_t addend) {
    u128 carry = addend;
    for (int index = 0; index < MP_LIMBS && carry; ++index) {
        u128 sum = (u128)value.limb[index] + carry;
        value.limb[index] = (uint64_t)sum;
        carry = sum >> 64;
    }
    return value;
}

static int bit_length(u16384 value) {
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        if (value.limb[index]) {
            return 64 * index + 64 - __builtin_clzll(value.limb[index]);
        }
    }
    return 0;
}

static int parse_u16384(const char *text, u16384 *result) {
    if (!text || !*text) return 0;
    u16384 value = {{0, 0, 0, 0}};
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

static u32768 multiply(u16384 a, u16384 b) {
    u32768 product = {{0, 0, 0, 0, 0, 0, 0, 0}};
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

static u16384 reduce_bits(const uint64_t *limbs, int bit_count, u16384 modulus) {
    u16384 remainder = {{0, 0, 0, 0}};
    for (int index = bit_count - 1; index >= 0; --index) {
        unsigned bit = (limbs[index / 64] >> (index % 64)) & 1;
        u16384 distance = subtract(modulus, remainder);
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

static u16384 mul_mod(u16384 a, u16384 b, u16384 modulus) {
    if (compare_u64(modulus, UINT64_MAX) <= 0) {
        u128 product = (u128)a.limb[0] * b.limb[0];
        return from_u64((uint64_t)(product % modulus.limb[0]));
    }
    u32768 product = multiply(a, b);
    return reduce_bits(product.limb, 64 * MP_PRODUCT_LIMBS, modulus);
}

static uint64_t montgomery_inverse(u16384 modulus) {
    uint64_t inverse = 1;
    for (int iteration = 0; iteration < 6; ++iteration) {
        inverse *= 2 - modulus.limb[0] * inverse;
    }
    return 0 - inverse;
}

static u16384 montgomery_reduce(u32768 product, u16384 modulus, uint64_t inverse) {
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
    u16384 result;
    for (int index = 0; index < MP_LIMBS; ++index) {
        result.limb[index] = accumulator[index + MP_LIMBS];
    }
    if (accumulator[MP_PRODUCT_LIMBS] || compare(result, modulus) >= 0) {
        result = subtract(result, modulus);
    }
    return result;
}

static u16384 montgomery_multiply(u16384 a, u16384 b, u16384 modulus, uint64_t inverse) {
    return montgomery_reduce(multiply(a, b), modulus, inverse);
}

static u16384 to_montgomery(u16384 value, u16384 modulus) {
    u32768 shifted = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) {
        shifted.limb[index + MP_LIMBS] = value.limb[index];
    }
    return reduce_bits(shifted.limb, 64 * MP_PRODUCT_LIMBS, modulus);
}

static u16384 pow_mod(u16384 base, u16384 exponent, u16384 modulus) {
    base = reduce_bits(base.limb, 64 * MP_LIMBS, modulus);
    if (!(modulus.limb[0] & 1)) {
        u16384 result = from_u64(1);
        while (!is_zero(exponent)) {
            if (exponent.limb[0] & 1) result = mul_mod(result, base, modulus);
            base = mul_mod(base, base, modulus);
            exponent = shift_right_one(exponent);
        }
        return result;
    }

    uint64_t inverse = montgomery_inverse(modulus);
    u16384 montgomery_base = to_montgomery(base, modulus);
    u16384 montgomery_result = to_montgomery(from_u64(1), modulus);
    while (!is_zero(exponent)) {
        if (exponent.limb[0] & 1) {
            montgomery_result = montgomery_multiply(
                montgomery_result, montgomery_base, modulus, inverse);
        }
        montgomery_base = montgomery_multiply(
            montgomery_base, montgomery_base, modulus, inverse);
        exponent = shift_right_one(exponent);
    }
    u32768 final = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) final.limb[index] = montgomery_result.limb[index];
    return montgomery_reduce(final, modulus, inverse);
}

static void prepare_powers(u16384 base, u16384 modulus, u16384 *powers) {
    int bits = bit_length(modulus);
    uint64_t inverse = montgomery_inverse(modulus);
    u16384 power = to_montgomery(base, modulus);
    for (int index = 0; index < bits; ++index) {
        powers[index] = power;
        if (index + 1 < bits) power = montgomery_multiply(power, power, modulus, inverse);
    }
}

static u16384 pow_mod_fixed(u16384 base, const u16384 *powers,
                           u16384 exponent, u16384 modulus) {
    if (!(modulus.limb[0] & 1)) return pow_mod(base, exponent, modulus);
    uint64_t inverse = montgomery_inverse(modulus);
    u16384 montgomery_result = to_montgomery(from_u64(1), modulus);
    for (int index = 0; index < 64 * MP_LIMBS; ++index) {
        if ((exponent.limb[index / 64] >> (index % 64)) & 1) {
            montgomery_result = montgomery_multiply(
                montgomery_result, powers[index], modulus, inverse);
        }
    }
    u32768 final = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) final.limb[index] = montgomery_result.limb[index];
    return montgomery_reduce(final, modulus, inverse);
}

static uint64_t mod_small(u16384 value, uint64_t divisor) {
    u128 remainder = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        remainder = ((remainder << 64) | value.limb[index]) % divisor;
    }
    return (uint64_t)remainder;
}

static u16384 div_small(u16384 value, uint64_t divisor) {
    u16384 quotient = {{0, 0, 0, 0}};
    u128 remainder = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        u128 current = (remainder << 64) | value.limb[index];
        quotient.limb[index] = (uint64_t)(current / divisor);
        remainder = current % divisor;
    }
    return quotient;
}

static void candidate_exponents(u16384 order, uint64_t seed, uint32_t index,
                                u16384 *a_out, u16384 *b_out) {
    int limbs = (bit_length(order) + 63) / 64;
    uint64_t state = splitmix64(seed + (uint64_t)index * 0x9e3779b97f4a7c15ULL);
    u16384 exponents[2] = {{{0, 0, 0, 0}}, {{0, 0, 0, 0}}};
    for (int exponent = 0; exponent < 2; ++exponent) {
        for (int limb = 0; limb < limbs; ++limb) {
            exponents[exponent].limb[limb] = state;
            state = splitmix64(state + 1);
        }
    }
    *a_out = reduce_bits(exponents[0].limb, 64 * MP_LIMBS, order);
    *b_out = reduce_bits(exponents[1].limb, 64 * MP_LIMBS, order);
}

static void store_limbs(u16384 value, uint64_t output[MP_LIMBS]) {
    for (int index = 0; index < MP_LIMBS; ++index) output[index] = value.limb[index];
}

static double monotonic_seconds(struct timespec *begin) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (now.tv_sec - begin->tv_sec) +
           (now.tv_nsec - begin->tv_nsec) / 1e9;
}

static uint32_t *sieve_primes(uint32_t bound, u16384 p, uint32_t *count_out) {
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

    u16384 p = {{2311, 0, 0, 0}}, g = {{2, 0, 0, 0}}, h = {{1, 0, 0, 0}};
    uint64_t seed = 20261209;
    uint32_t bound = 13, candidates = 4096;
    const char *output_path = NULL;
    const char *output_format = "bin";

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--p") && i + 1 < argc) {
            if (!parse_u16384(argv[++i], &p)) return 2;
        } else if (!strcmp(argv[i], "--g") && i + 1 < argc) {
            if (!parse_u16384(argv[++i], &g)) return 2;
        } else if (!strcmp(argv[i], "--h") && i + 1 < argc) {
            if (!parse_u16384(argv[++i], &h)) return 2;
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

    u16384 order = subtract(p, from_u64(1));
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
    u16384 *g_powers = NULL, *h_powers = NULL;
    if (p.limb[0] & 1) {
        size_t power_bytes = (size_t)bit_length(order) * sizeof(u16384);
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
        u16384 a, b;
        candidate_exponents(order, seed, index, &a, &b);
        u16384 ga = pow_mod_fixed(g, g_powers, a, p);
        u16384 hb = pow_mod_fixed(h, h_powers, b, p);
        u16384 x = mul_mod(ga, hb, p);
        u16384 residual = x;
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
    header.version = 9;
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
    printf("{\"device\":\"c-mp256\",\"binary_output\":true,\"version\":9,\"candidates\":%u,"
           "\"emitted\":%u,\"smooth\":%u,\"cofactor\":%u,\"overflow\":%u,"
           "\"process_seconds\":%.9f}\n",
           candidates, candidates, smooth, cofactor_count, overflow, process_seconds);

    free(g_powers);
    free(h_powers);
    free(primes);
    free(records);
    return 0;
}
