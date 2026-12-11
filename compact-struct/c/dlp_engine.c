/* Compiled-C baseline for batch DLP relation collection.
 *
 * Mirrors cpu_engine.py's collect_cpu and the CUDA kernel's deterministic
 * candidate stream (splitmix64), emitting the same packed relation binary
 * used by cuda_harness.parse_binary. Version 1 keeps the uint32 CUDA layout
 * for p < 2^32; version 2 widens value/cofactor/a/b to uint64 and cols to
 * uint32 so 40-60-bit primes and large factor bases fit.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define FB_MAX_TERMS 64
#define FB_INDEX_MAX 65536u
#define MAGIC 0x444c5031u

#pragma pack(push, 1)
typedef struct {
    uint32_t value;
    uint32_t cofactor;
    uint32_t a;
    uint32_t b;
    uint32_t count;
    uint16_t cols[FB_MAX_TERMS];
    int32_t exps[FB_MAX_TERMS];
} Relation32;

typedef struct {
    uint64_t value;
    uint64_t cofactor;
    uint64_t a;
    uint64_t b;
    uint32_t count;
    uint32_t cols[FB_MAX_TERMS];
    int32_t exps[FB_MAX_TERMS];
} Relation64;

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

static inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)((__uint128_t)a * b % m);
}

static uint64_t pow_mod(uint64_t base, uint64_t exponent, uint64_t modulus) {
    uint64_t result = 1;
    base %= modulus;
    while (exponent) {
        if (exponent & 1) result = mul_mod(result, base, modulus);
        base = mul_mod(base, base, modulus);
        exponent >>= 1;
    }
    return result;
}

static double monotonic_seconds(struct timespec *begin) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (now.tv_sec - begin->tv_sec) +
           (now.tv_nsec - begin->tv_nsec) / 1e9;
}

static uint32_t *sieve_primes(uint32_t bound, uint64_t p, uint32_t *count_out) {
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
            if ((uint64_t)value < p && count < FB_INDEX_MAX) {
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

    uint64_t p = 2311, g = 2, h = 1, seed = 20261209;
    uint32_t bound = 13, candidates = 4096;
    const char *output_path = NULL;
    const char *output_format = "bin";
    int force_wide = 0;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--p") && i + 1 < argc) p = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--g") && i + 1 < argc) g = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--h") && i + 1 < argc) h = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--bound") && i + 1 < argc) bound = (uint32_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--candidates") && i + 1 < argc) candidates = (uint32_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--output") && i + 1 < argc) output_path = argv[++i];
        else if (!strcmp(argv[i], "--output-format") && i + 1 < argc) output_format = argv[++i];
        else if (!strcmp(argv[i], "--wide")) force_wide = 1;
        else if (!strcmp(argv[i], "--cache-capacity")) { (void)strtoull(argv[++i], NULL, 10); }
        else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (p < 3 || bound < 2 || candidates == 0) return 2;

    int wide = force_wide || p >= (1ULL << 32);
    uint64_t order = p - 1;

    uint32_t fb_count = 0;
    uint32_t *primes = sieve_primes(bound, p, &fb_count);
    if (!fb_count) {
        fprintf(stderr, "empty factor base\n");
        return 2;
    }

    size_t record_size = wide ? sizeof(Relation64) : sizeof(Relation32);
    void *records = calloc(candidates, record_size);
    if (!records) {
        fprintf(stderr, "out of memory for %u records\n", candidates);
        return 1;
    }

    uint32_t smooth = 0, cofactor_count = 0, overflow = 0;

    for (uint32_t index = 0; index < candidates; ++index) {
        uint64_t state = splitmix64(seed + (uint64_t)index * 0x9e3779b97f4a7c15ULL);
        uint64_t a = state % order;
        state = splitmix64(state + 1);
        uint64_t b = state % order;
        uint64_t ga = pow_mod(g, a, p);
        uint64_t hb = pow_mod(h, b, p);
        uint64_t x = mul_mod(ga, hb, p);
        uint64_t residual = x;

        uint32_t terms[FB_MAX_TERMS][2];
        uint32_t count = 0;
        for (uint32_t f = 0; f < fb_count && residual > 1; ++f) {
            uint64_t prime = primes[f];
            while (residual % prime == 0) {
                residual /= prime;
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
                if (residual == 1) break;
            }
        }

    next_candidate:
        if (residual == 1) ++smooth; else ++cofactor_count;
        if (wide) {
            Relation64 *relation = (Relation64 *)records + index;
            relation->value = x;
            relation->cofactor = residual;
            relation->a = a;
            relation->b = b;
            relation->count = count;
            for (uint32_t t = 0; t < count; ++t) {
                relation->cols[t] = terms[t][0];
                relation->exps[t] = (int32_t)terms[t][1];
            }
        } else {
            Relation32 *relation = (Relation32 *)records + index;
            relation->value = (uint32_t)x;
            relation->cofactor = (uint32_t)residual;
            relation->a = (uint32_t)a;
            relation->b = (uint32_t)b;
            relation->count = count;
            for (uint32_t t = 0; t < count; ++t) {
                relation->cols[t] = (uint16_t)terms[t][0];
                relation->exps[t] = (int32_t)terms[t][1];
            }
        }
    }

    uint32_t emitted = candidates;
    double process_seconds = monotonic_seconds(&begin);

    Header header;
    memset(&header, 0, sizeof(header));
    header.magic = MAGIC;
    header.version = wide ? 2 : 1;
    header.candidates = candidates;
    header.emitted = emitted;
    header.smooth = smooth;
    header.cofactor = cofactor_count;
    header.overflow = overflow;
    header.fb_count = fb_count;
    header.relation_count_size = FB_MAX_TERMS;
    header.cols_size = wide ? 4u * FB_MAX_TERMS : 2u * FB_MAX_TERMS;
    header.exps_size = 4u * FB_MAX_TERMS;
    header.warmup_seconds = 0.0;
    header.kernel_seconds = process_seconds;
    header.process_seconds = process_seconds;

    if (!strcmp(output_format, "bin")) {
        FILE *target = output_path ? fopen(output_path, "wb") : stdout;
        if (!target) { perror("output"); return 1; }
        fwrite(&header, sizeof(header), 1, target);
        fwrite(primes, sizeof(uint32_t), fb_count, target);
        fwrite(records, record_size, emitted, target);
        if (output_path) fclose(target);
        printf("{\"device\":\"c\",\"binary_output\":true,\"version\":%u,\"candidates\":%u,"
               "\"emitted\":%u,\"smooth\":%u,\"cofactor\":%u,\"overflow\":%u,"
               "\"process_seconds\":%.9f}\n",
               header.version, candidates, emitted, smooth, cofactor_count,
               overflow, process_seconds);
    } else {
        FILE *target = output_path ? fopen(output_path, "w") : stdout;
        if (!target) { perror("output"); return 1; }
        fprintf(target, "{\"device\":\"c\",\"version\":%u,\"candidates\":%u,\"emitted\":%u,"
                        "\"smooth\":%u,\"cofactor\":%u,\"overflow\":%u,"
                        "\"warmup_seconds\":0,\"kernel_seconds\":%.9f,"
                        "\"factor_base\":[",
                        header.version, candidates, emitted, smooth, cofactor_count,
                        overflow, process_seconds);
        for (uint32_t f = 0; f < fb_count; ++f) {
            if (f) fputc(',', target);
            fprintf(target, "%u", primes[f]);
        }
        fputc(']', target);
        fputc(',', target);
        fprintf(target, "\"relations\":[");
        for (uint32_t index = 0; index < emitted; ++index) {
            uint64_t value, cov, a, b, cnt;
            const uint32_t *cols_iter;
            const int32_t *exps;
            uint32_t cols_store[FB_MAX_TERMS];
            if (wide) {
                const Relation64 *relation = (const Relation64 *)records + index;
                value = relation->value; cov = relation->cofactor;
                a = relation->a; b = relation->b; cnt = relation->count;
                cols_iter = relation->cols; exps = relation->exps;
            } else {
                const Relation32 *relation = (const Relation32 *)records + index;
                value = relation->value; cov = relation->cofactor;
                a = relation->a; b = relation->b; cnt = relation->count;
                for (uint32_t t = 0; t < cnt; ++t) cols_store[t] = relation->cols[t];
                cols_iter = cols_store; exps = relation->exps;
            }
            if (index) fputc(',', target);
            fprintf(target, "{\"a\":%llu,\"b\":%llu,\"x\":%llu,\"cofactor\":%llu,\"terms\":%u,"
                            "\"cols\":[", (unsigned long long)a, (unsigned long long)b,
                            (unsigned long long)value, (unsigned long long)cov, (unsigned)cnt);
            for (uint32_t t = 0; t < cnt; ++t) {
                if (t) fputc(',', target);
                fprintf(target, "%u", cols_iter[t]);
            }
            fputc(']', target);
            fprintf(target, ",\"exps\":[");
            for (uint32_t t = 0; t < cnt; ++t) {
                if (t) fputc(',', target);
                fprintf(target, "%d", exps[t]);
            }
            fprintf(target, "]}");
        }
        fprintf(target, "],\"process_seconds\":%.9f}", process_seconds);
        if (output_path) fclose(target);
    }

    free(primes);
    free(records);
    return 0;
}
