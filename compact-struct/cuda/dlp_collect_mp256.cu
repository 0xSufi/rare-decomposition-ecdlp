#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define FB_MAX_TERMS 64
#define FB_INDEX_MAX 65536u
#define MAGIC 0x444c5031u
#define MP_LIMBS 256
#define MP_PRODUCT_LIMBS 512

typedef unsigned __int128 u128;

struct u16384 {
    uint64_t limb[MP_LIMBS];
};

struct u32768 {
    uint64_t limb[MP_PRODUCT_LIMBS];
};

struct RelationArgs {
    u16384 *p;
    u16384 *g;
    u16384 *h;
    u16384 *g_powers;
    u16384 *h_powers;
    u16384 *g_windows;
    u16384 *h_windows;
    uint64_t seed;
    uint32_t fb_count;
    uint32_t candidates;
};

#pragma pack(push, 1)
struct RelationMP {
    uint64_t value[MP_LIMBS];
    uint64_t cofactor[MP_LIMBS];
    uint64_t a[MP_LIMBS];
    uint64_t b[MP_LIMBS];
    uint32_t count;
    uint32_t cols[FB_MAX_TERMS];
    int32_t exps[FB_MAX_TERMS];
};

struct BinaryHeader {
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
};
#pragma pack(pop)

#ifdef __CUDA_ARCH__
#define MP_TRAP() __trap()
#define MP_CLZLL(value) __clzll(value)
#else
#define MP_TRAP() abort()
#define MP_CLZLL(value) __builtin_clzll(value)
#endif

__host__ __device__ inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ u16384 from_u64(uint64_t value) {
    u16384 result = {{0, 0, 0, 0}};
    result.limb[0] = value;
    return result;
}

__host__ __device__ int is_zero(u16384 value) {
    for (int index = 0; index < MP_LIMBS; ++index) {
        if (value.limb[index]) return 0;
    }
    return 1;
}

__host__ __device__ int compare(u16384 a, u16384 b) {
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        if (a.limb[index] > b.limb[index]) return 1;
        if (a.limb[index] < b.limb[index]) return -1;
    }
    return 0;
}

__host__ __device__ int compare_u64(u16384 a, uint64_t b) {
    for (int index = MP_LIMBS - 1; index >= 1; --index) {
        if (a.limb[index]) return 1;
    }
    if (a.limb[0] > b) return 1;
    if (a.limb[0] < b) return -1;
    return 0;
}

__host__ __device__ u16384 subtract(u16384 a, u16384 b) {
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

__host__ __device__ u16384 shift_left_one(u16384 value) {
    u16384 result;
    uint64_t carry = 0;
    for (int index = 0; index < MP_LIMBS; ++index) {
        uint64_t next = value.limb[index] >> 63;
        result.limb[index] = (value.limb[index] << 1) | carry;
        carry = next;
    }
    return result;
}

__host__ __device__ u16384 shift_right_one(u16384 value) {
    u16384 result;
    uint64_t carry = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        uint64_t next = value.limb[index] & 1;
        result.limb[index] = (value.limb[index] >> 1) | (carry << 63);
        carry = next;
    }
    return result;
}

__host__ __device__ u16384 add_small(u16384 value, uint64_t addend) {
    u128 carry = addend;
    for (int index = 0; index < MP_LIMBS && carry; ++index) {
        u128 sum = (u128)value.limb[index] + carry;
        value.limb[index] = (uint64_t)sum;
        carry = sum >> 64;
    }
    return value;
}

__host__ __device__ int bit_length(u16384 value) {
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        if (value.limb[index]) return 64 * index + 64 - MP_CLZLL(value.limb[index]);
    }
    return 0;
}

__host__ int parse_u16384(const char *text, u16384 *result) {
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

__host__ __device__ u32768 multiply(u16384 a, u16384 b) {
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
        if (carry) MP_TRAP();
    }
    return product;
}

__host__ __device__ u16384 reduce_bits(const uint64_t *limbs, int bit_count, u16384 modulus) {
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

__host__ __device__ u16384 mul_mod(u16384 a, u16384 b, u16384 modulus) {
    if (compare_u64(modulus, UINT64_MAX) <= 0) {
        u128 product = (u128)a.limb[0] * b.limb[0];
        return from_u64((uint64_t)(product % modulus.limb[0]));
    }
    return reduce_bits(multiply(a, b).limb, 64 * MP_PRODUCT_LIMBS, modulus);
}

__host__ __device__ uint64_t montgomery_inverse(u16384 modulus) {
    uint64_t inverse = 1;
    for (int iteration = 0; iteration < 6; ++iteration) {
        inverse *= 2 - modulus.limb[0] * inverse;
    }
    return 0 - inverse;
}

__host__ __device__ u16384 montgomery_reduce(u32768 product, u16384 modulus, uint64_t inverse) {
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
        if (carry) MP_TRAP();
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

__host__ __device__ u16384 montgomery_multiply(u16384 a, u16384 b, u16384 modulus,
                                             uint64_t inverse) {
    return montgomery_reduce(multiply(a, b), modulus, inverse);
}

__host__ __device__ u16384 to_montgomery(u16384 value, u16384 modulus) {
    u32768 shifted = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) {
        shifted.limb[index + MP_LIMBS] = value.limb[index];
    }
    return reduce_bits(shifted.limb, 64 * MP_PRODUCT_LIMBS, modulus);
}

__host__ __device__ u16384 pow_mod(u16384 base, u16384 exponent, u16384 modulus) {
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
    for (int index = 0; index < MP_LIMBS; ++index) {
        final.limb[index] = montgomery_result.limb[index];
    }
    return montgomery_reduce(final, modulus, inverse);
}

__host__ __device__ u16384 pow_mod_fixed(u16384 base, const u16384 *windows,
                                        u16384 exponent, u16384 modulus) {
    if (!(modulus.limb[0] & 1)) return pow_mod(base, exponent, modulus);
    uint64_t inverse = montgomery_inverse(modulus);
    u16384 montgomery_result = windows[0];
    for (int index = 0; index < 16 * MP_LIMBS; ++index) {
        unsigned digit = (exponent.limb[index / 16] >> (4 * (index % 16))) & 15;
        if (digit) {
            montgomery_result = montgomery_multiply(
                montgomery_result, windows[16 * index + digit], modulus, inverse);
        }
    }
    u32768 final = {{0, 0, 0, 0, 0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) {
        final.limb[index] = montgomery_result.limb[index];
    }
    return montgomery_reduce(final, modulus, inverse);
}

__host__ __device__ void generate_bases(u16384 g, u16384 h, u16384 p,
                                        u16384 *g_powers, u16384 *h_powers) {
    if (!(p.limb[0] & 1)) return;
    int bits = bit_length(subtract(p, from_u64(1)));
    uint64_t inverse = montgomery_inverse(p);
    u16384 g_power = to_montgomery(g, p);
    u16384 h_power = to_montgomery(h, p);
    for (int index = 0; index < bits; ++index) {
        g_powers[index] = g_power;
        h_powers[index] = h_power;
        if (index + 1 < bits) {
            g_power = montgomery_multiply(g_power, g_power, p, inverse);
            h_power = montgomery_multiply(h_power, h_power, p, inverse);
        }
    }
}

__global__ void prepare_bases(RelationArgs args) {
    if (blockIdx.x || threadIdx.x) return;
    generate_bases(*args.g, *args.h, *args.p, args.g_powers, args.h_powers);
}

__global__ void prepare_window_one(RelationArgs args) {
    if (blockIdx.x || threadIdx.x) return;
    u16384 p = *args.p;
    if (!(p.limb[0] & 1)) return;
    u16384 one = to_montgomery(from_u64(1), p);
    args.g_windows[0] = one;
    args.h_windows[0] = one;
}

__global__ void prepare_windows(RelationArgs args) {
    int window = blockIdx.x;
    unsigned digit = threadIdx.x;
    u16384 p = *args.p;
    int bits = bit_length(subtract(p, from_u64(1)));
    if (4 * window >= bits || !(p.limb[0] & 1)) return;
    uint64_t inverse = montgomery_inverse(p);
    u16384 one = args.g_windows[0];
    u16384 g_value = one;
    u16384 h_value = one;
    int first = 1;
    for (unsigned bit = 0; bit < 4; ++bit) {
        int index = 4 * window + bit;
        if (index < bits && ((digit >> bit) & 1)) {
            if (first) {
                g_value = args.g_powers[index];
                h_value = args.h_powers[index];
                first = 0;
            } else {
                g_value = montgomery_multiply(
                    g_value, args.g_powers[index], p, inverse);
                h_value = montgomery_multiply(
                    h_value, args.h_powers[index], p, inverse);
            }
        }
    }
    args.g_windows[16 * window + digit] = g_value;
    args.h_windows[16 * window + digit] = h_value;
}

__host__ __device__ uint64_t mod_small(u16384 value, uint64_t divisor) {
    u128 remainder = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        remainder = ((remainder << 64) | value.limb[index]) % divisor;
    }
    return (uint64_t)remainder;
}

__host__ __device__ u16384 div_small(u16384 value, uint64_t divisor) {
    u16384 quotient = {{0, 0, 0, 0}};
    u128 remainder = 0;
    for (int index = MP_LIMBS - 1; index >= 0; --index) {
        u128 current = (remainder << 64) | value.limb[index];
        quotient.limb[index] = (uint64_t)(current / divisor);
        remainder = current % divisor;
    }
    return quotient;
}

__host__ __device__ void candidate_exponents(u16384 order, uint64_t seed, uint32_t index,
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

__host__ __device__ void store_limbs(u16384 value, uint64_t output[MP_LIMBS]) {
    for (int index = 0; index < MP_LIMBS; ++index) output[index] = value.limb[index];
}

__global__ void collect_relations_mp(RelationArgs args,
                                     const uint32_t * __restrict__ factor_base,
                                     RelationMP * __restrict__ out,
                                     unsigned int * __restrict__ smooth,
                                     unsigned int * __restrict__ cofactor,
                                     unsigned int * __restrict__ overflow) {
    uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= args.candidates) return;
    u16384 p = *args.p;
    u16384 order = subtract(p, from_u64(1));
    u16384 a, b;
    candidate_exponents(order, args.seed, index, &a, &b);
    u16384 ga = pow_mod_fixed(*args.g, args.g_windows, a, p);
    u16384 hb = pow_mod_fixed(*args.h, args.h_windows, b, p);
    u16384 x = mul_mod(ga, hb, p);
    u16384 residual = x;
    RelationMP relation = {};
    uint32_t count = 0;
    for (uint32_t factor = 0; factor < args.fb_count && compare_u64(residual, 1) > 0;
         ++factor) {
        uint64_t prime = factor_base[factor];
        while (mod_small(residual, prime) == 0) {
            residual = div_small(residual, prime);
            if (count == 0 || relation.cols[count - 1] != factor) {
                if (count == FB_MAX_TERMS) {
                    atomicAdd(overflow, 1);
                    goto write;
                }
                relation.cols[count] = factor;
                relation.exps[count] = 1;
                ++count;
            } else {
                ++relation.exps[count - 1];
            }
            if (compare_u64(residual, 1) == 0) break;
        }
    }

write:
    if (compare_u64(residual, 1) == 0) atomicAdd(smooth, 1);
    else atomicAdd(cofactor, 1);
    store_limbs(x, relation.value);
    store_limbs(residual, relation.cofactor);
    store_limbs(a, relation.a);
    store_limbs(b, relation.b);
    relation.count = count;
    out[index] = relation;
}

static void check_cuda(const char *stage) {
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", stage, cudaGetErrorString(error));
        exit(1);
    }
}

static std::vector<uint32_t> sieve_primes(uint32_t bound, u16384 p) {
    std::vector<uint8_t> mark((size_t)bound + 1, 0);
    std::vector<uint32_t> primes;
    for (uint32_t value = 2; value <= bound; ++value) {
        if (!mark[value]) {
            if (compare_u64(p, value) > 0 && primes.size() < FB_INDEX_MAX) {
                primes.push_back(value);
            }
            if ((uint64_t)value * value <= bound) {
                for (uint64_t multiple = (uint64_t)value * value;
                     multiple <= bound; multiple += value) {
                    mark[(uint32_t)multiple] = 1;
                }
            }
        }
    }
    return primes;
}

int main(int argc, char **argv) {
    auto process_start = std::chrono::steady_clock::now();
    u16384 p = {{2311, 0, 0, 0}}, g = {{2, 0, 0, 0}}, h = {{1, 0, 0, 0}};
    uint64_t seed = 20261209;
    uint32_t bound = 13, candidates = 4096;
    const char *output_path = nullptr;
    const char *output_format = "bin";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--p") && i + 1 < argc) {
            if (!parse_u16384(argv[++i], &p)) return 2;
        } else if (!strcmp(argv[i], "--g") && i + 1 < argc) {
            if (!parse_u16384(argv[++i], &g)) return 2;
        } else if (!strcmp(argv[i], "--h") && i + 1 < argc) {
            if (!parse_u16384(argv[++i], &h)) return 2;
        } else if (!strcmp(argv[i], "--seed") && i + 1 < argc) {
            seed = strtoull(argv[++i], nullptr, 10);
        } else if (!strcmp(argv[i], "--bound") && i + 1 < argc) {
            bound = (uint32_t)strtoull(argv[++i], nullptr, 10);
        } else if (!strcmp(argv[i], "--candidates") && i + 1 < argc) {
            candidates = (uint32_t)strtoull(argv[++i], nullptr, 10);
        } else if (!strcmp(argv[i], "--output") && i + 1 < argc) {
            output_path = argv[++i];
        } else if (!strcmp(argv[i], "--output-format") && i + 1 < argc) {
            output_format = argv[++i];
        } else if (!strcmp(argv[i], "--cache-capacity") && i + 1 < argc) {
            (void)strtoull(argv[++i], nullptr, 10);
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

    std::vector<uint32_t> primes = sieve_primes(bound, p);
    if (primes.empty()) return 2;
    RelationArgs args;
    args.seed = seed;
    args.fb_count = (uint32_t)primes.size();
    args.candidates = candidates;

    uint32_t *d_primes = nullptr;
    RelationMP *d_relations = nullptr;
    unsigned int *d_stats = nullptr;
    u16384 *d_p = nullptr, *d_g = nullptr, *d_h = nullptr;
    u16384 *d_g_powers = nullptr;
    u16384 *d_h_powers = nullptr;
    u16384 *d_g_windows = nullptr;
    u16384 *d_h_windows = nullptr;
    size_t power_bytes = 64 * MP_LIMBS * sizeof(u16384);
    size_t window_bytes = 4 * power_bytes;
    cudaMalloc(&d_primes, primes.size() * sizeof(uint32_t));
    cudaMalloc(&d_relations, (size_t)candidates * sizeof(RelationMP));
    cudaMalloc(&d_stats, 3 * sizeof(unsigned int));
    cudaMalloc(&d_p, sizeof(u16384));
    cudaMalloc(&d_g, sizeof(u16384));
    cudaMalloc(&d_h, sizeof(u16384));
    cudaMalloc(&d_g_powers, power_bytes);
    cudaMalloc(&d_h_powers, power_bytes);
    cudaMalloc(&d_g_windows, window_bytes);
    cudaMalloc(&d_h_windows, window_bytes);
    args.p = d_p;
    args.g = d_g;
    args.h = d_h;
    args.g_powers = d_g_powers;
    args.h_powers = d_h_powers;
    args.g_windows = d_g_windows;
    args.h_windows = d_h_windows;
    check_cuda("alloc");
    cudaMemcpy(d_primes, primes.data(), primes.size() * sizeof(uint32_t),
               cudaMemcpyHostToDevice);
    cudaMemcpy(d_p, &p, sizeof(u16384), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g, &g, sizeof(u16384), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, &h, sizeof(u16384), cudaMemcpyHostToDevice);
    cudaMemset(d_stats, 0, 3 * sizeof(unsigned int));
    check_cuda("input transfer");

    auto warmup_start = std::chrono::steady_clock::now();
    std::vector<u16384> host_g_powers(64 * MP_LIMBS);
    std::vector<u16384> host_h_powers(64 * MP_LIMBS);
    generate_bases(g, h, p, host_g_powers.data(), host_h_powers.data());
    cudaMemcpy(d_g_powers, host_g_powers.data(), power_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_h_powers, host_h_powers.data(), power_bytes, cudaMemcpyHostToDevice);
    check_cuda("base transfer");
    double warmup_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - warmup_start).count();

    cudaEvent_t kernel_start, kernel_stop;
    cudaEventCreate(&kernel_start);
    cudaEventCreate(&kernel_stop);
    int threads = 128;
    int blocks = (candidates + threads - 1) / threads;
    cudaEventRecord(kernel_start);
    int windows = (bit_length(subtract(p, from_u64(1))) + 3) / 4;
    prepare_window_one<<<1, 1>>>(args);
    prepare_windows<<<windows, 16>>>(args);
    collect_relations_mp<<<blocks, threads>>>(args, d_primes, d_relations,
                                               d_stats, d_stats + 1, d_stats + 2);
    cudaEventRecord(kernel_stop);
    check_cuda("kernel launch");
    cudaEventSynchronize(kernel_stop);
    check_cuda("kernel completion");
    float kernel_milliseconds = 0;
    cudaEventElapsedTime(&kernel_milliseconds, kernel_start, kernel_stop);

    std::vector<RelationMP> relations(candidates);
    unsigned int stats[3];
    cudaMemcpy(relations.data(), d_relations,
               (size_t)candidates * sizeof(RelationMP), cudaMemcpyDeviceToHost);
    cudaMemcpy(stats, d_stats, sizeof(stats), cudaMemcpyDeviceToHost);
    check_cuda("output transfer");
    double process_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - process_start).count();

    BinaryHeader header;
    memset(&header, 0, sizeof(header));
    header.magic = MAGIC;
    header.version = 9;
    header.candidates = candidates;
    header.emitted = candidates;
    header.smooth = stats[0];
    header.cofactor = stats[1];
    header.overflow = stats[2];
    header.fb_count = args.fb_count;
    header.relation_count_size = FB_MAX_TERMS;
    header.cols_size = 4u * FB_MAX_TERMS;
    header.exps_size = 4u * FB_MAX_TERMS;
    header.warmup_seconds = warmup_seconds;
    header.kernel_seconds = kernel_milliseconds / 1000.0;
    header.process_seconds = process_seconds;

    FILE *target = output_path ? fopen(output_path, "wb") : stdout;
    if (!target) { perror("output"); return 1; }
    fwrite(&header, sizeof(header), 1, target);
    fwrite(primes.data(), sizeof(uint32_t), primes.size(), target);
    fwrite(relations.data(), sizeof(RelationMP), relations.size(), target);
    if (output_path) fclose(target);
    printf("{\"device\":\"cuda-mp256\",\"binary_output\":true,\"version\":9,"
           "\"candidates\":%u,\"emitted\":%u,\"smooth\":%u,\"cofactor\":%u,"
           "\"overflow\":%u,\"warmup_seconds\":%.9f,\"kernel_seconds\":%.9f,"
           "\"process_seconds\":%.9f}\n",
           candidates, candidates, stats[0], stats[1], stats[2],
           header.warmup_seconds, header.kernel_seconds, process_seconds);

    cudaEventDestroy(kernel_start);
    cudaEventDestroy(kernel_stop);
    cudaFree(d_primes);
    cudaFree(d_relations);
    cudaFree(d_stats);
    cudaFree(d_p);
    cudaFree(d_g);
    cudaFree(d_h);
    cudaFree(d_g_powers);
    cudaFree(d_h_powers);
    cudaFree(d_g_windows);
    cudaFree(d_h_windows);
    return 0;
}
