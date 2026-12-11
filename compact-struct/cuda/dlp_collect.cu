#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#define FB_MAX 64

struct RelationArgs {
    uint64_t p;
    uint64_t order;
    uint64_t g;
    uint64_t h;
    uint64_t seed;
    uint32_t fb_count;
    uint32_t candidates;
};

#pragma pack(push, 1)
struct Relation {
    uint32_t value;
    uint32_t cofactor;
    uint32_t a;
    uint32_t b;
    uint32_t count;
    uint16_t cols[FB_MAX];
    int32_t exps[FB_MAX];
};

struct Relation64 {
    uint64_t value;
    uint64_t cofactor;
    uint64_t a;
    uint64_t b;
    uint32_t count;
    uint32_t cols[FB_MAX];
    int32_t exps[FB_MAX];
};
#pragma pack(pop)

#pragma pack(push, 1)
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

__host__ __device__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__host__ __device__ inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) {
    return (uint64_t)((__uint128_t)a * b % m);
}

__device__ uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t result = 1;
    base %= mod;
    while (exp) {
        if (exp & 1) result = mul_mod(result, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1;
    }
    return result;
}

__global__ void collect_relations(RelationArgs args,
                                  const uint32_t * __restrict__ factor_base,
                                  Relation * __restrict__ out,
                                  unsigned int * __restrict__ counter,
                                  unsigned int * __restrict__ smooth,
                                  unsigned int * __restrict__ cofactor,
                                  unsigned int * __restrict__ overflow) {
    uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= args.candidates) return;

    uint64_t state = splitmix64(args.seed + index * 0x9e3779b97f4a7c15ULL);
    uint32_t a = (uint32_t)(state % args.order);
    state = splitmix64(state + 1);
    uint32_t b = (uint32_t)(state % args.order);

    uint64_t x = mul_mod(pow_mod(args.g, a, args.p), pow_mod(args.h, b, args.p), args.p);
    uint32_t residual = (uint32_t)x;

    uint8_t count = 0;
    uint16_t cols[FB_MAX];
    int32_t exps[FB_MAX];

    for (uint32_t i = 0; i < args.fb_count; ++i) {
        uint32_t prime = factor_base[i];
        while (residual % prime == 0) {
            residual /= prime;
            if (count == 0 || cols[count - 1] != (uint16_t)i) {
                if (count == FB_MAX) { atomicAdd(overflow, 1); goto write; }
                cols[count] = (uint16_t)i;
                exps[count] = 1;
                ++count;
            } else {
                ++exps[count - 1];
            }
            if (residual == 1) break;
        }
        if (residual == 1) break;
    }

write:
    if (residual == 1) {
        atomicAdd(smooth, 1);
    } else {
        atomicAdd(cofactor, 1);
    }

    {
        unsigned int position = atomicAdd(counter, 1);
        if (position >= args.candidates) return;
        Relation relation;
        relation.value = (uint32_t)x;
        relation.cofactor = residual;
        relation.a = a;
        relation.b = b;
        relation.count = count;
        for (uint32_t i = 0; i < count; ++i) {
            relation.cols[i] = cols[i];
            relation.exps[i] = exps[i];
        }
        out[position] = relation;
    }
}

__global__ void collect_relations_wide(RelationArgs args,
                                       const uint32_t * __restrict__ factor_base,
                                       Relation64 * __restrict__ out,
                                       unsigned int * __restrict__ counter,
                                       unsigned int * __restrict__ smooth,
                                       unsigned int * __restrict__ cofactor,
                                       unsigned int * __restrict__ overflow) {
    uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= args.candidates) return;

    uint64_t state = splitmix64(args.seed + (uint64_t)index * 0x9e3779b97f4a7c15ULL);
    uint64_t a = state % args.order;
    state = splitmix64(state + 1);
    uint64_t b = state % args.order;

    uint64_t x = mul_mod(pow_mod(args.g, a, args.p), pow_mod(args.h, b, args.p), args.p);
    uint64_t residual = x;

    uint8_t count = 0;
    uint32_t cols[FB_MAX];
    int32_t exps[FB_MAX];

    for (uint32_t i = 0; i < args.fb_count; ++i) {
        uint32_t prime = factor_base[i];
        while (residual % prime == 0) {
            residual /= prime;
            if (count == 0 || cols[count - 1] != i) {
                if (count == FB_MAX) { atomicAdd(overflow, 1); goto write64; }
                cols[count] = i;
                exps[count] = 1;
                ++count;
            } else {
                ++exps[count - 1];
            }
            if (residual == 1) break;
        }
        if (residual == 1) break;
    }

write64:
    if (residual == 1) atomicAdd(smooth, 1); else atomicAdd(cofactor, 1);
    {
        unsigned int position = atomicAdd(counter, 1);
        if (position >= args.candidates) return;
        Relation64 relation;
        relation.value = x;
        relation.cofactor = residual;
        relation.a = a;
        relation.b = b;
        relation.count = count;
        for (uint32_t i = 0; i < count; ++i) {
            relation.cols[i] = cols[i];
            relation.exps[i] = exps[i];
        }
        out[position] = relation;
    }
}

static void check_cuda(const char *stage) {
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", stage, cudaGetErrorString(error));
        exit(1);
    }
}

static std::vector<uint32_t> sieve_primes(uint32_t bound, uint64_t p) {
    std::vector<uint8_t> mark((size_t)bound + 1, 0);
    std::vector<uint32_t> primes;
    for (uint32_t value = 2; value <= bound; ++value) {
        if (!mark[value]) {
            if ((uint64_t)value < p && primes.size() < 65536u) primes.push_back(value);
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
    uint64_t p = 2311, g = 2, h = 1, seed = 20261209;
    uint32_t bound = 13, candidates = 4096;
    const char *output_path = nullptr;
    const char *output_format = "json";
    int force_wide = 0;
    for (int i = 1; i < argc; ++i) {
        auto take = [&](const char *name) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                exit(2);
            }
            return strtoull(argv[++i], nullptr, 10);
        };
        auto take_string = [&](const char *name) {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                exit(2);
            }
            return argv[++i];
        };
        if (!strcmp(argv[i], "--p")) p = take("--p");
        else if (!strcmp(argv[i], "--g")) g = take("--g");
        else if (!strcmp(argv[i], "--h")) h = take("--h");
        else if (!strcmp(argv[i], "--seed")) seed = take("--seed");
        else if (!strcmp(argv[i], "--bound")) bound = (uint32_t)take("--bound");
        else if (!strcmp(argv[i], "--candidates")) candidates = (uint32_t)take("--candidates");
        else if (!strcmp(argv[i], "--output")) output_path = take_string("--output");
        else if (!strcmp(argv[i], "--output-format")) output_format = take_string("--output-format");
        else if (!strcmp(argv[i], "--wide")) force_wide = 1;
        else if (!strcmp(argv[i], "--cache-capacity")) take("--cache-capacity");
        else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (p < 3 || bound < 2 || candidates == 0) return 2;
    bool wide = force_wide || p >= (1ULL << 32);

    std::vector<uint32_t> primes = sieve_primes(bound, p);
    if (primes.empty() || (!wide && primes.size() > 65535u)) return 2;

    RelationArgs args;
    args.p = p;
    args.order = p - 1;
    args.g = g;
    args.h = h;
    args.seed = seed;
    args.fb_count = (uint32_t)primes.size();
    args.candidates = candidates;

    size_t record_size = wide ? sizeof(Relation64) : sizeof(Relation);
    size_t output_bytes = (size_t)candidates * record_size;

    uint32_t *d_primes = nullptr;
    void *d_relations = nullptr;
    unsigned int *d_stats = nullptr;
    uint32_t *h_primes = nullptr;
    unsigned int *h_stats = nullptr;
    void *h_relations = nullptr;

    cudaMalloc(&d_primes, primes.size() * sizeof(uint32_t));
    cudaMalloc(&d_relations, output_bytes);
    cudaMalloc(&d_stats, sizeof(unsigned int) * 4);
    cudaMallocHost(&h_primes, primes.size() * sizeof(uint32_t));
    cudaMallocHost(&h_stats, sizeof(unsigned int) * 4);
    check_cuda("alloc");

    memcpy(h_primes, primes.data(), primes.size() * sizeof(uint32_t));
    h_stats[0] = h_stats[1] = h_stats[2] = h_stats[3] = 0;
    auto transfer_start = std::chrono::steady_clock::now();
    cudaMemcpyAsync(d_primes, h_primes, primes.size() * sizeof(uint32_t),
                    cudaMemcpyHostToDevice);
    cudaMemcpyAsync(d_stats, h_stats, sizeof(unsigned int) * 4, cudaMemcpyHostToDevice);
    cudaStreamSynchronize(0);
    double transfer_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - transfer_start).count();
    check_cuda("pinned-copy");

    RelationArgs warm_args = args;
    warm_args.candidates = candidates < 256 ? candidates : 256;
    auto warm_start = std::chrono::steady_clock::now();
    uint32_t block = 256;
    uint32_t warm_grid = (warm_args.candidates + block - 1) / block;
    if (wide) {
        collect_relations_wide<<<warm_grid, block>>>(warm_args, d_primes,
            (Relation64 *)d_relations, d_stats, d_stats + 1, d_stats + 2, d_stats + 3);
    } else {
        collect_relations<<<warm_grid, block>>>(warm_args, d_primes,
            (Relation *)d_relations, d_stats, d_stats + 1, d_stats + 2, d_stats + 3);
    }
    cudaDeviceSynchronize();
    check_cuda("warmup");
    double warmup_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - warm_start).count();

    h_stats[0] = h_stats[1] = h_stats[2] = h_stats[3] = 0;
    cudaMemcpyAsync(d_stats, h_stats, sizeof(unsigned int) * 4, cudaMemcpyHostToDevice);
    cudaStreamSynchronize(0);
    check_cuda("reset");

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    uint32_t grid = (candidates + block - 1) / block;
    cudaEventRecord(start);
    if (wide) {
        collect_relations_wide<<<grid, block>>>(args, d_primes,
            (Relation64 *)d_relations, d_stats, d_stats + 1, d_stats + 2, d_stats + 3);
    } else {
        collect_relations<<<grid, block>>>(args, d_primes,
            (Relation *)d_relations, d_stats, d_stats + 1, d_stats + 2, d_stats + 3);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    check_cuda("launch");
    float kernel_ms = 0.0f;
    cudaEventElapsedTime(&kernel_ms, start, stop);

    auto return_start = std::chrono::steady_clock::now();
    cudaMemcpyAsync(h_stats, d_stats, sizeof(unsigned int) * 4, cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(0);
    uint32_t emitted = h_stats[0];
    if (emitted > candidates) emitted = candidates;
    cudaMallocHost(&h_relations, output_bytes);
    check_cuda("pinned-output");
    cudaMemcpyAsync(h_relations, d_relations, (size_t)emitted * record_size,
                    cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(0);
    transfer_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - return_start).count();
    check_cuda("pinned-return");
    unsigned int stats[4] = {h_stats[0], h_stats[1], h_stats[2], h_stats[3]};
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    bool use_binary = !strcmp(output_format, "bin");
    if (use_binary) {
        FILE *target = output_path ? fopen(output_path, "wb") : stdout;
        if (!target) { perror("output"); return 1; }
        BinaryHeader header{};
        header.magic = 0x444c5031;
        header.version = wide ? 2 : 1;
        header.candidates = candidates;
        header.emitted = emitted;
        header.smooth = stats[1];
        header.cofactor = stats[2];
        header.overflow = stats[3];
        header.fb_count = (uint32_t)primes.size();
        header.relation_count_size = FB_MAX;
        header.cols_size = wide ? 4u * FB_MAX : 2u * FB_MAX;
        header.exps_size = 4u * FB_MAX;
        header.warmup_seconds = warmup_seconds;
        header.kernel_seconds = kernel_ms / 1000.0;
        fwrite(&header, sizeof(header), 1, target);
        fwrite(primes.data(), sizeof(uint32_t), primes.size(), target);
        fwrite(h_relations, record_size, emitted, target);
        double process_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - process_start).count();
        header.process_seconds = process_seconds;
        rewind(target);
        fwrite(&header, sizeof(header), 1, target);
        if (output_path) fclose(target);
        printf("{\"device\":\"cuda\",\"binary_output\":true,\"version\":%u,\"candidates\":%u,\"emitted\":%u,\"smooth\":%u,\"cofactor\":%u,\"overflow\":%u,\"transfer_seconds\":%.9f,\"process_seconds\":%.9f}\n",
               header.version, candidates, emitted, stats[1], stats[2], stats[3], transfer_seconds, process_seconds);
    } else {
        std::string factor_text;
        for (size_t i = 0; i < primes.size(); ++i) {
            if (i) factor_text += ",";
            factor_text += std::to_string(primes[i]);
        }
        FILE *target = output_path ? fopen(output_path, "w") : stdout;
        if (!target) { perror("output"); return 1; }
        fprintf(target, "{\"device\":\"cuda\",\"version\":%u,\"candidates\":%u,\"emitted\":%u,\"smooth\":%u,\"cofactor\":%u,\"overflow\":%u,\"warmup_seconds\":%.9f,\"kernel_seconds\":%.9f,\"factor_base\":[%s],\"relations\":[",
                wide ? 2u : 1u, candidates, emitted, stats[1], stats[2], stats[3], warmup_seconds,
                kernel_ms / 1000.0, factor_text.c_str());
        for (uint32_t i = 0; i < emitted; ++i) {
            uint64_t value, cov, a, b; uint8_t count;
            const int32_t *exps_ptr; uint32_t cols_store[FB_MAX];
            if (wide) {
                const Relation64 *rel = (const Relation64 *)h_relations + i;
                value = rel->value; cov = rel->cofactor; a = rel->a; b = rel->b;
                count = (uint8_t)rel->count; exps_ptr = rel->exps;
                for (uint32_t j = 0; j < rel->count; ++j) cols_store[j] = rel->cols[j];
            } else {
                const Relation *rel = (const Relation *)h_relations + i;
                value = rel->value; cov = rel->cofactor; a = rel->a; b = rel->b;
                count = (uint8_t)rel->count; exps_ptr = rel->exps;
                for (uint32_t j = 0; j < rel->count; ++j) cols_store[j] = rel->cols[j];
            }
            if (i) fprintf(target, ",");
            fprintf(target, "{\"a\":%llu,\"b\":%llu,\"x\":%llu,\"cofactor\":%llu,\"terms\":%u,\"cols\":[",
                    (unsigned long long)a, (unsigned long long)b,
                    (unsigned long long)value, (unsigned long long)cov, (unsigned)count);
            for (uint32_t j = 0; j < count; ++j) {
                if (j) fprintf(target, ",");
                fprintf(target, "%u", cols_store[j]);
            }
            fprintf(target, "],\"exps\":[");
            for (uint32_t j = 0; j < count; ++j) {
                if (j) fprintf(target, ",");
                fprintf(target, "%d", exps_ptr[j]);
            }
            fprintf(target, "]}");
        }
        double process_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - process_start).count();
        fprintf(target, "],\"process_seconds\":%.9f}", process_seconds);
        if (output_path) fclose(target);
    }

    cudaFreeHost(h_primes);
    cudaFreeHost(h_stats);
    cudaFreeHost(h_relations);
    cudaFree(d_primes); cudaFree(d_relations); cudaFree(d_stats);
    return 0;
}
