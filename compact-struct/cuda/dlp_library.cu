#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

#define FB_MAX 64
#define FB_INDEX_MAX 65536u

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

struct RelationArgs {
    uint64_t p;
    uint64_t order;
    uint64_t g;
    uint64_t h;
    uint64_t seed;
    uint32_t fb_count;
    uint32_t candidates;
};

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

__device__ uint64_t pow_mod(uint64_t base, uint64_t exponent, uint64_t modulus) {
    uint64_t result = 1;
    base %= modulus;
    while (exponent) {
        if (exponent & 1) result = mul_mod(result, base, modulus);
        base = mul_mod(base, base, modulus);
        exponent >>= 1;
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
    uint16_t local_cols[FB_MAX];
    int32_t local_exps[FB_MAX];

    for (uint32_t i = 0; i < args.fb_count; ++i) {
        uint32_t prime = factor_base[i];
        while (residual % prime == 0) {
            residual /= prime;
            if (count == 0 || local_cols[count - 1] != (uint16_t)i) {
                if (count == FB_MAX) { atomicAdd(overflow, 1); goto write; }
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

write:
    if (residual == 1) atomicAdd(smooth, 1); else atomicAdd(cofactor, 1);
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
            relation.cols[i] = local_cols[i];
            relation.exps[i] = local_exps[i];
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
    uint32_t local_cols[FB_MAX];
    int32_t local_exps[FB_MAX];

    for (uint32_t i = 0; i < args.fb_count; ++i) {
        uint32_t prime = factor_base[i];
        while (residual % prime == 0) {
            residual /= prime;
            if (count == 0 || local_cols[count - 1] != i) {
                if (count == FB_MAX) { atomicAdd(overflow, 1); goto write64; }
                local_cols[count] = i;
                local_exps[count] = 1;
                ++count;
            } else {
                ++local_exps[count - 1];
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
            relation.cols[i] = local_cols[i];
            relation.exps[i] = local_exps[i];
        }
        out[position] = relation;
    }
}

static std::vector<uint32_t> sieve_primes(uint32_t bound, uint64_t p) {
    std::vector<uint8_t> mark((size_t)bound + 1, 0);
    std::vector<uint32_t> primes;
    for (uint32_t value = 2; value <= bound; ++value) {
        if (!mark[value]) {
            if ((uint64_t)value < p && primes.size() < FB_INDEX_MAX) primes.push_back(value);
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

struct DlpContext {
    uint32_t max_candidates;
    uint32_t *d_primes;
    void *d_relations;
    unsigned int *d_stats;
    uint32_t *h_primes;
    void *h_relations;
    unsigned int *h_stats;
    size_t record_size;
    std::vector<uint32_t> primes;
};

extern "C" {

void dlp_destroy(void *opaque);

void *dlp_create(uint32_t max_candidates) {
    if (max_candidates == 0) return nullptr;
    DlpContext *ctx = new DlpContext();
    ctx->max_candidates = max_candidates;
    ctx->record_size = sizeof(Relation64);
    ctx->d_primes = nullptr;
    ctx->d_relations = nullptr;
    ctx->d_stats = nullptr;
    ctx->h_primes = nullptr;
    ctx->h_relations = nullptr;
    ctx->h_stats = nullptr;

    cudaMalloc(&ctx->d_primes, FB_INDEX_MAX * sizeof(uint32_t));
    cudaMalloc(&ctx->d_relations, (size_t)max_candidates * ctx->record_size);
    cudaMalloc(&ctx->d_stats, sizeof(unsigned int) * 4);
    cudaMallocHost(&ctx->h_primes, FB_INDEX_MAX * sizeof(uint32_t));
    cudaMallocHost(&ctx->h_relations, (size_t)max_candidates * ctx->record_size);
    cudaMallocHost(&ctx->h_stats, sizeof(unsigned int) * 4);
    if (cudaGetLastError() != cudaSuccess) {
        dlp_destroy(ctx);
        return nullptr;
    }
    return ctx;
}

void dlp_destroy(void *opaque) {
    DlpContext *ctx = (DlpContext *)opaque;
    if (!ctx) return;
    cudaFree(ctx->d_primes);
    cudaFree(ctx->d_relations);
    cudaFree(ctx->d_stats);
    cudaFreeHost(ctx->h_primes);
    cudaFreeHost(ctx->h_relations);
    cudaFreeHost(ctx->h_stats);
    delete ctx;
}

int dlp_collect(void *opaque, uint64_t p, uint64_t g, uint64_t h, uint64_t seed,
                uint32_t bound, uint32_t candidates,
                uint8_t *output, size_t output_capacity,
                uint32_t *emitted, double *transfer_seconds, double *kernel_seconds) {
    DlpContext *ctx = (DlpContext *)opaque;
    if (!ctx || candidates == 0 || candidates > ctx->max_candidates || !output || !emitted) return 2;
    bool wide = p >= (1ULL << 32);
    ctx->primes = sieve_primes(bound, p);
    if (ctx->primes.empty()) return 3;

    size_t record_size = wide ? sizeof(Relation64) : sizeof(Relation);
    size_t factor_bytes = ctx->primes.size() * sizeof(uint32_t);
    size_t relation_bytes = (size_t)candidates * record_size;
    size_t needed = sizeof(BinaryHeader) + factor_bytes + relation_bytes;
    if (output_capacity < needed) return 4;

    memcpy(ctx->h_primes, ctx->primes.data(), factor_bytes);
    ctx->h_stats[0] = ctx->h_stats[1] = ctx->h_stats[2] = ctx->h_stats[3] = 0;

    auto transfer_start = std::chrono::steady_clock::now();
    cudaMemcpyAsync(ctx->d_primes, ctx->h_primes, factor_bytes, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(ctx->d_stats, ctx->h_stats, sizeof(unsigned int) * 4, cudaMemcpyHostToDevice);
    cudaStreamSynchronize(0);
    double transfer = std::chrono::duration<double>(std::chrono::steady_clock::now() - transfer_start).count();

    RelationArgs args;
    args.p = p;
    args.order = p - 1;
    args.g = g;
    args.h = h;
    args.seed = seed;
    args.fb_count = (uint32_t)ctx->primes.size();
    args.candidates = candidates;

    uint32_t block = 256;
    RelationArgs warm_args = args;
    warm_args.candidates = candidates < 256 ? candidates : 256;
    uint32_t warm_grid = (warm_args.candidates + block - 1) / block;
    if (wide) {
        collect_relations_wide<<<warm_grid, block>>>(warm_args, ctx->d_primes,
            (Relation64 *)ctx->d_relations, ctx->d_stats, ctx->d_stats + 1,
            ctx->d_stats + 2, ctx->d_stats + 3);
    } else {
        collect_relations<<<warm_grid, block>>>(warm_args, ctx->d_primes,
            (Relation *)ctx->d_relations, ctx->d_stats, ctx->d_stats + 1,
            ctx->d_stats + 2, ctx->d_stats + 3);
    }
    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) return 5;

    ctx->h_stats[0] = ctx->h_stats[1] = ctx->h_stats[2] = ctx->h_stats[3] = 0;
    cudaMemcpyAsync(ctx->d_stats, ctx->h_stats, sizeof(unsigned int) * 4, cudaMemcpyHostToDevice);
    cudaStreamSynchronize(0);

    uint32_t grid = (candidates + block - 1) / block;
    auto kernel_start = std::chrono::steady_clock::now();
    if (wide) {
        collect_relations_wide<<<grid, block>>>(args, ctx->d_primes,
            (Relation64 *)ctx->d_relations, ctx->d_stats, ctx->d_stats + 1,
            ctx->d_stats + 2, ctx->d_stats + 3);
    } else {
        collect_relations<<<grid, block>>>(args, ctx->d_primes,
            (Relation *)ctx->d_relations, ctx->d_stats, ctx->d_stats + 1,
            ctx->d_stats + 2, ctx->d_stats + 3);
    }
    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) return 6;
    double kernel = std::chrono::duration<double>(std::chrono::steady_clock::now() - kernel_start).count();

    transfer_start = std::chrono::steady_clock::now();
    cudaMemcpyAsync(ctx->h_stats, ctx->d_stats, sizeof(unsigned int) * 4, cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(0);
    uint32_t count = ctx->h_stats[0];
    if (count > candidates) count = candidates;
    cudaMemcpyAsync(ctx->h_relations, ctx->d_relations, (size_t)count * record_size, cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(0);
    transfer += std::chrono::duration<double>(std::chrono::steady_clock::now() - transfer_start).count();

    BinaryHeader header{};
    header.magic = 0x444c5031;
    header.version = wide ? 2 : 1;
    header.candidates = candidates;
    header.emitted = count;
    header.smooth = ctx->h_stats[1];
    header.cofactor = ctx->h_stats[2];
    header.overflow = ctx->h_stats[3];
    header.fb_count = (uint32_t)ctx->primes.size();
    header.relation_count_size = FB_MAX;
    header.cols_size = wide ? 4u * FB_MAX : 2u * FB_MAX;
    header.exps_size = 4u * FB_MAX;
    header.warmup_seconds = 0.0;
    header.kernel_seconds = kernel;
    header.process_seconds = kernel + transfer;

    memcpy(output, &header, sizeof(header));
    memcpy(output + sizeof(header), ctx->primes.data(), factor_bytes);
    memcpy(output + sizeof(header) + factor_bytes, ctx->h_relations, (size_t)count * record_size);

    *emitted = count;
    if (transfer_seconds) *transfer_seconds = transfer;
    if (kernel_seconds) *kernel_seconds = kernel;
    return 0;
}

}
