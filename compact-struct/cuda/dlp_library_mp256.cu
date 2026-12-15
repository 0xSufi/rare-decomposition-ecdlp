#define main dlp_collect_mp256_main
#include "dlp_collect_mp256.cu"
#undef main

struct DlpMpContext {
    uint32_t max_candidates;
    size_t prime_capacity;
    uint32_t *d_primes;
    RelationMP *d_relations;
    unsigned int *d_stats;
    uint32_t *h_primes;
    RelationMP *h_relations;
    unsigned int *h_stats;
    u16384 *d_p;
    u16384 *d_g;
    u16384 *d_h;
    u16384 *d_g_powers;
    u16384 *d_h_powers;
    u16384 *d_g_windows;
    u16384 *d_h_windows;
    u16384 cached_p;
    u16384 cached_g;
    u16384 cached_h;
    int bases_ready;
    std::vector<uint32_t> primes;
};

struct DlpMpView {
    const uint32_t *primes;
    const RelationMP *relations;
    uint32_t fb_count;
    uint32_t candidates;
    uint32_t emitted;
    uint32_t smooth;
    uint32_t cofactor;
    uint32_t overflow;
    double warmup_seconds;
    double kernel_seconds;
    double transfer_seconds;
    double process_seconds;
};

extern "C" {

void dlp_mp256_destroy(void *opaque);

void *dlp_mp256_create(uint32_t max_candidates) {
    if (max_candidates == 0) return nullptr;
    DlpMpContext *ctx = new DlpMpContext();
    ctx->max_candidates = max_candidates;
    ctx->d_primes = nullptr;
    ctx->d_relations = nullptr;
    ctx->d_stats = nullptr;
    ctx->h_primes = nullptr;
    ctx->h_relations = nullptr;
    ctx->h_stats = nullptr;
    ctx->d_p = nullptr;
    ctx->d_g = nullptr;
    ctx->d_h = nullptr;
    ctx->d_g_powers = nullptr;
    ctx->d_h_powers = nullptr;
    ctx->d_g_windows = nullptr;
    ctx->d_h_windows = nullptr;
    ctx->cached_p = from_u64(0);
    ctx->cached_g = from_u64(0);
    ctx->cached_h = from_u64(0);
    ctx->bases_ready = 0;
    size_t power_bytes = 64 * MP_LIMBS * sizeof(u16384);
    size_t window_bytes = 4 * power_bytes;
    ctx->prime_capacity = 0;
    cudaMalloc(&ctx->d_relations, (size_t)max_candidates * sizeof(RelationMP));
    cudaMalloc(&ctx->d_stats, 3 * sizeof(unsigned int));
    cudaMalloc(&ctx->d_p, sizeof(u16384));
    cudaMalloc(&ctx->d_g, sizeof(u16384));
    cudaMalloc(&ctx->d_h, sizeof(u16384));
    cudaMalloc(&ctx->d_g_powers, power_bytes);
    cudaMalloc(&ctx->d_h_powers, power_bytes);
    cudaMalloc(&ctx->d_g_windows, window_bytes);
    cudaMalloc(&ctx->d_h_windows, window_bytes);
    cudaMallocHost(&ctx->h_relations, (size_t)max_candidates * sizeof(RelationMP));
    cudaMallocHost(&ctx->h_stats, 3 * sizeof(unsigned int));
    if (cudaGetLastError() != cudaSuccess) {
        dlp_mp256_destroy(ctx);
        return nullptr;
    }
    return ctx;
}

void dlp_mp256_destroy(void *opaque) {
    DlpMpContext *ctx = (DlpMpContext *)opaque;
    if (!ctx) return;
    cudaFree(ctx->d_primes);
    cudaFree(ctx->d_relations);
    cudaFree(ctx->d_stats);
    cudaFree(ctx->d_p);
    cudaFree(ctx->d_g);
    cudaFree(ctx->d_h);
    cudaFree(ctx->d_g_powers);
    cudaFree(ctx->d_h_powers);
    cudaFree(ctx->d_g_windows);
    cudaFree(ctx->d_h_windows);
    cudaFreeHost(ctx->h_primes);
    cudaFreeHost(ctx->h_relations);
    cudaFreeHost(ctx->h_stats);
    delete ctx;
}

static int dlp_mp256_collect_impl(void *opaque,
                   const uint64_t *p, const uint64_t *g, const uint64_t *h,
                   uint64_t seed, uint32_t bound, uint32_t candidates,
                   uint8_t *output, size_t output_capacity, DlpMpView *view,
                   uint32_t *emitted, double *transfer_seconds, double *kernel_seconds) {
    DlpMpContext *ctx = (DlpMpContext *)opaque;
    if (!ctx || !p || !g || !h || candidates == 0 ||
        candidates > ctx->max_candidates || (!output && !view) || !emitted) return 2;
    u16384 vp = {{0, 0, 0, 0}}, vg = {{0, 0, 0, 0}}, vh = {{0, 0, 0, 0}};
    for (int index = 0; index < MP_LIMBS; ++index) {
        vp.limb[index] = p[index];
        vg.limb[index] = g[index];
        vh.limb[index] = h[index];
    }
    if (compare_u64(vp, 3) < 0 || is_zero(vg) ||
        compare(vg, vp) >= 0 || compare(vh, vp) >= 0) return 2;
    RelationArgs args;
    args.p = ctx->d_p;
    args.g = ctx->d_g;
    args.h = ctx->d_h;
    args.seed = seed;
    args.candidates = candidates;
    args.g_powers = ctx->d_g_powers;
    args.h_powers = ctx->d_h_powers;
    args.g_windows = ctx->d_g_windows;
    args.h_windows = ctx->d_h_windows;

    ctx->primes = sieve_primes(bound, vp);
    if (ctx->primes.empty()) return 3;
    args.fb_count = (uint32_t)ctx->primes.size();
    size_t factor_bytes = ctx->primes.size() * sizeof(uint32_t);
    size_t relation_bytes = (size_t)candidates * sizeof(RelationMP);
    size_t needed = sizeof(BinaryHeader) + factor_bytes + relation_bytes;
    if (output && output_capacity < needed) return 4;
    if (ctx->prime_capacity < ctx->primes.size()) {
        size_t new_capacity = ctx->primes.size();
        uint32_t *new_d_primes = nullptr, *new_h_primes = nullptr;
        if (cudaMalloc(&new_d_primes, new_capacity * sizeof(uint32_t)) != cudaSuccess) return 8;
        if (cudaMallocHost(&new_h_primes, new_capacity * sizeof(uint32_t)) != cudaSuccess) {
            cudaFree(new_d_primes);
            return 8;
        }
        cudaFree(ctx->d_primes);
        cudaFreeHost(ctx->h_primes);
        ctx->d_primes = new_d_primes;
        ctx->h_primes = new_h_primes;
        ctx->prime_capacity = new_capacity;
    }

    memcpy(ctx->h_primes, ctx->primes.data(), factor_bytes);
    ctx->h_stats[0] = ctx->h_stats[1] = ctx->h_stats[2] = 0;
    auto transfer_start = std::chrono::steady_clock::now();
    cudaMemcpyAsync(ctx->d_primes, ctx->h_primes, factor_bytes, cudaMemcpyHostToDevice);
    cudaMemcpyAsync(ctx->d_stats, ctx->h_stats, 3 * sizeof(unsigned int), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(ctx->d_p, &vp, sizeof(u16384), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(ctx->d_g, &vg, sizeof(u16384), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(ctx->d_h, &vh, sizeof(u16384), cudaMemcpyHostToDevice);
    cudaStreamSynchronize(0);
    double transfer = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - transfer_start).count();

    double warmup = 0.0;
    if (!ctx->bases_ready || compare(ctx->cached_p, vp) ||
        compare(ctx->cached_g, vg) || compare(ctx->cached_h, vh)) {
        auto warmup_start = std::chrono::steady_clock::now();
        std::vector<u16384> host_g_powers(64 * MP_LIMBS);
        std::vector<u16384> host_h_powers(64 * MP_LIMBS);
        generate_bases(vg, vh, vp, host_g_powers.data(), host_h_powers.data());
        size_t power_bytes = 64 * MP_LIMBS * sizeof(u16384);
        cudaMemcpy(ctx->d_g_powers, host_g_powers.data(), power_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(ctx->d_h_powers, host_h_powers.data(), power_bytes, cudaMemcpyHostToDevice);
        int windows = (bit_length(subtract(vp, from_u64(1))) + 3) / 4;
        prepare_window_one<<<1, 1>>>(args);
        prepare_windows<<<windows, 16>>>(args);
        cudaDeviceSynchronize();
        if (cudaGetLastError() != cudaSuccess) return 7;
        warmup = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - warmup_start).count();
        ctx->cached_p = vp;
        ctx->cached_g = vg;
        ctx->cached_h = vh;
        ctx->bases_ready = 1;
    }

    uint32_t block = 128;
    uint32_t grid = (candidates + block - 1) / block;
    auto kernel_start = std::chrono::steady_clock::now();
    collect_relations_mp<<<grid, block>>>(
        args, ctx->d_primes, ctx->d_relations,
        ctx->d_stats, ctx->d_stats + 1, ctx->d_stats + 2);
    cudaDeviceSynchronize();
    if (cudaGetLastError() != cudaSuccess) return 6;
    double kernel = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - kernel_start).count();

    transfer_start = std::chrono::steady_clock::now();
    cudaMemcpyAsync(ctx->h_stats, ctx->d_stats, 3 * sizeof(unsigned int),
                    cudaMemcpyDeviceToHost);
    cudaMemcpyAsync(ctx->h_relations, ctx->d_relations, relation_bytes,
                    cudaMemcpyDeviceToHost);
    cudaStreamSynchronize(0);
    transfer += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - transfer_start).count();

    if (view) {
        view->primes = ctx->h_primes;
        view->relations = ctx->h_relations;
        view->fb_count = args.fb_count;
        view->candidates = candidates;
        view->emitted = candidates;
        view->smooth = ctx->h_stats[0];
        view->cofactor = ctx->h_stats[1];
        view->overflow = ctx->h_stats[2];
        view->warmup_seconds = warmup;
        view->kernel_seconds = kernel;
        view->transfer_seconds = transfer;
        view->process_seconds = warmup + kernel + transfer;
        *emitted = candidates;
        if (transfer_seconds) *transfer_seconds = transfer;
        if (kernel_seconds) *kernel_seconds = kernel;
        return 0;
    }

    BinaryHeader header{};
    header.magic = MAGIC;
    header.version = 9;
    header.candidates = candidates;
    header.emitted = candidates;
    header.smooth = ctx->h_stats[0];
    header.cofactor = ctx->h_stats[1];
    header.overflow = ctx->h_stats[2];
    header.fb_count = args.fb_count;
    header.relation_count_size = FB_MAX_TERMS;
    header.cols_size = 4u * FB_MAX_TERMS;
    header.exps_size = 4u * FB_MAX_TERMS;
    header.warmup_seconds = warmup;
    header.kernel_seconds = kernel;
    header.process_seconds = warmup + kernel + transfer;

    memcpy(output, &header, sizeof(header));
    memcpy(output + sizeof(header), ctx->primes.data(), factor_bytes);
    memcpy(output + sizeof(header) + factor_bytes, ctx->h_relations, relation_bytes);
    *emitted = candidates;
    if (transfer_seconds) *transfer_seconds = transfer;
    if (kernel_seconds) *kernel_seconds = kernel;
    return 0;
}

int dlp_mp256_collect(void *opaque,
                   const uint64_t *p, const uint64_t *g, const uint64_t *h,
                   uint64_t seed, uint32_t bound, uint32_t candidates,
                   uint8_t *output, size_t output_capacity,
                   uint32_t *emitted, double *transfer_seconds, double *kernel_seconds) {
    return dlp_mp256_collect_impl(opaque, p, g, h, seed, bound, candidates,
                                  output, output_capacity, nullptr, emitted,
                                  transfer_seconds, kernel_seconds);
}

int dlp_mp256_collect_view(void *opaque,
                           const uint64_t *p, const uint64_t *g, const uint64_t *h,
                           uint64_t seed, uint32_t bound, uint32_t candidates,
                           DlpMpView *view, uint32_t *emitted,
                           double *transfer_seconds, double *kernel_seconds) {
    if (!view) return 2;
    return dlp_mp256_collect_impl(opaque, p, g, h, seed, bound, candidates,
                                  nullptr, 0, view, emitted, transfer_seconds, kernel_seconds);
}

}
