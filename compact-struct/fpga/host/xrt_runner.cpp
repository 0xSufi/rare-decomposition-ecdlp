#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_bo.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

#define FB_MAX 64
#define REL_MAX 262144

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

struct Stats {
    uint32_t emitted;
    uint32_t smooth;
    uint32_t cofactor;
    uint32_t overflow;
};

struct Header {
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

static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t pow_mod(uint64_t base, uint64_t exponent, uint64_t modulus) {
    uint64_t result = 1;
    base %= modulus;
    while (exponent) {
        if (exponent & 1) result = (result * base) % modulus;
        base = (base * base) % modulus;
        exponent >>= 1;
    }
    return result;
}

static uint32_t parse_u32(const char *text) {
    return (uint32_t)strtoul(text, nullptr, 10);
}

static uint64_t parse_u64(const char *text) {
    return strtoull(text, nullptr, 10);
}

int main(int argc, char **argv) {
    auto process_start = std::chrono::steady_clock::now();
    std::string xclbin_path, output_path = "fpga_relations.bin";
    std::string device_name = "0";
    std::string kernel_name = "compact_sieve";
    uint64_t p = 2311, g = 3, h = 1, seed = 20261209;
    uint32_t bound = 13, candidates = 4096;

    for (int i = 1; i < argc; ++i) {
        auto value = [&](const char *name) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                return nullptr;
            }
            return argv[++i];
        };
        const char *text;
        if (!strcmp(argv[i], "--xclbin")) { text = value("--xclbin"); xclbin_path = text; }
        else if (!strcmp(argv[i], "--output")) { text = value("--output"); output_path = text; }
        else if (!strcmp(argv[i], "--device")) { text = value("--device"); device_name = text; }
        else if (!strcmp(argv[i], "--kernel")) { text = value("--kernel"); kernel_name = text; }
        else if (!strcmp(argv[i], "--p")) p = parse_u64(value("--p"));
        else if (!strcmp(argv[i], "--g")) g = parse_u64(value("--g"));
        else if (!strcmp(argv[i], "--h")) h = parse_u64(value("--h"));
        else if (!strcmp(argv[i], "--seed")) seed = parse_u64(value("--seed"));
        else if (!strcmp(argv[i], "--bound")) bound = parse_u32(value("--bound"));
        else if (!strcmp(argv[i], "--candidates")) candidates = parse_u32(value("--candidates"));
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (xclbin_path.empty() || p < 3 || bound < 2 || candidates == 0 || candidates > REL_MAX) {
        fprintf(stderr, "--xclbin and positive bounded sizes are required\n");
        return 2;
    }

    std::vector<uint32_t> primes;
    for (uint32_t value = 2; value <= bound && value < (uint32_t)p && primes.size() < FB_MAX; ++value) {
        bool prime = true;
        for (uint32_t d = 2; d * d <= value; ++d) {
            if (value % d == 0) { prime = false; break; }
        }
        if (prime) primes.push_back(value);
    }
    if (primes.empty()) return 2;

    try {
        xrt::device device(device_name);
        auto started = std::chrono::steady_clock::now();
        device.load_xclbin(xclbin_path);
        double load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        auto uuid = device.get_xclbin_uuid();
        xrt::kernel kernel(device, uuid, kernel_name, xrt::kernel::cu_access_mode::exclusive);

        size_t factor_bytes = primes.size() * sizeof(uint32_t);
        size_t relation_bytes = (size_t)candidates * sizeof(Relation);
        size_t stats_bytes = sizeof(Stats);

        std::vector<uint32_t> host_factors(primes);
        std::vector<Relation> host_relations(candidates);
        Stats host_stats{};

        xrt::bo bo_factors(device, factor_bytes, xrt::bo::flags::host_only, 0);
        xrt::bo bo_relations(device, relation_bytes, xrt::bo::flags::host_only, 0);
        xrt::bo bo_stats(device, stats_bytes, xrt::bo::flags::host_only, 0);

        memcpy(bo_factors.map(), host_factors.data(), factor_bytes);
        memset(bo_relations.map(), 0, relation_bytes);
        memset(bo_stats.map(), 0, stats_bytes);
        bo_factors.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        bo_relations.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        bo_stats.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        auto warm = kernel(bo_factors, (uint32_t)primes.size(), 16, p, p - 1, g, h, seed,
                           bo_relations, bo_stats);
        warm.wait();
        started = std::chrono::steady_clock::now();
        auto run = kernel(bo_factors, (uint32_t)primes.size(), candidates, p, p - 1, g, h, seed,
                          bo_relations, bo_stats);
        run.wait();
        double kernel_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();

        bo_stats.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        memcpy(&host_stats, bo_stats.map(), stats_bytes);
        bo_relations.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        host_relations.assign(host_stats.emitted, Relation{});
        memcpy(host_relations.data(), bo_relations.map(), host_stats.emitted * sizeof(Relation));

        Header header{};
        header.magic = 0x444c5031;
        header.version = 1;
        header.candidates = candidates;
        header.emitted = host_stats.emitted;
        header.smooth = host_stats.smooth;
        header.cofactor = host_stats.cofactor;
        header.overflow = host_stats.overflow;
        header.fb_count = (uint32_t)primes.size();
        header.relation_count_size = FB_MAX;
        header.cols_size = sizeof(uint16_t) * FB_MAX;
        header.exps_size = sizeof(int32_t) * FB_MAX;
        header.warmup_seconds = 0.0;
        header.kernel_seconds = kernel_seconds;
        header.process_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - process_start).count();

        std::ofstream out(output_path, std::ios::binary);
        out.write(reinterpret_cast<const char *>(&header), sizeof(header));
        out.write(reinterpret_cast<const char *>(primes.data()), factor_bytes);
        out.write(reinterpret_cast<const char *>(host_relations.data()),
                  host_stats.emitted * sizeof(Relation));
        out.close();

        printf("{\"device\":\"fpga\",\"xclbin\":\"%s\",\"load_seconds\":%.9f,\"kernel_seconds\":%.9f,\"process_seconds\":%.9f,\"candidates\":%u,\"emitted\":%u,\"smooth\":%u,\"cofactor\":%u,\"overflow\":%u}\n",
               xclbin_path.c_str(), load_seconds, kernel_seconds, header.process_seconds,
               candidates, host_stats.emitted, host_stats.smooth, host_stats.cofactor, host_stats.overflow);
        return host_stats.overflow == 0 ? 0 : 1;
    } catch (const std::exception &error) {
        fprintf(stderr, "{\"device\":\"fpga\",\"status\":\"error\",\"message\":\"%s\"}\n",
                error.what());
        return 1;
    }
}
