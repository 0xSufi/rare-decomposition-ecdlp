#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct Layout {
    uint32_t limbs;
    uint32_t scalar_bytes;
    size_t count_offset;
    size_t cols_offset;
    size_t exps_offset;
    size_t stride;
    bool narrow_columns;
};

bool layout_for_version(uint32_t version, Layout *out) {
    if (version == 1) {
        *out = {1, 4, 16, 20, 148, 404, true};
        return true;
    }
    if (version == 2) {
        *out = {1, 8, 32, 36, 292, 548, false};
        return true;
    }
    if (version < 3 || version > 10) return false;
    uint32_t limbs = 4u << (version - 3);
    size_t count = 4ull * limbs * sizeof(uint64_t);
    *out = {limbs, 8, count, count + 4, count + 4 + 64 * sizeof(uint32_t),
            32ull * limbs + 516, false};
    return true;
}

uint32_t read_u32(const uint8_t *ptr) {
    uint32_t value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

uint64_t read_uint(const uint8_t *ptr, uint32_t bytes) {
    if (bytes == 2) {
        uint16_t value;
        std::memcpy(&value, ptr, sizeof(value));
        return value;
    }
    if (bytes == 4) return read_u32(ptr);
    uint64_t value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

uint64_t hash_bytes(const std::string &key) {
    uint64_t hash = 1469598103934665603ULL;
    for (unsigned char byte : key) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

std::vector<uint64_t> div_small(std::vector<uint64_t> value, uint32_t divisor) {
    unsigned __int128 remainder = 0;
    for (size_t index = value.size(); index-- > 0;) {
        unsigned __int128 current = (remainder << 64) | value[index];
        value[index] = static_cast<uint64_t>(current / divisor);
        remainder = current % divisor;
    }
    return value;
}

struct Arena {
    explicit Arena(uint32_t version, uint32_t max_columns)
        : max_columns(max_columns), keys(1024), indices(1024), occupied(1024) {
        if (!layout_for_version(version, &layout)) throw 2;
    }

    Layout layout{};
    uint32_t max_columns;
    bool initialized = false;
    std::vector<uint64_t> initial_factor_base;
    std::vector<std::vector<uint64_t>> columns;
    std::unordered_set<std::string> seen;
    std::vector<std::string> keys;
    std::vector<uint32_t> indices;
    std::vector<uint8_t> occupied;
    std::vector<uint64_t> flat_columns;
    std::vector<uint32_t> row_ptr{0};
    std::vector<uint32_t> col_idx;
    std::vector<int32_t> values;
    std::vector<uint64_t> rhs_a;
    std::vector<uint64_t> rhs_b;
    uint64_t probes = 0;
    uint64_t hits = 0;
    uint64_t new_columns = 0;
    uint64_t discarded = 0;
    uint64_t false_relations = 0;
    uint64_t duplicates = 0;
    uint64_t smooth = 0;

    uint32_t lookup(const std::string &key) const {
        size_t mask = occupied.size() - 1;
        size_t position = hash_bytes(key) & mask;
        while (occupied[position]) {
            if (keys[position] == key) return indices[position];
            position = (position + 1) & mask;
        }
        return UINT32_MAX;
    }

    void rehash() {
        std::vector<std::string> old_keys = std::move(keys);
        std::vector<uint32_t> old_indices = std::move(indices);
        std::vector<uint8_t> old_occupied = std::move(occupied);
        size_t new_size = old_occupied.size() * 2;
        keys.assign(new_size, std::string());
        indices.assign(new_size, 0);
        occupied.assign(new_size, 0);
        size_t mask = new_size - 1;
        for (size_t index = 0; index < old_occupied.size(); ++index) {
            if (!old_occupied[index]) continue;
            size_t position = hash_bytes(old_keys[index]) & mask;
            while (occupied[position]) position = (position + 1) & mask;
            keys[position] = std::move(old_keys[index]);
            indices[position] = old_indices[index];
            occupied[position] = 1;
        }
    }

    void insert(uint32_t column, const std::string &key) {
        if (columns.size() * 10 >= occupied.size() * 7) rehash();
        size_t mask = occupied.size() - 1;
        size_t position = hash_bytes(key) & mask;
        while (occupied[position]) position = (position + 1) & mask;
        keys[position] = key;
        indices[position] = column;
        occupied[position] = 1;
    }

    bool initialize(const uint32_t *factor_base, uint32_t count) {
        if (initialized) {
            if (count != initial_factor_base.size()) return false;
            for (uint32_t index = 0; index < count; ++index) {
                if (initial_factor_base[index] != factor_base[index]) return false;
            }
            return true;
        }
        if (count > max_columns) return false;
        initial_factor_base.assign(factor_base, factor_base + count);
        columns.reserve(max_columns);
        for (uint32_t index = 0; index < count; ++index) {
            columns.emplace_back(layout.limbs, 0);
            columns.back()[0] = factor_base[index];
        }
        initialized = true;
        return true;
    }

    bool accept(const uint8_t *record) {
        std::string raw(reinterpret_cast<const char *>(record), layout.stride);
        if (!seen.insert(raw).second) {
            ++duplicates;
            return true;
        }
        uint32_t count = read_u32(record + layout.count_offset);
        if (count > 64) {
            ++false_relations;
            return true;
        }
        std::vector<uint64_t> value(layout.limbs, 0), cofactor(layout.limbs, 0);
        std::vector<uint64_t> a(layout.limbs, 0), b(layout.limbs, 0);
        for (uint32_t limb = 0; limb < layout.limbs; ++limb) {
            size_t offset = static_cast<size_t>(limb) * layout.scalar_bytes;
            value[limb] = read_uint(record + offset, layout.scalar_bytes);
            cofactor[limb] = read_uint(record + layout.scalar_bytes * layout.limbs + offset,
                                       layout.scalar_bytes);
            a[limb] = read_uint(record + 2 * layout.scalar_bytes * layout.limbs + offset,
                                layout.scalar_bytes);
            b[limb] = read_uint(record + 3 * layout.scalar_bytes * layout.limbs + offset,
                                layout.scalar_bytes);
        }
        std::map<uint32_t, int32_t> coefficients;
        std::vector<uint64_t> residual = value;
        for (uint32_t term = 0; term < count; ++term) {
            uint32_t column = layout.narrow_columns
                ? static_cast<uint32_t>(read_uint(record + layout.cols_offset + 2 * term, 2))
                : read_u32(record + layout.cols_offset + 4 * term);
            int32_t exponent;
            std::memcpy(&exponent, record + layout.exps_offset + 4 * term, sizeof(exponent));
            if (column >= initial_factor_base.size() || exponent <= 0 ||
                initial_factor_base[column] == 0) {
                ++false_relations;
                return true;
            }
            coefficients[column] += exponent;
            for (int32_t iteration = 0; iteration < exponent; ++iteration) {
                residual = div_small(residual, initial_factor_base[column]);
            }
        }
        if (residual != cofactor) {
            ++false_relations;
            return true;
        }
        if (cofactor != std::vector<uint64_t>(layout.limbs, 0) &&
            !(cofactor[0] == 1 && std::all_of(cofactor.begin() + 1, cofactor.end(),
                                               [](uint64_t limb) { return limb == 0; }))) {
            ++probes;
            std::string key(reinterpret_cast<const char *>(cofactor.data()),
                            cofactor.size() * sizeof(uint64_t));
            uint32_t column = lookup(key);
            if (column == UINT32_MAX) {
                if (columns.size() >= max_columns) {
                    ++discarded;
                    return true;
                }
                column = columns.size();
                columns.push_back(cofactor);
                insert(column, key);
                ++new_columns;
            } else {
                ++hits;
            }
            coefficients[column] += 1;
        } else {
            ++smooth;
        }
        for (const auto &entry : coefficients) {
            col_idx.push_back(entry.first);
            values.push_back(entry.second);
        }
        rhs_a.insert(rhs_a.end(), a.begin(), a.end());
        rhs_b.insert(rhs_b.end(), b.begin(), b.end());
        row_ptr.push_back(col_idx.size());
        return true;
    }

    void finish_batch() {
        flat_columns.clear();
        flat_columns.reserve(columns.size() * layout.limbs);
        for (const auto &column : columns) {
            flat_columns.insert(flat_columns.end(), column.begin(), column.end());
        }
    }
};

}  // namespace

struct CompactArenaView {
    const uint64_t *columns;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    const int32_t *values;
    const uint64_t *rhs_a;
    const uint64_t *rhs_b;
    size_t column_count;
    size_t row_count;
    size_t nnz;
    uint32_t limbs;
    uint32_t factor_base_count;
    uint64_t probes;
    uint64_t hits;
    uint64_t new_columns;
    uint64_t discarded;
    uint64_t false_relations;
    uint64_t duplicates;
    uint64_t smooth;
};

extern "C" {

void *compact_arena_create(uint32_t version, uint32_t max_columns) {
    if (max_columns == 0) return nullptr;
    try {
        return new Arena(version, max_columns);
    } catch (...) {
        return nullptr;
    }
}

void compact_arena_destroy(void *opaque) {
    delete static_cast<Arena *>(opaque);
}

int compact_arena_add(void *opaque, const uint8_t *records, size_t record_count,
                      const uint32_t *factor_base, uint32_t factor_base_count) {
    Arena *arena = static_cast<Arena *>(opaque);
    if (!arena || (!records && record_count) ||
        (!factor_base && factor_base_count)) return 2;
    try {
        if (!arena->initialize(factor_base, factor_base_count)) return 3;
        for (size_t index = 0; index < record_count; ++index) {
            arena->accept(records + index * arena->layout.stride);
        }
        arena->finish_batch();
        return 0;
    } catch (...) {
        return 1;
    }
}

int compact_arena_view(void *opaque, CompactArenaView *view) {
    Arena *arena = static_cast<Arena *>(opaque);
    if (!arena || !view || !arena->initialized) return 2;
    view->columns = arena->flat_columns.data();
    view->row_ptr = arena->row_ptr.data();
    view->col_idx = arena->col_idx.data();
    view->values = arena->values.data();
    view->rhs_a = arena->rhs_a.data();
    view->rhs_b = arena->rhs_b.data();
    view->column_count = arena->columns.size();
    view->row_count = arena->row_ptr.size() - 1;
    view->nnz = arena->col_idx.size();
    view->limbs = arena->layout.limbs;
    view->factor_base_count = arena->initial_factor_base.size();
    view->probes = arena->probes;
    view->hits = arena->hits;
    view->new_columns = arena->new_columns;
    view->discarded = arena->discarded;
    view->false_relations = arena->false_relations;
    view->duplicates = arena->duplicates;
    view->smooth = arena->smooth;
    return 0;
}

}
