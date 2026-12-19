#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

namespace {

using boost::multiprecision::cpp_int;

cpp_int from_limbs(const uint64_t *limbs, uint32_t count) {
    cpp_int value = 0;
    for (uint32_t index = count; index-- > 0;) {
        value <<= 64;
        value += limbs[index];
    }
    return value;
}

void to_limbs(cpp_int value, uint32_t count, uint64_t *output) {
    const cpp_int mask = (cpp_int(1) << 64) - 1;
    for (uint32_t index = 0; index < count; ++index) {
        output[index] = static_cast<uint64_t>(value & mask);
        value >>= 64;
    }
}

uint64_t add_u64(uint64_t left, uint64_t right, uint64_t modulus) {
    return left >= modulus - right ? left - (modulus - right) : left + right;
}

uint64_t sub_u64(uint64_t left, uint64_t right, uint64_t modulus) {
    return left >= right ? left - right : modulus - (right - left);
}

uint64_t mul_u64(uint64_t left, uint64_t right, uint64_t modulus) {
    return static_cast<uint64_t>(
        (static_cast<unsigned __int128>(left) * right) % modulus);
}

bool inverse_u64(uint64_t value, uint64_t modulus, uint64_t *output) {
    if (!value) return false;
    uint64_t old_remainder = modulus;
    uint64_t remainder = value;
    uint64_t old_coefficient = 0;
    uint64_t coefficient = 1;
    while (remainder) {
        const uint64_t quotient = old_remainder / remainder;
        const uint64_t next_remainder = old_remainder - quotient * remainder;
        old_remainder = remainder;
        remainder = next_remainder;
        const uint64_t next_coefficient = sub_u64(
            old_coefficient, mul_u64(quotient, coefficient, modulus), modulus);
        old_coefficient = coefficient;
        coefficient = next_coefficient;
    }
    if (old_remainder != 1) return false;
    *output = old_coefficient;
    return true;
}

bool inverse_cpp(const cpp_int &value, const cpp_int &modulus, cpp_int *output) {
    if (!value) return false;
    cpp_int old_remainder = modulus;
    cpp_int remainder = value;
    cpp_int old_coefficient = 0;
    cpp_int coefficient = 1;
    while (remainder) {
        const cpp_int quotient = old_remainder / remainder;
        cpp_int next_remainder = old_remainder - quotient * remainder;
        old_remainder = remainder;
        remainder = next_remainder;
        cpp_int next_coefficient = old_coefficient - quotient * coefficient;
        old_coefficient = coefficient;
        coefficient = next_coefficient;
    }
    if (old_remainder != 1) return false;
    *output = old_coefficient % modulus;
    if (*output < 0) *output += modulus;
    return true;
}

void trim_u64(std::vector<uint64_t> *polynomial) {
    while (polynomial->size() > 1 && !polynomial->back()) polynomial->pop_back();
}

void trim_cpp(std::vector<cpp_int> *polynomial) {
    while (polynomial->size() > 1 && !polynomial->back()) polynomial->pop_back();
}

}  // namespace

extern "C" int compact_csr_matvec(
    const uint32_t *row_ptr, const uint32_t *col_idx, const int32_t *values,
    const uint64_t *rhs_b, const uint64_t *vector, const uint64_t *modulus,
    uint32_t unknowns, uint32_t limbs, size_t row_count, uint64_t *output) {
    if (!row_ptr || !col_idx || !values || !rhs_b || !vector || !modulus || !output ||
        !unknowns || !limbs) return 2;
    try {
        const cpp_int modular = from_limbs(modulus, limbs);
        if (modular <= 1) return 2;
        std::vector<cpp_int> input;
        input.reserve(unknowns);
        for (uint32_t index = 0; index < unknowns; ++index) {
            input.push_back(from_limbs(vector + static_cast<size_t>(index) * limbs, limbs));
        }
        const cpp_int target = input.back();
        for (size_t row = 0; row < row_count; ++row) {
            if (row_ptr[row] > row_ptr[row + 1]) return 3;
            cpp_int total = 0;
            for (uint32_t position = row_ptr[row]; position < row_ptr[row + 1]; ++position) {
                const uint32_t column = col_idx[position];
                if (column >= unknowns) return 3;
                total += static_cast<int64_t>(values[position]) * input[column];
            }
            total -= from_limbs(rhs_b + row * limbs, limbs) * target;
            total %= modular;
            if (total < 0) total += modular;
            to_limbs(total, limbs, output + row * limbs);
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" int compact_csr_matvec_u64(
    const uint32_t *row_ptr, const uint32_t *col_idx, const int32_t *values,
    const uint64_t *rhs_b, const uint64_t *vector, uint64_t modulus,
    uint32_t unknowns, size_t row_count, uint64_t *output) {
    if (!row_ptr || !col_idx || !values || !rhs_b || !vector || !output ||
        !unknowns || modulus <= 1) return 2;
    const unsigned __int128 modular = static_cast<unsigned __int128>(modulus);
    const unsigned __int128 target = static_cast<unsigned __int128>(vector[unknowns - 1]);
    for (size_t row = 0; row < row_count; ++row) {
        if (row_ptr[row] > row_ptr[row + 1]) return 3;
        unsigned __int128 total = 0;
        for (uint32_t position = row_ptr[row]; position < row_ptr[row + 1]; ++position) {
            const uint32_t column = col_idx[position];
            if (column >= unknowns) return 3;
            const int64_t coefficient = static_cast<int64_t>(values[position]);
            const uint64_t magnitude = coefficient < 0 ? -coefficient : coefficient;
            const unsigned __int128 term =
                (static_cast<unsigned __int128>(magnitude) * vector[column]) % modular;
            total = coefficient < 0 ? (total + modular - term) % modular
                                    : (total + term) % modular;
        }
        const unsigned __int128 rhs_term =
            (static_cast<unsigned __int128>(rhs_b[row]) * target) % modular;
        total = (total + modular - rhs_term) % modular;
        output[row] = static_cast<uint64_t>(total);
    }
    return 0;
}

extern "C" int compact_csr_matvec_block(
    const uint32_t *row_ptr, const uint32_t *col_idx, const int32_t *values,
    const uint64_t *rhs_b, const uint64_t *vectors, const uint64_t *modulus,
    uint32_t unknowns, uint32_t limbs, size_t channels, size_t row_count,
    uint64_t *output) {
    if (!row_ptr || !col_idx || !values || !rhs_b || !vectors || !modulus || !output ||
        !unknowns || !limbs || !channels) return 2;
    try {
        const cpp_int modular = from_limbs(modulus, limbs);
        if (modular <= 1) return 2;
        std::vector<cpp_int> input;
        input.reserve(channels * unknowns);
        for (size_t channel = 0; channel < channels; ++channel) {
            for (uint32_t column = 0; column < unknowns; ++column) {
                const size_t index = channel * unknowns + column;
                input.push_back(from_limbs(vectors + index * limbs, limbs));
            }
        }
        std::vector<cpp_int> totals(channels);
        for (size_t row = 0; row < row_count; ++row) {
            if (row_ptr[row] > row_ptr[row + 1]) return 3;
            for (size_t channel = 0; channel < channels; ++channel) totals[channel] = 0;
            for (uint32_t position = row_ptr[row]; position < row_ptr[row + 1]; ++position) {
                const uint32_t column = col_idx[position];
                if (column >= unknowns) return 3;
                const int64_t coefficient = static_cast<int64_t>(values[position]);
                for (size_t channel = 0; channel < channels; ++channel) {
                    totals[channel] += coefficient * input[channel * unknowns + column];
                }
            }
            const cpp_int rhs = from_limbs(rhs_b + row * limbs, limbs);
            for (size_t channel = 0; channel < channels; ++channel) {
                const cpp_int target = input[channel * unknowns + unknowns - 1];
                cpp_int total = (totals[channel] - rhs * target) % modular;
                if (total < 0) total += modular;
                to_limbs(total, limbs, output + (channel * row_count + row) * limbs);
            }
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" int compact_csr_matvec_block_u64(
    const uint32_t *row_ptr, const uint32_t *col_idx, const int32_t *values,
    const uint64_t *rhs_b, const uint64_t *vectors, uint64_t modulus,
    uint32_t unknowns, size_t channels, size_t row_count, size_t rhs_stride,
    uint64_t *output) {
    if (!row_ptr || !col_idx || !values || !rhs_b || !vectors || !output ||
        !unknowns || !channels || !rhs_stride || modulus <= 1) return 2;
    const unsigned __int128 modular = static_cast<unsigned __int128>(modulus);
    std::vector<unsigned __int128> totals(channels);
    for (size_t row = 0; row < row_count; ++row) {
        if (row_ptr[row] > row_ptr[row + 1]) return 3;
        std::fill(totals.begin(), totals.end(), 0);
        for (uint32_t position = row_ptr[row]; position < row_ptr[row + 1]; ++position) {
            const uint32_t column = col_idx[position];
            if (column >= unknowns) return 3;
            const int64_t coefficient = static_cast<int64_t>(values[position]);
            const uint64_t magnitude = coefficient < 0 ? -coefficient : coefficient;
            for (size_t channel = 0; channel < channels; ++channel) {
                const unsigned __int128 term =
                    (static_cast<unsigned __int128>(magnitude) *
                     vectors[channel * unknowns + column]) % modular;
                totals[channel] = coefficient < 0
                    ? (totals[channel] + modular - term) % modular
                    : (totals[channel] + term) % modular;
            }
        }
        const unsigned __int128 rhs = static_cast<unsigned __int128>(rhs_b[row * rhs_stride]);
        for (size_t channel = 0; channel < channels; ++channel) {
            const unsigned __int128 target = static_cast<unsigned __int128>(
                vectors[channel * unknowns + unknowns - 1]);
            const unsigned __int128 rhs_term = (rhs * target) % modular;
            totals[channel] = (totals[channel] + modular - rhs_term) % modular;
            output[channel * row_count + row] = static_cast<uint64_t>(totals[channel]);
        }
    }
    return 0;
}

extern "C" int compact_block_dot_u64(
    const uint64_t *left, const uint64_t *right, uint64_t modulus,
    uint32_t unknowns, size_t channels, uint32_t diagonal, uint64_t *output) {
    if (!left || !right || !output || !unknowns || !channels || modulus <= 1) return 2;
    const unsigned __int128 modular = static_cast<unsigned __int128>(modulus);
    for (size_t row = 0; row < channels; ++row) {
        for (size_t column = 0; column < channels; ++column) {
            if (diagonal && row != column) continue;
            unsigned __int128 total = 0;
            for (uint32_t index = 0; index < unknowns; ++index) {
                const unsigned __int128 product =
                    static_cast<unsigned __int128>(left[row * unknowns + index]) *
                    right[column * unknowns + index];
                total = (total + product % modular) % modular;
            }
            output[diagonal ? row : row * channels + column] =
                static_cast<uint64_t>(total);
        }
    }
    return 0;
}

extern "C" int compact_block_dot(
    const uint64_t *left, const uint64_t *right, const uint64_t *modulus,
    uint32_t unknowns, uint32_t limbs, size_t channels, uint32_t diagonal,
    uint64_t *output) {
    if (!left || !right || !modulus || !output || !unknowns || !limbs || !channels) return 2;
    try {
        const cpp_int modular = from_limbs(modulus, limbs);
        if (modular <= 1) return 2;
        std::vector<cpp_int> left_values;
        std::vector<cpp_int> right_values;
        left_values.reserve(channels * unknowns);
        right_values.reserve(channels * unknowns);
        for (size_t index = 0; index < channels * unknowns; ++index) {
            left_values.push_back(from_limbs(left + index * limbs, limbs));
            right_values.push_back(from_limbs(right + index * limbs, limbs));
        }
        for (size_t row = 0; row < channels; ++row) {
            for (size_t column = 0; column < channels; ++column) {
                if (diagonal && row != column) continue;
                cpp_int total = 0;
                for (uint32_t index = 0; index < unknowns; ++index) {
                    total += left_values[row * unknowns + index] *
                             right_values[column * unknowns + index];
                }
                total %= modular;
                to_limbs(total, limbs,
                         output + (diagonal ? row : row * channels + column) * limbs);
            }
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" int64_t compact_berlekamp_massey_u64(
    const uint64_t *sequence, size_t count, uint64_t modulus, uint64_t *output) {
    if (!sequence || !output || !count || modulus <= 1) return -2;
    try {
        std::vector<uint64_t> connection(count + 1, 0);
        std::vector<uint64_t> previous(count + 1, 0);
        connection[0] = 1;
        previous[0] = 1;
        size_t previous_length = 1;
        size_t degree = 0;
        size_t shift = 1;
        uint64_t discrepancy_base = 1;
        for (size_t index = 0; index < count; ++index) {
            uint64_t discrepancy = sequence[index] % modulus;
            for (size_t position = 1; position <= degree; ++position) {
                discrepancy = add_u64(discrepancy,
                    mul_u64(connection[position], sequence[index - position], modulus), modulus);
            }
            if (!discrepancy) {
                ++shift;
                continue;
            }
            uint64_t inverse = 0;
            if (!inverse_u64(discrepancy_base, modulus, &inverse)) return -3;
            const uint64_t scale = mul_u64(discrepancy, inverse, modulus);
            if (2 * degree <= index) {
                const std::vector<uint64_t> saved = connection;
                for (size_t position = 0; position < previous_length; ++position) {
                    if (position + shift > count) return -2;
                    connection[position + shift] = sub_u64(connection[position + shift],
                        mul_u64(scale, previous[position], modulus), modulus);
                }
                const size_t old_degree = degree;
                degree = index + 1 - degree;
                previous = saved;
                previous_length = old_degree + 1;
                discrepancy_base = discrepancy;
                shift = 1;
            } else {
                for (size_t position = 0; position < previous_length; ++position) {
                    if (position + shift > count) return -2;
                    connection[position + shift] = sub_u64(connection[position + shift],
                        mul_u64(scale, previous[position], modulus), modulus);
                }
                ++shift;
            }
        }
        for (size_t index = 0; index <= degree; ++index) output[index] = connection[index];
        return static_cast<int64_t>(degree + 1);
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t compact_berlekamp_massey(
    const uint64_t *sequence, size_t count, const uint64_t *modulus,
    uint32_t limbs, uint64_t *output) {
    if (!sequence || !modulus || !output || !count || !limbs) return -2;
    try {
        const cpp_int modular = from_limbs(modulus, limbs);
        if (modular <= 1) return -2;
        std::vector<cpp_int> connection(count + 1);
        std::vector<cpp_int> previous(count + 1);
        connection[0] = 1;
        previous[0] = 1;
        size_t previous_length = 1;
        size_t degree = 0;
        size_t shift = 1;
        cpp_int discrepancy_base = 1;
        for (size_t index = 0; index < count; ++index) {
            cpp_int discrepancy = from_limbs(sequence + index * limbs, limbs) % modular;
            for (size_t position = 1; position <= degree; ++position) {
                discrepancy = (discrepancy + connection[position] *
                    from_limbs(sequence + (index - position) * limbs, limbs)) % modular;
            }
            if (!discrepancy) {
                ++shift;
                continue;
            }
            cpp_int inverse = 0;
            if (!inverse_cpp(discrepancy_base, modular, &inverse)) return -3;
            const cpp_int scale = discrepancy * inverse % modular;
            if (2 * degree <= index) {
                const std::vector<cpp_int> saved = connection;
                for (size_t position = 0; position < previous_length; ++position) {
                    if (position + shift > count) return -2;
                    connection[position + shift] = (connection[position + shift] -
                        scale * previous[position]) % modular;
                    if (connection[position + shift] < 0) connection[position + shift] += modular;
                }
                const size_t old_degree = degree;
                degree = index + 1 - degree;
                previous = saved;
                previous_length = old_degree + 1;
                discrepancy_base = discrepancy;
                shift = 1;
            } else {
                for (size_t position = 0; position < previous_length; ++position) {
                    if (position + shift > count) return -2;
                    connection[position + shift] = (connection[position + shift] -
                        scale * previous[position]) % modular;
                    if (connection[position + shift] < 0) connection[position + shift] += modular;
                }
                ++shift;
            }
        }
        for (size_t index = 0; index <= degree; ++index) {
            to_limbs(connection[index], limbs, output + index * limbs);
        }
        return static_cast<int64_t>(degree + 1);
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t compact_polynomial_lcm_u64(
    const uint64_t *first, size_t first_count, const uint64_t *second,
    size_t second_count, uint64_t modulus, uint64_t *output) {
    if (!first || !second || !output || !first_count || !second_count || modulus <= 1) return -2;
    try {
        std::vector<uint64_t> left(first, first + first_count);
        std::vector<uint64_t> right(second, second + second_count);
        const std::vector<uint64_t> original_left = left;
        const std::vector<uint64_t> original_right = right;
        trim_u64(&left);
        trim_u64(&right);
        while (!(right.size() == 1 && !right[0])) {
            if (right.empty()) return -2;
            uint64_t inverse = 0;
            if (!inverse_u64(right.back(), modulus, &inverse)) return -3;
            std::vector<uint64_t> remainder = left;
            while (remainder.size() >= right.size() &&
                   !(remainder.size() == 1 && !remainder[0])) {
                const uint64_t scale = mul_u64(remainder.back(), inverse, modulus);
                const size_t shift = remainder.size() - right.size();
                for (size_t index = 0; index < right.size(); ++index) {
                    remainder[shift + index] = sub_u64(remainder[shift + index],
                        mul_u64(scale, right[index], modulus), modulus);
                }
                trim_u64(&remainder);
            }
            left = right;
            right = remainder;
            trim_u64(&left);
            trim_u64(&right);
        }
        if (left.size() == 1 && !left[0]) {
            left[0] = 1;
        } else {
            uint64_t inverse = 0;
            if (!inverse_u64(left.back(), modulus, &inverse)) return -3;
            for (size_t index = 0; index < left.size(); ++index) {
                left[index] = mul_u64(left[index], inverse, modulus);
            }
        }
        std::vector<uint64_t> product(first_count + second_count - 1, 0);
        for (size_t i = 0; i < original_left.size(); ++i) {
            for (size_t j = 0; j < original_right.size(); ++j) {
                product[i + j] = add_u64(product[i + j],
                    mul_u64(original_left[i], original_right[j], modulus), modulus);
            }
        }
        trim_u64(&product);
        if (product.size() == 1 && !product[0]) {
            if (left.size() > 1) return 0;
            output[0] = 0;
            return 1;
        }
        std::vector<uint64_t> remainder = product;
        std::vector<uint64_t> quotient(product.size() - left.size() + 1, 0);
        while (remainder.size() >= left.size() &&
               !(remainder.size() == 1 && !remainder[0])) {
            uint64_t inverse = 0;
            if (!inverse_u64(left.back(), modulus, &inverse)) return -3;
            const uint64_t scale = mul_u64(remainder.back(), inverse, modulus);
            const size_t shift = remainder.size() - left.size();
            quotient[shift] = scale;
            for (size_t index = 0; index < left.size(); ++index) {
                remainder[shift + index] = sub_u64(remainder[shift + index],
                    mul_u64(scale, left[index], modulus), modulus);
            }
            trim_u64(&remainder);
        }
        if (!(remainder.size() == 1 && !remainder[0])) return -4;
        trim_u64(&quotient);
        for (size_t index = 0; index < quotient.size(); ++index) output[index] = quotient[index];
        return static_cast<int64_t>(quotient.size());
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t compact_polynomial_lcm(
    const uint64_t *first, size_t first_count, const uint64_t *second,
    size_t second_count, const uint64_t *modulus, uint32_t limbs, uint64_t *output) {
    if (!first || !second || !modulus || !output ||
        !first_count || !second_count || !limbs) return -2;
    try {
        const cpp_int modular = from_limbs(modulus, limbs);
        if (modular <= 1) return -2;
        std::vector<cpp_int> left;
        std::vector<cpp_int> right;
        left.reserve(first_count);
        right.reserve(second_count);
        for (size_t index = 0; index < first_count; ++index) {
            left.push_back(from_limbs(first + index * limbs, limbs));
        }
        for (size_t index = 0; index < second_count; ++index) {
            right.push_back(from_limbs(second + index * limbs, limbs));
        }
        const std::vector<cpp_int> original_left = left;
        const std::vector<cpp_int> original_right = right;
        trim_cpp(&left);
        trim_cpp(&right);
        while (!(right.size() == 1 && !right[0])) {
            if (right.empty()) return -2;
            cpp_int inverse = 0;
            if (!inverse_cpp(right.back(), modular, &inverse)) return -3;
            std::vector<cpp_int> remainder = left;
            while (remainder.size() >= right.size() &&
                   !(remainder.size() == 1 && !remainder[0])) {
                const cpp_int scale = remainder.back() * inverse % modular;
                const size_t shift = remainder.size() - right.size();
                for (size_t index = 0; index < right.size(); ++index) {
                    remainder[shift + index] = (remainder[shift + index] -
                        scale * right[index]) % modular;
                    if (remainder[shift + index] < 0) remainder[shift + index] += modular;
                }
                trim_cpp(&remainder);
            }
            left = right;
            right = remainder;
            trim_cpp(&left);
            trim_cpp(&right);
        }
        if (left.size() == 1 && !left[0]) {
            left[0] = 1;
        } else {
            cpp_int inverse = 0;
            if (!inverse_cpp(left.back(), modular, &inverse)) return -3;
            for (size_t index = 0; index < left.size(); ++index) {
                left[index] = left[index] * inverse % modular;
            }
        }
        std::vector<cpp_int> product(first_count + second_count - 1);
        for (size_t i = 0; i < original_left.size(); ++i) {
            for (size_t j = 0; j < original_right.size(); ++j) {
                product[i + j] = (product[i + j] +
                    original_left[i] * original_right[j]) % modular;
            }
        }
        trim_cpp(&product);
        if (product.size() == 1 && !product[0]) {
            if (left.size() > 1) return 0;
            for (uint32_t index = 0; index < limbs; ++index) output[index] = 0;
            return 1;
        }
        std::vector<cpp_int> remainder = product;
        std::vector<cpp_int> quotient(product.size() - left.size() + 1);
        while (remainder.size() >= left.size() &&
               !(remainder.size() == 1 && !remainder[0])) {
            cpp_int inverse = 0;
            if (!inverse_cpp(left.back(), modular, &inverse)) return -3;
            const cpp_int scale = remainder.back() * inverse % modular;
            const size_t shift = remainder.size() - left.size();
            quotient[shift] = scale;
            for (size_t index = 0; index < left.size(); ++index) {
                remainder[shift + index] = (remainder[shift + index] -
                    scale * left[index]) % modular;
                if (remainder[shift + index] < 0) remainder[shift + index] += modular;
            }
            trim_cpp(&remainder);
        }
        if (!(remainder.size() == 1 && !remainder[0])) return -4;
        trim_cpp(&quotient);
        for (size_t index = 0; index < quotient.size(); ++index) {
            to_limbs(quotient[index], limbs, output + index * limbs);
        }
        return static_cast<int64_t>(quotient.size());
    } catch (...) {
        return -1;
    }
}

extern "C" int compact_block_reconstruct_u64(
    const uint32_t *row_ptr, const uint32_t *col_idx, const int32_t *values,
    const uint64_t *rhs_b, const uint64_t *right_sides, const uint64_t *connection,
    size_t connection_count, uint64_t modulus, uint32_t unknowns, size_t channels,
    size_t row_count, size_t rhs_stride, uint64_t *output) {
    if (!row_ptr || !col_idx || !values || !rhs_b || !right_sides || !connection ||
        !output || connection_count < 2 || !unknowns || !channels || modulus <= 1) return 2;
    try {
        const size_t degree = connection_count - 1;
        uint64_t inverse = 0;
        if (!inverse_u64(connection[degree], modulus, &inverse)) return 3;
        std::vector<uint64_t> current(right_sides, right_sides + channels * unknowns);
        std::vector<uint64_t> next(channels * unknowns);
        std::vector<uint64_t> solutions(channels * unknowns, 0);
        for (size_t position = 1; position <= degree; ++position) {
            const uint64_t scale = mul_u64(inverse, connection[degree - position], modulus);
            for (size_t index = 0; index < channels * unknowns; ++index) {
                solutions[index] = sub_u64(solutions[index],
                    mul_u64(scale, current[index], modulus), modulus);
            }
            if (position < degree) {
                const int result = compact_csr_matvec_block_u64(
                    row_ptr, col_idx, values, rhs_b, current.data(), modulus,
                    unknowns, channels, row_count, rhs_stride, next.data());
                if (result) return result;
                current.swap(next);
            }
        }
        std::copy(solutions.begin(), solutions.end(), output);
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" int compact_block_reconstruct(
    const uint32_t *row_ptr, const uint32_t *col_idx, const int32_t *values,
    const uint64_t *rhs_b, const uint64_t *right_sides, const uint64_t *connection,
    size_t connection_count, const uint64_t *modulus, uint32_t unknowns,
    uint32_t limbs, size_t channels, size_t row_count, uint64_t *output) {
    if (!row_ptr || !col_idx || !values || !rhs_b || !right_sides || !connection ||
        !modulus || !output || connection_count < 2 || !unknowns || !limbs || !channels) return 2;
    try {
        const cpp_int modular = from_limbs(modulus, limbs);
        if (modular <= 1) return 2;
        const size_t degree = connection_count - 1;
        cpp_int inverse = 0;
        if (!inverse_cpp(from_limbs(connection + degree * limbs, limbs),
                         modular, &inverse)) return 3;
        std::vector<cpp_int> current;
        current.reserve(channels * unknowns);
        for (size_t index = 0; index < channels * unknowns; ++index) {
            current.push_back(from_limbs(right_sides + index * limbs, limbs));
        }
        std::vector<cpp_int> next(channels * unknowns);
        std::vector<cpp_int> solutions(channels * unknowns);
        for (size_t position = 1; position <= degree; ++position) {
            const cpp_int scale = inverse *
                from_limbs(connection + (degree - position) * limbs, limbs) % modular;
            for (size_t index = 0; index < channels * unknowns; ++index) {
                solutions[index] = (solutions[index] - scale * current[index]) % modular;
                if (solutions[index] < 0) solutions[index] += modular;
            }
            if (position < degree) {
                std::vector<uint64_t> current_limbs(channels * unknowns * limbs);
                std::vector<uint64_t> next_limbs(channels * unknowns * limbs);
                for (size_t index = 0; index < channels * unknowns; ++index) {
                    to_limbs(current[index], limbs, current_limbs.data() + index * limbs);
                }
                const int result = compact_csr_matvec_block(
                    row_ptr, col_idx, values, rhs_b, current_limbs.data(), modulus,
                    unknowns, limbs, channels, row_count, next_limbs.data());
                if (result) return result;
                for (size_t index = 0; index < channels * unknowns; ++index) {
                    next[index] = from_limbs(next_limbs.data() + index * limbs, limbs);
                }
                current.swap(next);
            }
        }
        for (size_t index = 0; index < channels * unknowns; ++index) {
            to_limbs(solutions[index], limbs, output + index * limbs);
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

extern "C" int compact_csr_block_step_u64(
    const uint32_t *row_ptr, const uint32_t *col_idx, const int32_t *values,
    const uint64_t *rhs_b, const uint64_t *projections, const uint64_t *vectors,
    uint64_t modulus, uint32_t unknowns, size_t channels, size_t row_count,
    size_t rhs_stride, uint32_t diagonal, uint64_t *dot_output,
    uint64_t *advanced_output) {
    const int dot_result = compact_block_dot_u64(
        projections, vectors, modulus, unknowns, channels, diagonal, dot_output);
    if (dot_result) return dot_result;
    return compact_csr_matvec_block_u64(
        row_ptr, col_idx, values, rhs_b, vectors, modulus, unknowns, channels,
        row_count, rhs_stride, advanced_output);
}

extern "C" int64_t compact_dense_rref_u64(
    const uint64_t *values, const uint64_t *right_side, size_t row_count,
    uint32_t columns, uint64_t modulus, uint64_t *output_values,
    uint64_t *output_right_side, uint32_t *pivots) {
    if (!values || !right_side || !output_values || !output_right_side || !pivots ||
        !row_count || !columns || modulus <= 1) return -2;
    try {
        std::vector<uint64_t> matrix(values, values + row_count * columns);
        std::vector<uint64_t> rhs(right_side, right_side + row_count);
        size_t pivot_count = 0;
        for (uint32_t column = 0; column < columns; ++column) {
            size_t pivot = pivot_count;
            while (pivot < row_count && !matrix[pivot * columns + column]) ++pivot;
            if (pivot == row_count) continue;
            if (pivot != pivot_count) {
                for (uint32_t index = 0; index < columns; ++index) {
                    std::swap(matrix[pivot * columns + index],
                              matrix[pivot_count * columns + index]);
                }
                std::swap(rhs[pivot], rhs[pivot_count]);
            }
            uint64_t inverse = 0;
            if (!inverse_u64(matrix[pivot_count * columns + column],
                             modulus, &inverse)) return -3;
            for (uint32_t index = 0; index < columns; ++index) {
                matrix[pivot_count * columns + index] = mul_u64(
                    matrix[pivot_count * columns + index], inverse, modulus);
            }
            rhs[pivot_count] = mul_u64(rhs[pivot_count], inverse, modulus);
            for (size_t row = 0; row < row_count; ++row) {
                if (row == pivot_count) continue;
                const uint64_t factor = matrix[row * columns + column];
                if (!factor) continue;
                for (uint32_t index = 0; index < columns; ++index) {
                    matrix[row * columns + index] = sub_u64(matrix[row * columns + index],
                        mul_u64(factor, matrix[pivot_count * columns + index], modulus),
                        modulus);
                }
                rhs[row] = sub_u64(rhs[row],
                    mul_u64(factor, rhs[pivot_count], modulus), modulus);
            }
            pivots[pivot_count] = column;
            ++pivot_count;
        }
        for (size_t row = 0; row < row_count; ++row) {
            bool nonzero = false;
            for (uint32_t column = 0; column < columns; ++column) {
                if (matrix[row * columns + column]) {
                    nonzero = true;
                    break;
                }
            }
            if (!nonzero && rhs[row]) return -4;
        }
        std::copy(matrix.begin(), matrix.end(), output_values);
        std::copy(rhs.begin(), rhs.end(), output_right_side);
        return static_cast<int64_t>(pivot_count);
    } catch (...) {
        return -1;
    }
}

extern "C" int64_t compact_dense_rref(
    const uint64_t *values, const uint64_t *right_side, size_t row_count,
    uint32_t columns, const uint64_t *modulus, uint32_t limbs,
    uint64_t *output_values, uint64_t *output_right_side, uint32_t *pivots) {
    if (!values || !right_side || !modulus || !output_values || !output_right_side ||
        !pivots || !row_count || !columns || !limbs) return -2;
    try {
        const cpp_int modular = from_limbs(modulus, limbs);
        if (modular <= 1) return -2;
        std::vector<cpp_int> matrix;
        matrix.reserve(row_count * columns);
        for (size_t index = 0; index < row_count * columns; ++index) {
            matrix.push_back(from_limbs(values + index * limbs, limbs));
        }
        std::vector<cpp_int> rhs;
        rhs.reserve(row_count);
        for (size_t row = 0; row < row_count; ++row) {
            rhs.push_back(from_limbs(right_side + row * limbs, limbs));
        }
        size_t pivot_count = 0;
        for (uint32_t column = 0; column < columns; ++column) {
            size_t pivot = pivot_count;
            while (pivot < row_count && !matrix[pivot * columns + column]) ++pivot;
            if (pivot == row_count) continue;
            if (pivot != pivot_count) {
                for (uint32_t index = 0; index < columns; ++index) {
                    std::swap(matrix[pivot * columns + index],
                              matrix[pivot_count * columns + index]);
                }
                std::swap(rhs[pivot], rhs[pivot_count]);
            }
            cpp_int inverse = 0;
            if (!inverse_cpp(matrix[pivot_count * columns + column],
                             modular, &inverse)) return -3;
            for (uint32_t index = 0; index < columns; ++index) {
                matrix[pivot_count * columns + index] =
                    matrix[pivot_count * columns + index] * inverse % modular;
            }
            rhs[pivot_count] = rhs[pivot_count] * inverse % modular;
            for (size_t row = 0; row < row_count; ++row) {
                if (row == pivot_count) continue;
                const cpp_int factor = matrix[row * columns + column];
                if (!factor) continue;
                for (uint32_t index = 0; index < columns; ++index) {
                    matrix[row * columns + index] = (matrix[row * columns + index] -
                        factor * matrix[pivot_count * columns + index]) % modular;
                    if (matrix[row * columns + index] < 0) {
                        matrix[row * columns + index] += modular;
                    }
                }
                rhs[row] = (rhs[row] - factor * rhs[pivot_count]) % modular;
                if (rhs[row] < 0) rhs[row] += modular;
            }
            pivots[pivot_count] = column;
            ++pivot_count;
        }
        for (size_t row = 0; row < row_count; ++row) {
            bool nonzero = false;
            for (uint32_t column = 0; column < columns; ++column) {
                if (matrix[row * columns + column]) {
                    nonzero = true;
                    break;
                }
            }
            if (!nonzero && rhs[row]) return -4;
        }
        for (size_t index = 0; index < row_count * columns; ++index) {
            to_limbs(matrix[index], limbs, output_values + index * limbs);
        }
        for (size_t row = 0; row < row_count; ++row) {
            to_limbs(rhs[row], limbs, output_right_side + row * limbs);
        }
        return static_cast<int64_t>(pivot_count);
    } catch (...) {
        return -1;
    }
}
