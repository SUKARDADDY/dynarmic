/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <bit>
#include <cstddef>

#include "dynarmic/common/crypto/qarma.h"

#if defined(__x86_64__) && defined(__GNUC__)
#    include <tmmintrin.h>
#    define DYNARMIC_QARMA_SSSE3
#endif

namespace Dynarmic::Common::Crypto {

namespace {

// QARMA-64 cells are numbered from the most significant nibble.
constexpr size_t cell_count = 16;
constexpr std::array<unsigned, cell_count> shuffle{0, 11, 6, 13, 10, 1, 12, 7, 5, 14, 3, 8, 15, 4, 9, 2};
constexpr std::array<unsigned, cell_count> inverse_shuffle{0, 5, 15, 10, 13, 8, 2, 7, 11, 14, 4, 1, 6, 3, 9, 12};
constexpr std::array<unsigned, cell_count> tweak_shuffle{6, 5, 14, 15, 0, 1, 2, 3, 7, 12, 13, 4, 8, 9, 10, 11};
constexpr std::array<u64, 5> round_constants{
    0x0000000000000000, 0x13198a2e03707344, 0xa4093822299f31d0,
    0x082efa98ec4e6c89, 0x452821e638d01377,
};
constexpr u64 alpha = 0xc0ac29b7c97c50dd;

// Packed S-box 2 and its inverse. Each substitution uses a register shift
// instead of indexing memory with a cell from the keyed state.
constexpr u64 sbox = 0xa12d5473e90cf86b;
constexpr u64 inverse_sbox = 0x37c40f6291ba8de5;

unsigned Cell(u64 value, size_t index) {
    return static_cast<unsigned>((value >> (4 * (cell_count - 1 - index))) & 0xf);
}

u64 Permute(u64 value, const std::array<unsigned, cell_count>& positions) {
    u64 result = 0;
    for (const auto position : positions) {
        result = (result << 4) | Cell(value, position);
    }
    return result;
}

u64 Substitute(u64 value, u64 table) {
    u64 result = 0;
    for (size_t i = 0; i < cell_count; ++i) {
        const auto substitution = (table >> (4 * Cell(value, i))) & 0xf;
        result = (result << 4) | substitution;
    }
    return result;
}

u64 MixColumns(u64 state) {
    // Each row occupies 16 bits. Opposite rows contribute a rotation of
    // two bits within each cell, and the adjacent rows contribute one.
    constexpr u64 lower_three_bits = 0x7777777777777777;
    constexpr u64 upper_bit = 0x8888888888888888;
    constexpr u64 lower_two_bits = 0x3333333333333333;
    constexpr u64 upper_two_bits = 0xcccccccccccccccc;
    const u64 rotate_one = ((state & lower_three_bits) << 1) | ((state & upper_bit) >> 3);
    const u64 rotate_two = ((state & lower_two_bits) << 2) | ((state & upper_two_bits) >> 2);
    return std::rotl(rotate_one, 16) ^ std::rotr(rotate_one, 16) ^ std::rotl(rotate_two, 32);
}

u64 NextTweak(u64 tweak) {
    const u64 shuffled = Permute(tweak, tweak_shuffle);
    // The tweak LFSR advances only cells 0, 1, 3, 4, 8, 11 and 13.
    constexpr u64 lfsr_cells = 0xff0ff000f00f0f00;
    const u64 advanced = ((shuffled & 0xeeeeeeeeeeeeeeee) >> 1)
                       | (((shuffled ^ (shuffled >> 1)) & 0x1111111111111111) << 3);
    return (shuffled & ~lfsr_cells) | (advanced & lfsr_cells);
}

}  // namespace

u64 Qarma5(u64 data, u64 modifier, u64 key_high, u64 key_low) {
    const u64 reflected_key = std::rotr(key_high, 1) ^ (key_high >> 63);
    std::array<u64, round_constants.size() + 1> tweaks{};
    tweaks[0] = modifier;
    u64 state = data ^ key_high;

    for (size_t round = 0; round < round_constants.size(); ++round) {
        state ^= key_low ^ tweaks[round] ^ round_constants[round];
        if (round != 0) {
            state = MixColumns(Permute(state, shuffle));
        }
        state = Substitute(state, sbox);
        tweaks[round + 1] = NextTweak(tweaks[round]);
    }

    state ^= reflected_key ^ tweaks.back();
    state = Substitute(MixColumns(Permute(state, shuffle)), sbox);
    state = Permute(MixColumns(Permute(state, shuffle)) ^ key_low, inverse_shuffle);
    state = Permute(MixColumns(Substitute(state, inverse_sbox)), inverse_shuffle);
    state ^= key_high ^ tweaks.back();

    for (size_t remaining = round_constants.size(); remaining != 0; --remaining) {
        const size_t round = remaining - 1;
        state = Substitute(state, inverse_sbox);
        if (round != 0) {
            state = Permute(MixColumns(state), inverse_shuffle);
        }
        state ^= key_low ^ tweaks[round] ^ round_constants[round] ^ alpha;
    }

    return state ^ reflected_key;
}

#ifdef DYNARMIC_QARMA_SSSE3
namespace {

// The same cipher with a cell in each byte of a register: a permutation, a substitution and a
// rotation within the cells are one byte shuffle each (no table is indexed in memory either).
#    define SSSE3 __attribute__((target("ssse3"), always_inline)) inline

SSSE3 __m128i Cells(u64 value) {
    const __m128i bytes = _mm_shuffle_epi8(_mm_cvtsi64_si128(static_cast<long long>(value)), _mm_setr_epi8(7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0, 0));
    const __m128i even = _mm_and_si128(_mm_srli_epi16(bytes, 4), _mm_set1_epi16(0x000f));
    return _mm_or_si128(even, _mm_and_si128(bytes, _mm_set1_epi16(0x0f00)));
}

SSSE3 u64 Pack(__m128i cells) {
    const __m128i bytes = _mm_maddubs_epi16(cells, _mm_set1_epi16(0x0110));
    const __m128i packed = _mm_packus_epi16(bytes, bytes);
    return __builtin_bswap64(static_cast<u64>(_mm_cvtsi128_si64(packed)));
}

SSSE3 __m128i Positions(const std::array<unsigned, cell_count>& p) {
    return _mm_setr_epi8(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]);
}

// A packed table (entry i in bits 4i to 4i + 3)
SSSE3 __m128i Table(u64 t) {
    const __m128i bytes = _mm_cvtsi64_si128(static_cast<long long>(t));
    return _mm_and_si128(_mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4)), _mm_set1_epi8(0x0f));
}

SSSE3 __m128i MixCells(__m128i state) {
    const __m128i one = _mm_shuffle_epi8(_mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15), state);
    const __m128i two = _mm_shuffle_epi8(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), state);
    return _mm_xor_si128(_mm_xor_si128(_mm_shuffle_epi32(one, 0x39), _mm_shuffle_epi32(one, 0x93)), _mm_shuffle_epi32(two, 0x4e));
}

__attribute__((target("ssse3"))) u64 Qarma5Ssse3(u64 data, u64 modifier, u64 key_high, u64 key_low) {
    const __m128i forward = Positions(shuffle), inverse = Positions(inverse_shuffle), tweak_order = Positions(tweak_shuffle);
    const __m128i box = Table(sbox), inverse_box = Table(inverse_sbox);
    const __m128i lfsr = _mm_setr_epi8(0, 8, 9, 1, 2, 10, 11, 3, 4, 12, 13, 5, 6, 14, 15, 7);
    const __m128i advances = _mm_setr_epi8(-1, -1, 0, -1, -1, 0, 0, 0, -1, 0, 0, -1, 0, -1, 0, 0);
    const __m128i high = Cells(key_high), low = Cells(key_low), reflected = Cells(std::rotr(key_high, 1) ^ (key_high >> 63));
    __m128i tweaks[round_constants.size() + 1];
    tweaks[0] = Cells(modifier);
    __m128i state = _mm_xor_si128(Cells(data), high);
    const auto add = [](__m128i a, __m128i b) { return _mm_xor_si128(a, b); };

    for (size_t round = 0; round < round_constants.size(); ++round) {
        state = add(state, add(low, add(tweaks[round], Cells(round_constants[round]))));
        if (round != 0)
            state = MixCells(_mm_shuffle_epi8(state, forward));
        state = _mm_shuffle_epi8(box, state);
        const __m128i t = _mm_shuffle_epi8(tweaks[round], tweak_order);
        tweaks[round + 1] = _mm_or_si128(_mm_andnot_si128(advances, t), _mm_and_si128(advances, _mm_shuffle_epi8(lfsr, t)));
    }

    state = add(state, add(reflected, tweaks[round_constants.size()]));
    state = _mm_shuffle_epi8(box, MixCells(_mm_shuffle_epi8(state, forward)));
    state = _mm_shuffle_epi8(add(MixCells(_mm_shuffle_epi8(state, forward)), low), inverse);
    state = _mm_shuffle_epi8(MixCells(_mm_shuffle_epi8(inverse_box, state)), inverse);
    state = add(state, add(high, tweaks[round_constants.size()]));

    for (size_t round = round_constants.size(); round-- != 0;) {
        state = _mm_shuffle_epi8(inverse_box, state);
        if (round != 0)
            state = _mm_shuffle_epi8(MixCells(state), inverse);
        state = add(state, add(low, add(tweaks[round], Cells(round_constants[round] ^ alpha))));
    }
    return Pack(add(state, reflected));
}

#    undef SSSE3

}  // namespace
#endif

u64 Qarma5GenericCode(u64 data, u64 modifier, const std::array<u64, 2>* key) {
#ifdef DYNARMIC_QARMA_SSSE3
    static const bool ssse3 = __builtin_cpu_supports("ssse3");
    if (ssse3)
        return Qarma5Ssse3(data, modifier, (*key)[0], (*key)[1]) & 0xffff'ffff'0000'0000;
#endif
    return Qarma5(data, modifier, (*key)[0], (*key)[1]) & 0xffff'ffff'0000'0000;
}

}  // namespace Dynarmic::Common::Crypto
