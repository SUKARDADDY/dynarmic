/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <bit>
#include <cstddef>

#include "dynarmic/common/crypto/qarma.h"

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

u64 Qarma5GenericCode(u64 data, u64 modifier, const std::array<u64, 2>* key) {
    return Qarma5(data, modifier, (*key)[0], (*key)[1]) & 0xffff'ffff'0000'0000;
}

}  // namespace Dynarmic::Common::Crypto
