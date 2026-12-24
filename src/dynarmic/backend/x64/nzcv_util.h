/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

#include "dynarmic/ir/nzcv_recipe.h"

namespace Dynarmic::Backend::X64::NZCV {

constexpr u32 arm_mask = 0xF000'0000;
constexpr u32 x64_mask = 0xC101;

constexpr size_t x64_n_flag_bit = 15;
constexpr size_t x64_z_flag_bit = 14;
constexpr size_t x64_c_flag_bit = 8;
constexpr size_t x64_v_flag_bit = 0;

/// This is a constant used to create the x64 flags format from the ARM format.
/// NZCV * multiplier: NZCV0NZCV000NZCV
/// x64_flags format:  NZ-----C-------V
constexpr u32 to_x64_multiplier = 0x1081;

/// This is a constant used to create the ARM format from the x64 flags format.
constexpr u32 from_x64_multiplier = 0x1021'0000;

inline u32 ToX64(u32 nzcv) {
    /* Naive implementation:
    u32 x64_flags = 0;
    x64_flags |= mcl::bit::get_bit<31>(cpsr) ? 1 << 15 : 0;
    x64_flags |= mcl::bit::get_bit<30>(cpsr) ? 1 << 14 : 0;
    x64_flags |= mcl::bit::get_bit<29>(cpsr) ? 1 << 8 : 0;
    x64_flags |= mcl::bit::get_bit<28>(cpsr) ? 1 : 0;
    return x64_flags;
    */
    return ((nzcv >> 28) * to_x64_multiplier) & x64_mask;
}

inline u32 FromX64(u32 x64_flags) {
    /* Naive implementation:
    u32 nzcv = 0;
    nzcv |= mcl::bit::get_bit<15>(x64_flags) ? 1 << 31 : 0;
    nzcv |= mcl::bit::get_bit<14>(x64_flags) ? 1 << 30 : 0;
    nzcv |= mcl::bit::get_bit<8>(x64_flags) ? 1 << 29 : 0;
    nzcv |= mcl::bit::get_bit<0>(x64_flags) ? 1 << 28 : 0;
    return nzcv;
    */
    return ((x64_flags & x64_mask) * from_x64_multiplier) & arm_mask;
}

/// x86Sim: the A64 JIT keeps NZCV as a subtraction leaves the x64 flags: B is the borrow (the inverse of the guest's C)
/// and L = N ^ V ("signed less"). A compare is stored without fixing up its carry, and every condition is answered by
/// the host flags of the compare, or (all but VS / VC) by one test of a word stored in the same block. When V is known
/// to be 0, bit 0 may be anything and S is set instead: L is N then (this saves a setcc).
/// sub form:          NZS----B-------L
constexpr u32 sub_b_mask = 1u << x64_c_flag_bit;
constexpr u32 sub_l_mask = 1u << x64_v_flag_bit;
constexpr u32 sub_n_mask = 1u << x64_n_flag_bit;
constexpr u32 sub_z_mask = 1u << x64_z_flag_bit;
constexpr size_t sub_s_bit = 13;  // 0 in what lahf gives
constexpr u32 sub_s_mask = 1u << sub_s_bit;

inline u32 ToSubForm(u32 nzcv) {
    const u32 x64_flags = ToX64(nzcv);
    return x64_flags ^ sub_b_mask ^ (x64_flags >> x64_n_flag_bit);
}

inline u32 FromSubForm(u32 flags) {
    const u32 v = (flags & sub_s_mask) ? 0 : (flags ^ (flags >> x64_n_flag_bit)) & 1;
    return FromX64(((flags & ~1u) | v) ^ sub_b_mask);
}

/// An IR::NzcvRecipe in place of the flags (R set): the guest registers of the state give them. Translated code never
/// reads the word while it is one (A64NzcvExitPass).
/// recipe:            bbbbbbbbbbbbbbbbbbbbR--aaaaaioos (b: 20 bits, i: b is an immediate, o: op - 1, s: 64-bit)
constexpr u32 recipe_mask = 1u << 11;  // 0 in what lahf gives

constexpr u32 EncodeRecipe(const IR::NzcvRecipe& r) {
    return recipe_mask | r.b << 12 | r.a << 4 | u32(r.b_is_immediate) << 3 | (u32(r.op) - 1) << 1 | u32(r.is_64);
}

/// The guest's NZCV for a recipe word
template<typename Registers>
inline u32 EvaluateRecipe(u32 word, const Registers& reg) {
    const u32 op = ((word >> 1) & 3) + 1;
    const unsigned top = (word & 1) ? 63 : 31;
    const u64 mask = (word & 1) ? ~u64(0) : 0xFFFF'FFFF;
    u64 a = reg[(word >> 4) & 31] & mask;
    const u64 b = (word & 8) ? word >> 12 : reg[(word >> 12) & 31] & mask;
    u64 result = 0;
    bool c = false, v = false;
    switch (op) {
    case IR::NzcvRecipe::SubFromResult:
        a = (a + b) & mask;
        [[fallthrough]];
    case IR::NzcvRecipe::Sub:
        result = (a - b) & mask;
        c = a >= b;
        v = ((a ^ b) & (a ^ result)) >> top & 1;
        break;
    case IR::NzcvRecipe::Add:
        result = (a + b) & mask;
        c = result < a;
        v = (~(a ^ b) & (a ^ result)) >> top & 1;
        break;
    case IR::NzcvRecipe::And:
        result = a & b;
        break;
    }
    return u32(result >> top & 1) << 31 | u32(result == 0) << 30 | u32(c) << 29 | u32(v) << 28;
}

}  // namespace Dynarmic::Backend::X64::NZCV
