/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

namespace Dynarmic::IR {

/// x86Sim: what the code after a block needs of the NZCV the block leaves (Optimization::A64NzcvExitPass)
enum class NzcvNeed : u8 {
    Word,     ///< the flags themselves
    Recipe,   ///< only a fault handler can ask for them, and the block's NzcvRecipe gives them until they are set again
    Nothing,  ///< they are set again before anything can see them
};

/// x86Sim: NZCV as the comparison that gives it, done on the guest registers as they are now
struct NzcvRecipe {
    enum Op : u8 {
        None,
        Sub,            ///< the flags of a - b
        Add,            ///< the flags of a + b
        And,            ///< the flags of a & b
        SubFromResult,  ///< the flags of (a + b) - b: a is the result of the subtraction
    };
    static constexpr u32 max_immediate = 0xFFFFF;

    Op op = None;
    bool is_64 = false;
    bool b_is_immediate = false;
    u32 a = 0;  ///< a general purpose register, 0-30
    u32 b = 0;  ///< a general purpose register or an immediate

    explicit operator bool() const { return op != None; }
    u32 RegisterMask() const { return op == None ? 0 : 1u << a | (b_is_immediate ? 0 : 1u << b); }
};

}  // namespace Dynarmic::IR
