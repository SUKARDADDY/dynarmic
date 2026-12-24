/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <bit>
#include <cstddef>
#include <span>
#include <utility>

#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>
#include <xbyak/xbyak.h>

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

/// ConstantPool allocates a block of memory from BlockOfCode.
/// It places constants into this block of memory, returning the address
/// of the memory location where the constant is placed. If the constant
/// already exists, its memory location is reused.
class ConstantPool final {
public:
    ConstantPool(BlockOfCode& code, size_t size);

    Xbyak::Address GetConstant(const Xbyak::AddressFrame& frame, u64 lower, u64 upper = 0);

    /// x86Sim: persistent cache needs the pool bytes — JIT blocks RIP-reference them from the
    /// prelude, and a warm process only fills slots used by GenRunCode (Emit slots stay zero).
    const u8* Data() const { return reinterpret_cast<const u8*>(pool.data()); }
    size_t TotalBytes() const { return pool.size_bytes(); }
    size_t UsedBytes() const { return insertion_point * align_size; }
    /// Overwrite pool[0..used) and bump insertion_point so later GetConstant won't clobber.
    /// index: later GetConstant finds them too. A process that only runs the image does without: the few of them that its
    /// own blocks need again go into new slots, for 4 ms and 2 MB less at every process start.
    void Restore(const u8* data, size_t used_bytes, bool index = true);
    /// x86Sim Speed 18: put the next new constant at this byte offset (never backwards).
    void SetInsertionOffset(size_t bytes) { if (bytes / align_size > insertion_point) insertion_point = bytes / align_size; }

private:
    static constexpr size_t align_size = 16;  // bytes

    using ConstantT = std::pair<u64, u64>;
    static_assert(sizeof(ConstantT) == align_size);

    struct ConstantHash {
        std::size_t operator()(const ConstantT& constant) const noexcept {
            // x86Sim: robin_map takes the low bits, which masks and floating point constants have in common: restoring the
            // 27,000 constants of an image took 5 ms of long probe chains at each process start
            const u64 x = (constant.first ^ std::rotl<u64>(constant.second, 32)) * 0x9E3779B97F4A7C15ull;
            return x ^ (x >> 32);
        }
    };

    tsl::robin_map<ConstantT, void*, ConstantHash> constant_info;

    BlockOfCode& code;
    std::span<ConstantT> pool;
    std::size_t insertion_point;
};

}  // namespace Dynarmic::Backend::X64
