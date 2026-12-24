/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>

#include <mcl/stdint.hpp>

#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4324)  // Structure was padded due to alignment specifier
#endif

struct A64JitState {
    using ProgramCounterType = u64;

    // x86Sim Perf 20: r15 points kR15Bias bytes into the state, so what blocks use most is a disp8 operand (3 bytes less
    // each): x2-x30, the halt check, the dispatch mask and the base of the return table ([-128, +127]). x0, x1 and sp are
    // pinned. Every r15-relative offset is JSO(field).
    static constexpr std::ptrdiff_t kR15Bias = 144;

    std::array<u64, 31> reg{};
    volatile u32 halt_reason = 0;
    // x86Sim Typing 1: this process's fast dispatch table index mask (apps and daemons differ: Speed 7), for the probe
    // that block code inlines (shared image code cannot embed it)
    u32 fd_mask = 0;

    // x86Sim: return prediction. A call stores {return PC, its return site} in the pair its SP selects; a return looks in
    // the pair of its own SP (functions return with the SP they were called with) and goes to that site when the PC is
    // X30 (A64EmitX64::EmitReturn, EmitReturnSite). It replaced a 32-entry ring: no index to load, wrap and store, and a
    // longjmp or a stack switch leaves nothing out of step. Only blocks with FPCR 0 use it, so the PC is the whole
    // location. A pair without a prediction holds the handler that dispatches to X30, right whatever its PC is.
    static constexpr size_t RSBSize = 512;  // u64s: 256 pairs (4 KB of stack). MUST be a power of 2.
    static constexpr u32 RSBMask = (RSBSize / 2 - 1) * 16;  // SP -> byte offset of its pair
    alignas(16) std::array<u64, RSBSize> rsb_codeptrs{};
    void ResetRSB(const void* miss) {  // (another thread may do this: ClearCache)
        __atomic_store_n(&exclusive_state_unbiased, u8(0xFF), __ATOMIC_RELAXED);
        for (size_t i = 1; i < RSBSize; i += 2) {
            __atomic_store_n(&rsb_codeptrs[i], reinterpret_cast<u64>(miss), __ATOMIC_RELAXED);
        }
    }

    u64 sp = 0;
    u64 pc = 0;

    // x86Sim: in NZCV's sub form, or a recipe (nzcv_util.h)
    static constexpr bool kNzcvSubForm = true;
    u32 cpsr_nzcv = NZCV::sub_b_mask;

    u32 GetPstate() const {
        return cpsr_nzcv & NZCV::recipe_mask ? NZCV::EvaluateRecipe(cpsr_nzcv, reg) : NZCV::FromSubForm(cpsr_nzcv);
    }
    /// x86Sim: before the host changes a guest register: a recipe is replaced by the flags it stands for
    void EvaluateNzcv() {
        if (cpsr_nzcv & NZCV::recipe_mask) {
            SetPstate(GetPstate());
        }
    }
    void SetPstate(u32 new_pstate) {
        cpsr_nzcv = NZCV::ToSubForm(new_pstate);
    }

    alignas(16) std::array<u64, 64> vec{};  // Extension registers.

    // For internal use (See: BlockOfCode::RunCode)
    u32 guest_MXCSR = 0x00001f80;
    u32 asimd_MXCSR = 0x00009fc0;

    // Exclusive state
    static constexpr u64 RESERVATION_GRANULE_MASK = 0xFFFF'FFFF'FFFF'FFF0ull;
    u8 exclusive_state = 0;
    // x86Sim: LDXR / STXR (emit_x64_memory.cpp.inc) address exclusive_state from r15 without kR15Bias: the flag they set
    // and test is this byte, kR15Bias after the real one (CLREX and svc clear the real one). It was a byte of the return
    // stack ring, and ResetRSB made it 0xFF. Kept apart and as it was: writing it must not touch a code pointer.
    std::array<u8, kR15Bias - 1> exclusive_state_pad{};
    u8 exclusive_state_unbiased = 0xFF;

    u32 rsb_ptr = 0;  // unused: the lab's score names it
    u32 fpsr_exc = 0;
    u32 fpsr_qc = 0;
    u32 fpcr = 0;
    u32 GetFpcr() const;
    u32 GetFpsr() const;
    void SetFpcr(u32 value);
    void SetFpsr(u32 value);

    u64 GetUniqueHash() const noexcept {
        const u64 fpcr_u64 = static_cast<u64>(fpcr & A64::LocationDescriptor::fpcr_mask) << A64::LocationDescriptor::fpcr_shift;
        const u64 pc_u64 = pc & A64::LocationDescriptor::pc_mask;
        return pc_u64 | fpcr_u64;
    }

    // x86Sim: per-thread values that a shared translation cache (UserConfig::shared_translations) cannot bake into
    // the code: TPIDR_EL0/TPIDRRO_EL0 locations and this thread's exclusive monitor slots.
    std::uint64_t* tpidr_el0_ptr = nullptr;
    const std::uint64_t* tpidrro_el0_ptr = nullptr;
    std::uint64_t tpidrro_el0 = 0;  // its value, read when Run / Step starts (thread-specific data: one load, not two)
    void* excl_address_ptr = nullptr;
    void* excl_value_ptr = nullptr;
    // Shared across threads of one process; still live in JitState so persisted blocks load them
    // instead of baking ASLR-sensitive Imm64s (warm MAPERR on ldxr/stxr lock word).
    void* excl_lock_ptr = nullptr;
    void* excl_addresses_base = nullptr;  // ExclusiveMonitor::exclusive_addresses.data()
    // x86Sim: with Unsafe_IgnoreGlobalMonitor and shared translations, excl_address_ptr/excl_value_ptr point here: a
    // reservation private to this thread (processor_id is a counter mod the monitor size, so monitor slots can be
    // shared by two threads, and without the lock one thread's STXR could compare against the other's LDXR value)
    alignas(16) std::uint64_t own_excl_value[2]{};
    std::uint64_t own_excl_address = 0;
    // x86Sim Speed 25: return prediction under shared translations. A return site is a link, so an invalidated block is
    // unlinked from it. ClearCache forgets the links: it drops every thread's pairs and bumps the shared invalidate_gen
    // (*invalidate_gen_ptr). A call that runs meanwhile can still leave one old site: a thread whose rsb_gen differs
    // drops all its pairs where arm64 makes it see new code (svc, Run; ISB: the dispatcher's lookup).
    const volatile std::uint64_t* invalidate_gen_ptr = nullptr;
    std::uint64_t rsb_gen = 0;
    // x86Sim: pinned host registers (a bit per x86 number) an access to guest memory uses for something else right now
    // (RegAlloc::BorrowPinned): their guest registers are in this state, not in the host registers
    std::uint32_t pinned_in_state = 0;
};

#ifdef _MSC_VER
#    pragma warning(pop)
#endif

static_assert(offsetof(A64JitState, rsb_codeptrs) + 8 - A64JitState::kR15Bias <= 127);
static_assert(offsetof(A64JitState, exclusive_state_unbiased) == offsetof(A64JitState, exclusive_state) + A64JitState::kR15Bias);

using CodePtr = const void*;

// x86Sim Perf 20: an A64JitState field's offset from r15
#define JSO(field) (static_cast<std::ptrdiff_t>(offsetof(::Dynarmic::Backend::X64::A64JitState, field)) - ::Dynarmic::Backend::X64::A64JitState::kR15Bias)

}  // namespace Dynarmic::Backend::X64
