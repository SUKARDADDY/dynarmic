/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <boost/container/static_vector.hpp>
#include <mcl/stdint.hpp>
#include <xbyak/xbyak.h>

#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/hostloc.h"
#include "dynarmic/backend/x64/oparg.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/value.h"

namespace Dynarmic::IR {
class Block;
enum class AccType;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::X64 {

class RegAlloc;

struct HostLocInfo {
public:
    bool IsLocked() const;
    bool IsEmpty() const;
    bool IsLastUse() const;

    void SetLastUse();
    // x86Sim: no value here is read after the current instruction (which may still read it)
    bool DiesNow() const { return !is_scratch && accumulated_uses + current_references == total_uses; }
    void SetReplaced() { is_set_last_use = true; }
    bool IsOperand() const { return current_references != 0; }  // of the current instruction

    void ReadLock();
    void WriteLock();
    void AddArgReference();
    void ReleaseOne();
    void ReleaseAll();

    bool ContainsValue(const IR::Inst* inst) const;
    size_t GetMaxBitWidth() const;

    void AddValue(IR::Inst* inst);

    void EmitVerboseDebuggingOutput(BlockOfCode& code, size_t host_loc_index) const;

private:
    // Current instruction state
    size_t is_being_used_count = 0;
    bool is_scratch = false;
    bool is_set_last_use = false;

    // Block state
    size_t current_references = 0;
    size_t accumulated_uses = 0;
    size_t total_uses = 0;

    // Value state
    std::vector<IR::Inst*> values;
    size_t max_bit_width = 0;
};

struct Argument {
public:
    using copyable_reference = std::reference_wrapper<Argument>;

    IR::Type GetType() const;
    bool IsImmediate() const;
    bool IsVoid() const;

    bool FitsInImmediateU32() const;
    bool FitsInImmediateS32() const;

    bool GetImmediateU1() const;
    u8 GetImmediateU8() const;
    u16 GetImmediateU16() const;
    u32 GetImmediateU32() const;
    u64 GetImmediateS32() const;
    u64 GetImmediateU64() const;
    IR::Cond GetImmediateCond() const;
    IR::AccType GetImmediateAccType() const;

    /// Is this value currently in a GPR?
    bool IsInGpr() const;
    /// Is this value currently in a XMM?
    bool IsInXmm() const;
    /// Is this value currently in memory?
    bool IsInMemory() const;

private:
    friend class RegAlloc;
    explicit Argument(RegAlloc& reg_alloc)
            : reg_alloc(reg_alloc) {}

    bool allocated = false;
    RegAlloc& reg_alloc;
    IR::Value value;
};

class RegAlloc final {
public:
    using ArgumentInfo = std::array<Argument, IR::max_arg_count>;

    explicit RegAlloc(BlockOfCode& code, std::vector<HostLoc> gpr_order, std::vector<HostLoc> xmm_order);

    ArgumentInfo GetArgumentInfo(IR::Inst* inst);
    /// x86Sim: no_value: the operation defined no value for inst (EmitContext::nzcv_in_host_flags)
    void RegisterPseudoOperation(IR::Inst* inst, bool no_value = false);
    bool IsValueLive(IR::Inst* inst) const;

    Xbyak::Reg64 UseGpr(Argument& arg);
    Xbyak::Xmm UseXmm(Argument& arg);
    OpArg UseOpArg(Argument& arg);
    void Use(Argument& arg, HostLoc host_loc);

    Xbyak::Reg64 UseScratchGpr(Argument& arg);
    Xbyak::Xmm UseScratchXmm(Argument& arg);
    void UseScratch(Argument& arg, HostLoc host_loc);
    /// x86Sim: {result, arg} for an instruction that has a destination of its own: the same register when nothing reads
    /// the argument later, else a free one and the argument where it is
    std::pair<Xbyak::Xmm, Xbyak::Xmm> UseXmmForResult(Argument& arg);

    /// x86Sim: a register for inst's result, when one instruction that reads all its operands first writes it (call it
    /// after every Use of an argument): the pinned guest register the value goes to next (IR::Inst::GetPinHint) if no
    /// other value there is still needed, else a free register.
    Xbyak::Reg64 ResultGpr(const IR::Inst* inst);
    /// x86Sim: UseScratchGpr for an argument whose register becomes inst's result: that pinned register if it can be
    Xbyak::Reg64 UseScratchResultGpr(const IR::Inst* inst, Argument& arg);
    /// x86Sim: does UseScratchResultGpr take arg's register without a copy (nothing reads it after this instruction)?
    bool CanReuse(const IR::Inst* inst, const Argument& arg) const;
    /// x86Sim: the operands of a commutative operation, the one whose register can become the result's first
    std::pair<Argument&, Argument&> CommutativeOperands(const IR::Inst* inst, ArgumentInfo& args) const;
    /// x86Sim: inst's value is what the pinned guest register's host register holds (read only: a scratch use copies it)
    void DefinePinned(IR::Inst* inst, const Xbyak::Reg64& pinned);
    /// x86Sim: the pinned register is about to be written: values that live in it and are still needed move out
    void EvictPinned(const Xbyak::Reg64& pinned) { EvictPinned(HostLocRegIdx(pinned.getIdx())); }
    /// x86Sim: whether no value in the register is needed after the current instruction
    bool DiesNow(const Xbyak::Reg64& reg) const { return LocInfo(HostLocRegIdx(reg.getIdx())).DiesNow(); }
    bool IsIn(const Argument& arg, const Xbyak::Reg64& reg) const;
    /// x86Sim: sets a pinned register (after EvictPinned) to a constant
    void SetPinnedConstant(const Xbyak::Reg64& pinned, u64 value) { LoadConstant(HostLocRegIdx(pinned.getIdx()), value); }
    /// x86Sim: a register that holds a constant (loaded before in this block) at most 2 GB from the immediate arg, and
    /// what to add to it. The argument counts as used.
    std::optional<std::pair<Xbyak::Reg64, s32>> UseNearImmediate(Argument& arg);
    /// x86Sim: a register that holds the constant, to read only
    Xbyak::Reg64 ConstantGpr(u64 value);
    bool IsConstantInGpr(u64 value) const {
        const auto loc = NearConstant(value);
        return loc && constants[static_cast<size_t>(*loc)] == value;
    }

    void DefineValue(IR::Inst* inst, const Xbyak::Reg& reg);
    void DefineValue(IR::Inst* inst, Argument& arg);

    void Release(const Xbyak::Reg& reg);

    Xbyak::Reg64 ScratchGpr();
    Xbyak::Reg64 ScratchGpr(HostLoc desired_location);
    Xbyak::Xmm ScratchXmm();
    Xbyak::Xmm ScratchXmm(HostLoc desired_location);

    void HostCall(IR::Inst* result_def = nullptr,
                  std::optional<Argument::copyable_reference> arg0 = {},
                  std::optional<Argument::copyable_reference> arg1 = {},
                  std::optional<Argument::copyable_reference> arg2 = {},
                  std::optional<Argument::copyable_reference> arg3 = {});

    // TODO: Values in host flags

    void AllocStackSpace(size_t stack_space);
    void ReleaseStackSpace(size_t stack_space);

    void EndOfAllocScope();

    void AssertNoMoreUses();

    void EmitVerboseDebuggingOutput();

    /// x86Sim: the host flags hold something live (EmitX64::host_flags_hold_nzcv): immediates are loaded with mov,
    /// not xor (only flag-transparent instructions are emitted while this is set).
    bool preserve_flags = false;

    /// x86Sim: pinned host registers hold guest registers across blocks (UserConfig::pinned_regs) and are in no
    /// allocation order. state_offset: the guest register's place in the JitState (from r15), where a caller-saved one
    /// is during a call, and a borrowed one during an instruction that needs more registers than are left (BorrowPinned).
    void AddPinned(HostLoc loc, std::ptrdiff_t state_offset, bool caller_saved) {
        pinned |= u32(1) << static_cast<size_t>(loc);
        pinned_list.push_back({loc, state_offset, caller_saved});
    }
    /// x86Sim: general-purpose registers that hold what a guest register in the JitState holds. A value there that has to
    /// make room is not stored, and is loaded from the JitState again; the same guest register read again is that register.
    void SetInState(const Xbyak::Reg& reg, int guest, bool low_word = false) { in_state[static_cast<size_t>(reg.getIdx())] = {static_cast<std::int8_t>(guest), low_word}; }
    std::optional<Xbyak::Reg64> FindInState(int guest, bool low_word) const;
    /// Before the guest register changes in the JitState: values that are only there move out
    void LeaveState(int guest);
    void SetStateOffset(std::ptrdiff_t offset) { state_offset = offset; }  // of guest register 0
    Xbyak::Address StateAddress(size_t guest) const { return code.qword[code.r15 + state_offset + static_cast<std::ptrdiff_t>(sizeof(u64) * guest)]; }

    /// x86Sim: a write of a guest register that only a fault can see (A64EmitX64::PlanLateStores): reg holds its value and
    /// the fault handler stores it. When the register is needed for something else before the last access that may
    /// fault, it is stored then.
    void StoreLate(const Xbyak::Reg64& reg, int guest, const IR::Inst* last_access);
    /// The guest register is written again
    void DropLateStore(int guest) { late &= ~(u32(1) << guest); }
    /// Right before an access: what a fault there has to store, {guest register, host register} each
    using LateStores = boost::container::static_vector<std::pair<std::uint8_t, std::uint8_t>, 31>;
    LateStores TakeLateStores() const;

    /// Before each instruction
    void BeginInst(IR::Block& block_, const IR::Inst* inst) {
        block = &block_;
        for (u32 g = late; g; g &= g - 1) {  // no access can fault any more
            if (const size_t i = static_cast<size_t>(std::countr_zero(g)); late_stores[i].last_access == current) {
                late &= ~(u32(1) << i);
            }
        }
        late_at_access.clear();
        current = inst;
        may_fault = inst->IsMemoryReadOrWrite();
        result_pin = inst->GetPinHint();
    }
    /// After it (EndOfAllocScope done): loads the pinned registers that a HostCall stored, and the borrowed ones
    void RestorePinned();
    /// Before a HostCall of an instruction that stores and loads all pinned registers itself, because the callee reads
    /// or writes guest registers: values in them move out
    void LeavePinned();

    /// x86Sim: when set, HostCall marks *host_call_flag so A64 persistable-cache can exclude the block.
    void SetHostCallFlag(bool* flag) { host_call_flag = flag; }

private:
    friend struct Argument;

    std::vector<HostLoc> gpr_order;
    std::vector<HostLoc> xmm_order;
    bool* host_call_flag = nullptr;
    bool in_host_call = false;

    HostLoc SelectARegister(std::span<const HostLoc> desired_locations);
    std::optional<HostLoc> ValueLocation(const IR::Inst* value) const;
    // x86Sim: a host register of a pinned guest register: values may live there, but only the guest register's next write
    // (EvictPinned, ResultGpr) or an instruction that borrows it changes it
    bool IsPinned(HostLoc loc) const { return HostLocIsGPR(loc) && ((pinned >> static_cast<size_t>(loc)) & 1); }
    struct PinnedLoc {
        HostLoc loc;
        std::ptrdiff_t state_offset;
        bool caller_saved;
    };
    boost::container::static_vector<PinnedLoc, 16> pinned_list;
    u32 pinned = 0;
    u32 borrowed = 0;
    bool may_fault = false;      // the instruction accesses guest memory: a fault has to find the guest registers
    std::uint8_t result_pin = 0xff;
    bool leave_pinned = false;   // the instruction does it itself (LeavePinned)
    bool pinned_stored = false;  // by a HostCall of the instruction
    void BorrowPinned();
    void EvictPinned(HostLoc loc);

    // x86Sim: spans, not vectors: a request for one register (ScratchGpr(RCX), HostCall's arguments) built a vector
    HostLoc UseImpl(IR::Value use_value, std::span<const HostLoc> desired_locations);
    HostLoc UseScratchImpl(IR::Value use_value, std::span<const HostLoc> desired_locations);
    HostLoc ScratchImpl(std::span<const HostLoc> desired_locations);
    void DefineValueImpl(IR::Inst* def_inst, HostLoc host_loc);
    void DefineValueImpl(IR::Inst* def_inst, const IR::Value& use_inst);

    // x86Sim: the constants that general-purpose registers hold since a LoadImmediate, whether or not a value lives
    // there: the same constant again is that register, one near it an lea or a displacement (guest addresses are 10-byte
    // constants, and an ADRP's page comes right before the address in it). WriteLock forgets a register's.
    u32 constant_mask = 0;
    std::array<u64, 16> constants{};
    void SetConstant(HostLoc loc, u64 value) {
        constants[static_cast<size_t>(loc)] = value;
        in_state[static_cast<size_t>(loc)] = {};
        constant_mask |= u32(1) << static_cast<size_t>(loc);
    }
    bool HoldsConstant(HostLoc loc) const { return HostLocIsGPR(loc) && (constant_mask >> static_cast<size_t>(loc) & 1); }
    void ForgetConstant(HostLoc loc) {  // (and the guest register: the register is written)
        if (HostLocIsGPR(loc)) {
            constant_mask &= ~(u32(1) << static_cast<size_t>(loc));
            in_state[static_cast<size_t>(loc)] = {};
        }
    }
    struct InState {
        std::int8_t guest = -1;
        bool low_word = false;  // only its low 32 bits, zero-extended
    };
    std::array<InState, 16> in_state{};
    std::array<InState, SpillCount> spill_in_state{};  // a spilled value that is not in its stack slot but there
    std::ptrdiff_t state_offset = 0;
    static size_t SpillIndex(HostLoc loc) { return static_cast<size_t>(loc) - static_cast<size_t>(HostLoc::FirstSpill); }
    IR::Block* block = nullptr;
    const IR::Inst* current = nullptr;
    size_t NextUse(HostLoc loc) const;

    struct LateStore {
        std::uint16_t hosts;  // the registers that hold the value
        const IR::Inst* last_access;
    };
    std::array<LateStore, 31> late_stores{};
    u32 late = 0;                 // the guest registers in it
    LateStores late_at_access;    // the current instruction, their last access, may write the register when it is done
    /// A register is about to be written: by this instruction itself, when it has read its operands and memory, or now
    void LoseLateStores(HostLoc loc, bool now);
    void StoreGuest(size_t guest, HostLoc from);
    bool HoldsLateStore(HostLoc loc) const {
        for (u32 g = late; g; g &= g - 1) {
            if (late_stores[static_cast<size_t>(std::countr_zero(g))].hosts >> static_cast<size_t>(loc) & 1) {
                return true;
            }
        }
        return false;
    }
    std::optional<HostLoc> NearConstant(u64 value) const;
    void LoadConstant(HostLoc loc, u64 value);
    void WriteLock(HostLoc loc) {
        LoseLateStores(loc, false);
        ForgetConstant(loc);
        LocInfo(loc).WriteLock();
    }

    HostLoc LoadImmediate(IR::Value imm, HostLoc host_loc);
    void Move(HostLoc to, HostLoc from);
    void CopyToScratch(size_t bit_width, HostLoc to, HostLoc from);
    void Exchange(HostLoc a, HostLoc b);
    void MoveOutOfTheWay(HostLoc reg);

    void SpillRegister(HostLoc loc);
    HostLoc FindFreeSpill() const;

    std::vector<HostLocInfo> hostloc_info;
    // x86Sim: the locations LocInfo() handed out for writing since the last EndOfAllocScope(), which releases only
    // those (ReleaseAll() of an untouched one changes nothing): it walked all 96 (16 GPRs, 16 XMMs, 64 spill slots)
    // after every IR instruction, ~5% of translating.
    std::array<u64, 2> scope_dirty{};
    HostLocInfo& LocInfo(HostLoc loc);
    const HostLocInfo& LocInfo(HostLoc loc) const;

    BlockOfCode& code;
    size_t reserved_stack_space = 0;
    void EmitMove(size_t bit_width, HostLoc to, HostLoc from);
    void EmitExchange(HostLoc a, HostLoc b);

    Xbyak::Address SpillToOpArg(HostLoc loc);
};

}  // namespace Dynarmic::Backend::X64
