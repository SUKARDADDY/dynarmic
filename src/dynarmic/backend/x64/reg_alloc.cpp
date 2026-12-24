/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/reg_alloc.h"

#include <algorithm>
#include <bit>
#include <numeric>
#include <utility>

#include <fmt/ostream.h>
#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <xbyak/xbyak.h>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/backend/x64/verbose_debugging_output.h"
#include "dynarmic/ir/basic_block.h"

namespace Dynarmic::Backend::X64 {

#define MAYBE_AVX(OPCODE, ...)                       \
    [&] {                                            \
        if (code.HasHostFeature(HostFeature::AVX)) { \
            code.v##OPCODE(__VA_ARGS__);             \
        } else {                                     \
            code.OPCODE(__VA_ARGS__);                \
        }                                            \
    }()

static bool CanExchange(HostLoc a, HostLoc b) {
    return HostLocIsGPR(a) && HostLocIsGPR(b);
}

// Minimum number of bits required to represent a type
static size_t GetBitWidth(IR::Type type) {
    switch (type) {
    case IR::Type::A32Reg:
    case IR::Type::A32ExtReg:
    case IR::Type::A64Reg:
    case IR::Type::A64Vec:
    case IR::Type::CoprocInfo:
    case IR::Type::Cond:
    case IR::Type::Void:
    case IR::Type::Table:
    case IR::Type::AccType:
        ASSERT_FALSE("Type {} cannot be represented at runtime", type);
    case IR::Type::Opaque:
        ASSERT_FALSE("Not a concrete type");
    case IR::Type::U1:
        return 8;
    case IR::Type::U8:
        return 8;
    case IR::Type::U16:
        return 16;
    case IR::Type::U32:
        return 32;
    case IR::Type::U64:
        return 64;
    case IR::Type::U128:
        return 128;
    case IR::Type::NZCVFlags:
        return 32;  // TODO: Update to 16 when flags optimization is done
    }
    UNREACHABLE();
}

static bool IsValuelessType(IR::Type type) {
    switch (type) {
    case IR::Type::Table:
        return true;
    default:
        return false;
    }
}

bool HostLocInfo::IsLocked() const {
    return is_being_used_count > 0;
}

bool HostLocInfo::IsEmpty() const {
    return is_being_used_count == 0 && values.empty();
}

bool HostLocInfo::IsLastUse() const {
    return is_being_used_count == 0 && current_references == 1 && accumulated_uses + 1 == total_uses;
}

void HostLocInfo::SetLastUse() {
    ASSERT(IsLastUse());
    is_set_last_use = true;
}

void HostLocInfo::ReadLock() {
    ASSERT(!is_scratch);
    is_being_used_count++;
}

void HostLocInfo::WriteLock() {
    ASSERT(is_being_used_count == 0);
    is_being_used_count++;
    is_scratch = true;
}

void HostLocInfo::AddArgReference() {
    current_references++;
    ASSERT(accumulated_uses + current_references <= total_uses);
}

void HostLocInfo::ReleaseOne() {
    is_being_used_count--;
    is_scratch = false;

    if (current_references == 0)
        return;

    accumulated_uses++;
    current_references--;

    if (current_references == 0)
        ReleaseAll();
}

void HostLocInfo::ReleaseAll() {
    accumulated_uses += current_references;
    current_references = 0;

    is_set_last_use = false;

    if (total_uses == accumulated_uses) {
        values.clear();
        accumulated_uses = 0;
        total_uses = 0;
        max_bit_width = 0;
    }

    is_being_used_count = 0;
    is_scratch = false;
}

bool HostLocInfo::ContainsValue(const IR::Inst* inst) const {
    return std::find(values.begin(), values.end(), inst) != values.end();
}

size_t HostLocInfo::GetMaxBitWidth() const {
    return max_bit_width;
}

void HostLocInfo::AddValue(IR::Inst* inst) {
    if (is_set_last_use) {
        is_set_last_use = false;
        values.clear();
    }
    values.push_back(inst);
    total_uses += inst->UseCount();
    max_bit_width = std::max(max_bit_width, GetBitWidth(inst->GetType()));
}

void HostLocInfo::EmitVerboseDebuggingOutput(BlockOfCode& code, size_t host_loc_index) const {
    using namespace Xbyak::util;
    for (IR::Inst* value : values) {
        code.mov(code.ABI_PARAM1, rsp);
        code.mov(code.ABI_PARAM2, host_loc_index);
        code.mov(code.ABI_PARAM3, value->GetName());
        code.mov(code.ABI_PARAM4, GetBitWidth(value->GetType()));
        code.CallFunction(PrintVerboseDebuggingOutputLine);
    }
}

IR::Type Argument::GetType() const {
    return value.GetType();
}

bool Argument::IsImmediate() const {
    return value.IsImmediate();
}

bool Argument::IsVoid() const {
    return GetType() == IR::Type::Void;
}

bool Argument::FitsInImmediateU32() const {
    if (!IsImmediate())
        return false;
    const u64 imm = value.GetImmediateAsU64();
    return imm < 0x100000000;
}

bool Argument::FitsInImmediateS32() const {
    if (!IsImmediate())
        return false;
    const s64 imm = static_cast<s64>(value.GetImmediateAsU64());
    return -s64(0x80000000) <= imm && imm <= s64(0x7FFFFFFF);
}

bool Argument::GetImmediateU1() const {
    return value.GetU1();
}

u8 Argument::GetImmediateU8() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x100);
    return u8(imm);
}

u16 Argument::GetImmediateU16() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x10000);
    return u16(imm);
}

u32 Argument::GetImmediateU32() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x100000000);
    return u32(imm);
}

u64 Argument::GetImmediateS32() const {
    ASSERT(FitsInImmediateS32());
    return value.GetImmediateAsU64();
}

u64 Argument::GetImmediateU64() const {
    return value.GetImmediateAsU64();
}

IR::Cond Argument::GetImmediateCond() const {
    ASSERT(IsImmediate() && GetType() == IR::Type::Cond);
    return value.GetCond();
}

IR::AccType Argument::GetImmediateAccType() const {
    ASSERT(IsImmediate() && GetType() == IR::Type::AccType);
    return value.GetAccType();
}

bool Argument::IsInGpr() const {
    if (IsImmediate())
        return false;
    return HostLocIsGPR(*reg_alloc.ValueLocation(value.GetInst()));
}

bool Argument::IsInXmm() const {
    if (IsImmediate())
        return false;
    return HostLocIsXMM(*reg_alloc.ValueLocation(value.GetInst()));
}

bool Argument::IsInMemory() const {
    if (IsImmediate())
        return false;
    return HostLocIsSpill(*reg_alloc.ValueLocation(value.GetInst()));
}

RegAlloc::RegAlloc(BlockOfCode& code, std::vector<HostLoc> gpr_order, std::vector<HostLoc> xmm_order)
        : gpr_order(std::move(gpr_order))
        , xmm_order(std::move(xmm_order))
        , hostloc_info(NonSpillHostLocCount + SpillCount)
        , code(code) {}

RegAlloc::ArgumentInfo RegAlloc::GetArgumentInfo(IR::Inst* inst) {
    ArgumentInfo ret = {Argument{*this}, Argument{*this}, Argument{*this}, Argument{*this}};
    for (size_t i = 0; i < inst->NumArgs(); i++) {
        const IR::Value arg = inst->GetArg(i);
        ret[i].value = arg;
        if (!arg.IsImmediate() && !IsValuelessType(arg.GetType())) {
            const auto loc = ValueLocation(arg.GetInst());
            ASSERT_MSG(loc, "argument must already been defined");
            LocInfo(*loc).AddArgReference();
        }
    }
    return ret;
}

void RegAlloc::RegisterPseudoOperation(IR::Inst* inst, bool no_value) {
    ASSERT(no_value || IsValueLive(inst) || !inst->HasUses());

    for (size_t i = 0; i < inst->NumArgs(); i++) {
        const IR::Value arg = inst->GetArg(i);
        if (!arg.IsImmediate() && !IsValuelessType(arg.GetType())) {
            if (const auto loc = ValueLocation(arg.GetInst())) {
                // May not necessarily have a value (e.g. CMP variant of Sub32).
                LocInfo(*loc).AddArgReference();
            }
        }
    }
}

bool RegAlloc::IsValueLive(IR::Inst* inst) const {
    return !!ValueLocation(inst);
}

Xbyak::Reg64 RegAlloc::UseGpr(Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    return HostLocToReg64(UseImpl(arg.value, gpr_order));
}

Xbyak::Xmm RegAlloc::UseXmm(Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    return HostLocToXmm(UseImpl(arg.value, xmm_order));
}

OpArg RegAlloc::UseOpArg(Argument& arg) {
    return UseGpr(arg);
}

void RegAlloc::Use(Argument& arg, HostLoc host_loc) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    UseImpl(arg.value, {&host_loc, 1});
}

Xbyak::Reg64 RegAlloc::UseScratchGpr(Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    return HostLocToReg64(UseScratchImpl(arg.value, gpr_order));
}

Xbyak::Xmm RegAlloc::UseScratchXmm(Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    return HostLocToXmm(UseScratchImpl(arg.value, xmm_order));
}

void RegAlloc::UseScratch(Argument& arg, HostLoc host_loc) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    UseScratchImpl(arg.value, {&host_loc, 1});
}

std::pair<Xbyak::Xmm, Xbyak::Xmm> RegAlloc::UseXmmForResult(Argument& arg) {
    if (!arg.IsInXmm() || LocInfo(*ValueLocation(arg.value.GetInst())).IsLastUse()) {
        const Xbyak::Xmm reg = UseScratchXmm(arg);
        return {reg, reg};
    }
    const Xbyak::Xmm source = UseXmm(arg);
    return {ScratchXmm(), source};
}

Xbyak::Reg64 RegAlloc::ResultGpr(const IR::Inst* inst) {
    if (inst->GetPinHint() != 0xff) {
        const HostLoc pin = static_cast<HostLoc>(inst->GetPinHint());
        HostLocInfo& info = LocInfo(pin);
        if (info.IsEmpty()) {
            WriteLock(pin);
            return HostLocToReg64(pin);
        }
        if (info.DiesNow()) {
            info.SetReplaced();
            LoseLateStores(pin, false);
            ForgetConstant(pin);
            return HostLocToReg64(pin);
        }
    }
    // An operand's register when nothing reads it later, rather than moving another value out of the way
    if (std::none_of(gpr_order.begin(), gpr_order.end(), [this](HostLoc loc) { return std::as_const(*this).LocInfo(loc).IsEmpty(); })) {
        for (const HostLoc loc : gpr_order) {
            if (HostLocInfo& info = LocInfo(loc); info.IsLocked() && info.DiesNow()) {
                info.SetReplaced();
                LoseLateStores(loc, false);
                ForgetConstant(loc);
                return HostLocToReg64(loc);
            }
        }
    }
    return ScratchGpr();
}

Xbyak::Reg64 RegAlloc::UseScratchResultGpr(const IR::Inst* inst, Argument& arg) {
    if (inst->GetPinHint() != 0xff) {
        const HostLoc pin = static_cast<HostLoc>(inst->GetPinHint());
        HostLocInfo& info = LocInfo(pin);
        const bool reuse = CanReuse(inst, arg);
        const bool here = reuse && ValueLocation(arg.value.GetInst()) == pin;
        if (here || (!reuse && info.IsEmpty())) {
            ASSERT(!arg.allocated);
            arg.allocated = true;
            if (here) {
                info.SetLastUse();
            } else if (arg.IsImmediate()) {
                LoadImmediate(arg.value, pin);
            } else {
                CopyToScratch(GetBitWidth(arg.GetType()), pin, *ValueLocation(arg.value.GetInst()));
            }
            WriteLock(pin);
            return HostLocToReg64(pin);
        }
    }
    return UseScratchGpr(arg);
}

bool RegAlloc::CanReuse(const IR::Inst* inst, const Argument& arg) const {
    if (arg.IsImmediate()) {
        return false;
    }
    const HostLoc loc = *ValueLocation(arg.value.GetInst());
    return HostLocIsGPR(loc) && LocInfo(loc).IsLastUse() && (!IsPinned(loc) || static_cast<std::uint8_t>(loc) == inst->GetPinHint());
}

std::pair<Argument&, Argument&> RegAlloc::CommutativeOperands(const IR::Inst* inst, ArgumentInfo& args) const {
    const bool swap = !args[1].IsImmediate() && !CanReuse(inst, args[0]) && CanReuse(inst, args[1]);
    return {args[swap], args[!swap]};
}

void RegAlloc::DefinePinned(IR::Inst* inst, const Xbyak::Reg64& pinned) {
    DefineValueImpl(inst, HostLocRegIdx(pinned.getIdx()));
}

void RegAlloc::EvictPinned(HostLoc loc) {
    MoveOutOfTheWay(loc);
    LoseLateStores(loc, true);
    ForgetConstant(loc);
}

void RegAlloc::LeavePinned() {
    for (const auto& p : pinned_list) {
        EvictPinned(p.loc);
    }
    leave_pinned = true;
}

void RegAlloc::RestorePinned() {
    if (borrowed && may_fault) {
        code.mov(code.dword[code.r15 + JSO(pinned_in_state)], 0);
    }
    if (pinned_stored || borrowed) {
        for (const auto& [loc, offset, caller_saved] : pinned_list) {
            const u32 bit = u32(1) << static_cast<size_t>(loc);
            if (borrowed & bit) {
                EvictPinned(loc);
            } else if (!pinned_stored || !caller_saved) {
                continue;
            }
            code.mov(HostLocToReg64(loc), code.qword[code.r15 + offset]);
        }
    }
    borrowed = 0;
    pinned_stored = false;
    leave_pinned = false;
}

// x86Sim: an instruction that needs more registers than the pinned ones leave takes one of theirs until it ends: the
// guest register is in the JitState meanwhile, and pinned_in_state says so if the instruction may fault.
void RegAlloc::BorrowPinned() {
    for (const bool with_values : {false, true}) {
        for (auto it = pinned_list.rbegin(); it != pinned_list.rend(); ++it) {  // (the caller-saved ones first)
            const u32 bit = u32(1) << static_cast<size_t>(it->loc);
            if (LocInfo(it->loc).IsLocked() || (borrowed & bit) || static_cast<std::uint8_t>(it->loc) == result_pin ||
                LocInfo(it->loc).IsEmpty() == with_values) {
                continue;
            }
            EvictPinned(it->loc);
            code.mov(code.qword[code.r15 + it->state_offset], HostLocToReg64(it->loc));
            borrowed |= bit;
            if (may_fault) {
                code.mov(code.dword[code.r15 + JSO(pinned_in_state)], borrowed);
            }
            return;
        }
    }
    ASSERT_FALSE("All candidate registers have already been allocated");
}

bool RegAlloc::IsIn(const Argument& arg, const Xbyak::Reg64& reg) const {
    return !arg.IsImmediate() && ValueLocation(arg.value.GetInst()) == HostLocRegIdx(reg.getIdx());
}

void RegAlloc::DefineValue(IR::Inst* inst, const Xbyak::Reg& reg) {
    ASSERT(reg.getKind() == Xbyak::Operand::XMM || reg.getKind() == Xbyak::Operand::REG);
    const auto hostloc = static_cast<HostLoc>(reg.getIdx() + static_cast<size_t>(reg.getKind() == Xbyak::Operand::XMM ? HostLoc::XMM0 : HostLoc::RAX));
    DefineValueImpl(inst, hostloc);
}

void RegAlloc::DefineValue(IR::Inst* inst, Argument& arg) {
    ASSERT(!arg.allocated);
    arg.allocated = true;
    DefineValueImpl(inst, arg.value);
}

void RegAlloc::Release(const Xbyak::Reg& reg) {
    ASSERT(reg.getKind() == Xbyak::Operand::XMM || reg.getKind() == Xbyak::Operand::REG);
    const auto hostloc = static_cast<HostLoc>(reg.getIdx() + static_cast<size_t>(reg.getKind() == Xbyak::Operand::XMM ? HostLoc::XMM0 : HostLoc::RAX));
    LocInfo(hostloc).ReleaseOne();
}

Xbyak::Reg64 RegAlloc::ScratchGpr() {
    return HostLocToReg64(ScratchImpl(gpr_order));
}

Xbyak::Reg64 RegAlloc::ScratchGpr(HostLoc desired_location) {
    return HostLocToReg64(ScratchImpl({&desired_location, 1}));
}

Xbyak::Xmm RegAlloc::ScratchXmm() {
    return HostLocToXmm(ScratchImpl(xmm_order));
}

Xbyak::Xmm RegAlloc::ScratchXmm(HostLoc desired_location) {
    return HostLocToXmm(ScratchImpl({&desired_location, 1}));
}

std::optional<HostLoc> RegAlloc::NearConstant(u64 value) const {
    std::optional<HostLoc> near;
    for (u32 m = constant_mask; m; m &= m - 1) {
        const HostLoc loc = HostLocRegIdx(std::countr_zero(m));
        const u64 d = value - constants[static_cast<size_t>(loc)];
        if (d == 0) {
            return loc;
        }
        if (static_cast<s64>(d) == static_cast<s32>(d)) {
            near = loc;
        }
    }
    return near;
}

void RegAlloc::LoadConstant(HostLoc loc, u64 value) {
    const Xbyak::Reg64 reg = HostLocToReg64(loc);
    if (const auto near = value > 0xFFFF'FFFF ? NearConstant(value) : std::nullopt) {
        LoseLateStores(loc, true);
        if (const s32 d = static_cast<s32>(value - constants[static_cast<size_t>(*near)])) {
            code.lea(reg, code.ptr[HostLocToReg64(*near) + d]);
        } else if (*near != loc) {
            code.mov(reg, HostLocToReg64(*near));
        }
    } else {
        LoadImmediate(IR::Value{value}, loc);
    }
    SetConstant(loc, value);
}

Xbyak::Reg64 RegAlloc::ConstantGpr(u64 value) {
    HostLoc loc;
    if (IsConstantInGpr(value)) {
        loc = *NearConstant(value);
    } else {
        loc = SelectARegister(gpr_order);
        MoveOutOfTheWay(loc);
        LoadConstant(loc, value);
    }
    LocInfo(loc).ReadLock();
    return HostLocToReg64(loc);
}

std::optional<std::pair<Xbyak::Reg64, s32>> RegAlloc::UseNearImmediate(Argument& arg) {
    ASSERT(!arg.allocated && arg.IsImmediate());
    const u64 value = arg.GetImmediateU64();
    const auto loc = NearConstant(value);
    if (!loc) {
        return std::nullopt;
    }
    arg.allocated = true;
    LocInfo(*loc).ReadLock();
    return std::pair{HostLocToReg64(*loc), static_cast<s32>(value - constants[static_cast<size_t>(*loc)])};
}

HostLoc RegAlloc::UseImpl(IR::Value use_value, std::span<const HostLoc> desired_locations) {
    if (use_value.IsImmediate()) {
        if (desired_locations.data() != gpr_order.data()) {
            return LoadImmediate(use_value, ScratchImpl(desired_locations));
        }
        return HostLocRegIdx(ConstantGpr(use_value.GetImmediateAsU64()).getIdx());
    }

    const IR::Inst* use_inst = use_value.GetInst();
    const HostLoc current_location = *ValueLocation(use_inst);
    const size_t max_bit_width = LocInfo(current_location).GetMaxBitWidth();

    // x86Sim: any register will do: a pinned one the value lives in too
    const bool pinned = IsPinned(current_location);
    const bool can_use_current_location = std::find(desired_locations.begin(), desired_locations.end(), current_location) != desired_locations.end()
                                       || (pinned && desired_locations.data() == gpr_order.data());
    if (can_use_current_location) {
        LocInfo(current_location).ReadLock();
        return current_location;
    }

    if (LocInfo(current_location).IsLocked() || pinned) {
        return UseScratchImpl(use_value, desired_locations);
    }

    const HostLoc destination_location = SelectARegister(desired_locations);
    if (max_bit_width > HostLocBitWidth(destination_location)) {
        return UseScratchImpl(use_value, desired_locations);
    } else if (CanExchange(destination_location, current_location)) {
        Exchange(destination_location, current_location);
    } else {
        MoveOutOfTheWay(destination_location);
        Move(destination_location, current_location);
    }
    LocInfo(destination_location).ReadLock();
    return destination_location;
}

HostLoc RegAlloc::UseScratchImpl(IR::Value use_value, std::span<const HostLoc> desired_locations) {
    if (use_value.IsImmediate()) {
        return LoadImmediate(use_value, ScratchImpl(desired_locations));
    }

    const IR::Inst* use_inst = use_value.GetInst();
    const HostLoc current_location = *ValueLocation(use_inst);
    const size_t bit_width = GetBitWidth(use_inst->GetType());

    const bool can_use_current_location = std::find(desired_locations.begin(), desired_locations.end(), current_location) != desired_locations.end();
    if (can_use_current_location && !LocInfo(current_location).IsLocked()) {
        if (!LocInfo(current_location).IsLastUse()) {
            MoveOutOfTheWay(current_location);
        } else {
            LocInfo(current_location).SetLastUse();
        }
        WriteLock(current_location);
        return current_location;
    }

    const HostLoc destination_location = SelectARegister(desired_locations);
    MoveOutOfTheWay(destination_location);
    CopyToScratch(bit_width, destination_location, *ValueLocation(use_inst));  // (BorrowPinned may have moved it)
    WriteLock(destination_location);
    return destination_location;
}

HostLoc RegAlloc::ScratchImpl(std::span<const HostLoc> desired_locations) {
    const HostLoc location = SelectARegister(desired_locations);
    MoveOutOfTheWay(location);
    WriteLock(location);
    return location;
}

void RegAlloc::HostCall(IR::Inst* result_def,
                        std::optional<Argument::copyable_reference> arg0,
                        std::optional<Argument::copyable_reference> arg1,
                        std::optional<Argument::copyable_reference> arg2,
                        std::optional<Argument::copyable_reference> arg3) {
    // x86Sim: mark the A64 block non-persistable (HostCall embeds ASLR-sensitive host pointers).
    if (host_call_flag) {
        *host_call_flag = true;
    }
    constexpr size_t args_count = 4;
    constexpr std::array<HostLoc, args_count> args_hostloc = {ABI_PARAM1, ABI_PARAM2, ABI_PARAM3, ABI_PARAM4};
    const std::array<std::optional<Argument::copyable_reference>, args_count> args = {arg0, arg1, arg2, arg3};

    static const std::vector<HostLoc> other_caller_save = [args_hostloc]() {
        std::vector<HostLoc> ret(ABI_ALL_CALLER_SAVE.begin(), ABI_ALL_CALLER_SAVE.end());

        ret.erase(std::find(ret.begin(), ret.end(), ABI_RETURN));
        for (auto hostloc : args_hostloc) {
            ret.erase(std::find(ret.begin(), ret.end(), hostloc));
        }

        return ret;
    }();

    LeaveState(-1);  // (the callee may change guest registers)
    for (u32 g = late; g; g &= g - 1) {
        const size_t i = static_cast<size_t>(std::countr_zero(g));
        StoreGuest(i, HostLocRegIdx(std::countr_zero(late_stores[i].hosts)));
    }
    late = 0;
    in_host_call = true;  // (SpillRegister: what moves now must survive the call)
    if (!leave_pinned) {
        for (const auto& [loc, offset, caller_saved] : pinned_list) {  // before the arguments: some are parameter registers
            if (caller_saved && !((borrowed >> static_cast<size_t>(loc)) & 1)) {
                code.mov(code.qword[code.r15 + offset], HostLocToReg64(loc));
            }
        }
        pinned_stored = true;
    }
    ScratchGpr(ABI_RETURN);
    if (result_def) {
        DefineValueImpl(result_def, ABI_RETURN);
    }

    for (size_t i = 0; i < args_count; i++) {
        if (args[i] && !args[i]->get().IsVoid()) {
            UseScratch(*args[i], args_hostloc[i]);

            // LLVM puts the burden of zero-extension of 8 and 16 bit values on the caller instead of the callee
            const Xbyak::Reg64 reg = HostLocToReg64(args_hostloc[i]);
            switch (args[i]->get().GetType()) {
            case IR::Type::U8:
                code.movzx(reg.cvt32(), reg.cvt8());
                break;
            case IR::Type::U16:
                code.movzx(reg.cvt32(), reg.cvt16());
                break;
            case IR::Type::U32:
                code.mov(reg.cvt32(), reg.cvt32());
                break;
            default:
                break;  // Nothing needs to be done
            }
        }
    }

    for (size_t i = 0; i < args_count; i++) {
        if (!args[i]) {
            // TODO: Force spill
            ScratchGpr(args_hostloc[i]);
        }
    }

    for (HostLoc caller_saved : other_caller_save) {
        if (!IsPinned(caller_saved)) {
            ScratchImpl({&caller_saved, 1});
        }
    }
    in_host_call = false;
    constant_mask &= pinned;  // (they are loaded again: RestorePinned; LeavePinned forgot theirs)
}

void RegAlloc::AllocStackSpace(size_t stack_space) {
    ASSERT(stack_space < static_cast<size_t>(std::numeric_limits<s32>::max()));
    ASSERT(reserved_stack_space == 0);
    reserved_stack_space = stack_space;
    code.sub(code.rsp, static_cast<u32>(stack_space));
}

void RegAlloc::ReleaseStackSpace(size_t stack_space) {
    ASSERT(stack_space < static_cast<size_t>(std::numeric_limits<s32>::max()));
    ASSERT(reserved_stack_space == stack_space);
    reserved_stack_space = 0;
    code.add(code.rsp, static_cast<u32>(stack_space));
}

static_assert(NonSpillHostLocCount + SpillCount <= 128, "RegAlloc::scope_dirty holds 128 locations");

void RegAlloc::EndOfAllocScope() {
    for (size_t w = 0; w < scope_dirty.size(); w++) {
        for (u64 m = scope_dirty[w]; m; m &= m - 1) {
            hostloc_info[w * 64 + static_cast<size_t>(std::countr_zero(m))].ReleaseAll();
        }
        scope_dirty[w] = 0;
    }
}

void RegAlloc::AssertNoMoreUses() {
    ASSERT(std::all_of(hostloc_info.begin(), hostloc_info.end(), [](const auto& i) { return i.IsEmpty(); }));
}

void RegAlloc::EmitVerboseDebuggingOutput() {
    for (size_t i = 0; i < hostloc_info.size(); i++) {
        hostloc_info[i].EmitVerboseDebuggingOutput(code, i);
    }
}

// How many instructions until one reads the value (kFarUse: that far or more)
constexpr size_t kFarUse = 64;
size_t RegAlloc::NextUse(HostLoc loc) const {
    const HostLocInfo& info = LocInfo(loc);
    size_t n = 0;
    for (auto i = std::next(IR::Block::iterator{const_cast<IR::Inst&>(*current)}); i != block->end() && n < kFarUse; ++i, ++n) {
        for (size_t arg = 0; arg < i->NumArgs(); arg++) {
            if (const IR::Value v = i->GetArg(arg); !v.IsImmediate() && info.ContainsValue(v.GetInst())) {
                return n;
            }
        }
    }
    return kFarUse;
}

std::optional<Xbyak::Reg64> RegAlloc::FindInState(int guest, bool low_word) const {
    for (const HostLoc loc : gpr_order) {
        const InState& s = in_state[static_cast<size_t>(loc)];
        if (s.guest == guest && s.low_word == low_word && !LocInfo(loc).IsLocked()) {
            return HostLocToReg64(loc);
        }
    }
    return std::nullopt;
}

void RegAlloc::LeaveState(int guest) {
    for (InState& s : in_state) {
        if (s.guest == guest || guest < 0) {
            s = {};
        }
    }
    for (size_t i = 0; i < SpillCount; i++) {
        const HostLoc loc = HostLocSpill(i);
        if (spill_in_state[i].guest < 0 || (guest >= 0 && spill_in_state[i].guest != guest)) {
            continue;
        }
        if (!std::as_const(*this).LocInfo(loc).IsEmpty()) {
            const auto free = std::find_if(gpr_order.begin(), gpr_order.end(), [this](HostLoc l) { return std::as_const(*this).LocInfo(l).IsEmpty(); });
            if (guest >= 0 && free != gpr_order.end()) {
                Move(*free, loc);
                in_state[static_cast<size_t>(*free)] = {};
            } else {
                const Xbyak::Address from = SpillToOpArg(loc);
                const bool low_word = spill_in_state[i].low_word;
                spill_in_state[i] = {};
                code.push(code.qword[from.getRegExp()]);
                code.pop(code.qword[SpillToOpArg(loc).getRegExp()]);  // (rsp counts after the pop)
                if (low_word) {
                    code.mov(code.dword[SpillToOpArg(loc).getRegExp() + 4], 0);
                }
            }
        }
        spill_in_state[i] = {};
    }
}

void RegAlloc::StoreGuest(size_t guest, HostLoc from) {
    code.mov(StateAddress(guest), HostLocToReg64(from));
}

void RegAlloc::StoreLate(const Xbyak::Reg64& reg, int guest, const IR::Inst* last_access) {
    late_stores[static_cast<size_t>(guest)] = {static_cast<std::uint16_t>(1 << reg.getIdx()), last_access};
    late |= u32(1) << guest;
}

RegAlloc::LateStores RegAlloc::TakeLateStores() const {
    LateStores result = late_at_access;
    for (u32 g = late; g; g &= g - 1) {
        const int i = std::countr_zero(g);
        result.emplace_back(static_cast<std::uint8_t>(i), static_cast<std::uint8_t>(std::countr_zero(late_stores[static_cast<size_t>(i)].hosts)));
    }
    std::sort(result.begin(), result.end());
    return result;
}

void RegAlloc::LoseLateStores(HostLoc loc, bool now) {
    if (!HostLocIsGPR(loc) || (!late && late_at_access.empty())) {
        return;
    }
    const auto host = static_cast<std::uint8_t>(loc);
    if (now) {
        for (auto it = late_at_access.begin(); it != late_at_access.end();) {
            if (it->second == host) {
                StoreGuest(it->first, loc);
                it = late_at_access.erase(it);
            } else {
                ++it;
            }
        }
    }
    for (u32 g = late; g; g &= g - 1) {
        const size_t i = static_cast<size_t>(std::countr_zero(g));
        LateStore& s = late_stores[i];
        if (!(s.hosts >> host & 1) || (s.hosts &= static_cast<std::uint16_t>(~(1 << host)))) {
            continue;
        }
        late &= ~(u32(1) << i);
        if (!now && s.last_access == current) {
            late_at_access.emplace_back(static_cast<std::uint8_t>(i), host);
        } else {
            StoreGuest(i, loc);
        }
    }
}

HostLoc RegAlloc::SelectARegister(std::span<const HostLoc> desired_locations) {
    // x86Sim: the first free one in the order given (one that does not hold a constant or a guest register first, one
    // with a guest register that would have to be stored last), else the first that is not in use
    std::optional<HostLoc> constant, busy;
    int kept = 3;
    for (const HostLoc loc : desired_locations) {
        const HostLocInfo& info = std::as_const(*this).LocInfo(loc);
        if (info.IsEmpty()) {
            const int keeps = !HostLocIsGPR(loc) ? 0 : HoldsLateStore(loc) ? 2 : HoldsConstant(loc) || in_state[static_cast<size_t>(loc)].guest >= 0 ? 1 : 0;
            if (keeps == 0) {
                return loc;
            }
            if (keeps < kept) {
                constant = loc;
                kept = keeps;
            }
        } else if (!info.IsLocked()) {
            busy = busy.value_or(loc);
        }
    }
    if (!constant && busy && desired_locations.data() == gpr_order.data()) {
        // The one that costs least to have again: not an operand of this instruction, then one that is in the JitState
        // too, then the one read last
        size_t best = 0;
        for (const HostLoc loc : desired_locations) {
            const HostLocInfo& info = std::as_const(*this).LocInfo(loc);
            if (info.IsLocked()) {
                continue;
            }
            const size_t n = info.IsOperand() ? 1 : 2 + NextUse(loc) + (in_state[static_cast<size_t>(loc)].guest >= 0 ? kFarUse : 0);
            if (n > best) {
                best = n;
                busy = loc;
            }
        }
    }
    if (!constant && !busy && desired_locations.data() == gpr_order.data()) {  // a borrowed one that is free again, else one more
        for (int i = 0; i < 2; i++) {
            for (u32 m = borrowed; m; m &= m - 1) {
                if (const HostLoc loc = HostLocRegIdx(std::countr_zero(m)); std::as_const(*this).LocInfo(loc).IsEmpty()) {
                    return loc;
                }
            }
            BorrowPinned();
        }
    }
    ASSERT_MSG(constant || busy, "All candidate registers have already been allocated");
    return constant ? *constant : *busy;
}

std::optional<HostLoc> RegAlloc::ValueLocation(const IR::Inst* value) const {
    // x86Sim: the location it was last found in first (a value is in at most one location, so a hit is the answer);
    // the search went through up to 96 locations for every argument of every instruction (~5% of translating).
    if (const size_t hint = value->GetLocationHint(); hint < hostloc_info.size() && hostloc_info[hint].ContainsValue(value)) {
        return static_cast<HostLoc>(hint);
    }
    for (size_t i = 0; i < hostloc_info.size(); i++) {
        if (hostloc_info[i].ContainsValue(value)) {
            value->SetLocationHint(static_cast<std::uint8_t>(i));
            return static_cast<HostLoc>(i);
        }
    }

    return std::nullopt;
}

void RegAlloc::DefineValueImpl(IR::Inst* def_inst, HostLoc host_loc) {
    // x86Sim: a debug check: it searched all 96 locations for nothing on every definition (~4% of translating)
#ifndef NDEBUG
    ASSERT_MSG(!ValueLocation(def_inst), "def_inst has already been defined");
#endif
    LocInfo(host_loc).AddValue(def_inst);
    def_inst->SetLocationHint(static_cast<std::uint8_t>(host_loc));
}

void RegAlloc::DefineValueImpl(IR::Inst* def_inst, const IR::Value& use_inst) {
#ifndef NDEBUG
    ASSERT_MSG(!ValueLocation(def_inst), "def_inst has already been defined");
#endif

    if (use_inst.IsImmediate()) {
        const HostLoc location = ScratchImpl(gpr_order);
        DefineValueImpl(def_inst, location);
        LoadConstant(location, use_inst.GetImmediateAsU64());
        return;
    }

    const auto location = ValueLocation(use_inst.GetInst());
    ASSERT_MSG(location, "use_inst must already be defined");
    DefineValueImpl(def_inst, *location);
}

HostLoc RegAlloc::LoadImmediate(IR::Value imm, HostLoc host_loc) {
    ASSERT_MSG(imm.IsImmediate(), "imm is not an immediate");

    if (HostLocIsGPR(host_loc)) {
        LoseLateStores(host_loc, true);
        const Xbyak::Reg64 reg = HostLocToReg64(host_loc);
        const u64 imm_value = imm.GetImmediateAsU64();
        if (imm_value == 0 && !preserve_flags) {
            code.xor_(reg.cvt32(), reg.cvt32());
        } else if (imm_value <= 0xFFFF'FFFF) {
            code.mov(reg.cvt32(), static_cast<u32>(imm_value));
        } else {
            code.mov(reg, imm_value);
        }
        return host_loc;
    }

    if (HostLocIsXMM(host_loc)) {
        const Xbyak::Xmm reg = HostLocToXmm(host_loc);
        const u64 imm_value = imm.GetImmediateAsU64();
        if (imm_value == 0) {
            MAYBE_AVX(xorps, reg, reg);
        } else {
            MAYBE_AVX(movaps, reg, code.Const(code.xword, imm_value));
        }
        return host_loc;
    }

    UNREACHABLE();
}

void RegAlloc::Move(HostLoc to, HostLoc from) {
    const size_t bit_width = LocInfo(from).GetMaxBitWidth();

    ASSERT(LocInfo(to).IsEmpty() && !LocInfo(from).IsLocked());
    ASSERT(bit_width <= HostLocBitWidth(to));

    if (LocInfo(from).IsEmpty()) {
        return;
    }
    ForgetConstant(to);

    if (HostLocIsSpill(to)) {
        InState& s = spill_in_state[SpillIndex(to)];
        s = HostLocIsGPR(from) ? in_state[static_cast<size_t>(from)] : InState{};
        if (s.guest < 0) {
            EmitMove(bit_width, to, from);
        }
    } else {
        EmitMove(bit_width, to, from);
        if (HostLocIsGPR(to)) {
            in_state[static_cast<size_t>(to)] = HostLocIsSpill(from) ? spill_in_state[SpillIndex(from)] : HostLocIsGPR(from) ? in_state[static_cast<size_t>(from)] : InState{};
        }
    }

    LocInfo(to) = std::exchange(LocInfo(from), {});
}

void RegAlloc::CopyToScratch(size_t bit_width, HostLoc to, HostLoc from) {
    ASSERT(LocInfo(to).IsEmpty() && !LocInfo(from).IsEmpty());

    EmitMove(bit_width, to, from);
}

void RegAlloc::Exchange(HostLoc a, HostLoc b) {
    ASSERT(!LocInfo(a).IsLocked() && !LocInfo(b).IsLocked());
    ASSERT(LocInfo(a).GetMaxBitWidth() <= HostLocBitWidth(b));
    ASSERT(LocInfo(b).GetMaxBitWidth() <= HostLocBitWidth(a));

    if (LocInfo(a).IsEmpty()) {
        Move(a, b);
        return;
    }

    if (LocInfo(b).IsEmpty()) {
        Move(b, a);
        return;
    }

    EmitExchange(a, b);
    const InState in_a = in_state[static_cast<size_t>(a)], in_b = in_state[static_cast<size_t>(b)];
    ForgetConstant(a);
    ForgetConstant(b);
    in_state[static_cast<size_t>(a)] = in_b;
    in_state[static_cast<size_t>(b)] = in_a;

    std::swap(LocInfo(a), LocInfo(b));
}

void RegAlloc::MoveOutOfTheWay(HostLoc reg) {
    ASSERT(!LocInfo(reg).IsLocked());
    if (!LocInfo(reg).IsEmpty()) {
        SpillRegister(reg);
    }
}

void RegAlloc::SpillRegister(HostLoc loc) {
    ASSERT_MSG(HostLocIsRegister(loc), "Only registers can be spilled");
    ASSERT_MSG(!LocInfo(loc).IsEmpty(), "There is no need to spill unoccupied registers");
    ASSERT_MSG(!LocInfo(loc).IsLocked(), "Registers that have been allocated must not be spilt");

    // x86Sim Perf 5: a value that has to make room goes to a free callee-saved register of the block's order (never
    // displaced by a HostCall, so it does not bounce), else, outside a HostCall, to any free one of its kind, before a
    // stack slot. Upstream always spilled to the stack: translated code used ~6 of the 14 allocatable GPRs, with a
    // store + reload around every scratch use of a value that is still needed (3% of the image's instructions address
    // spill slots).
    std::optional<HostLoc> to;
    for (const HostLoc r : HostLocIsGPR(loc) ? gpr_order : xmm_order) {
        const bool callee_saved = r == HostLoc::RBX || r == HostLoc::RBP || r == HostLoc::R12 || r == HostLoc::R13 || r == HostLoc::R14;
        if (r != loc && LocInfo(r).IsEmpty() && (callee_saved || (!to && !in_host_call))) {
            to = r;
            if (callee_saved) {
                break;
            }
        }
    }
    if (to) {
        Move(*to, loc);
        return;
    }

    const HostLoc new_loc = FindFreeSpill();
    Move(new_loc, loc);
}

HostLoc RegAlloc::FindFreeSpill() const {
    for (size_t i = static_cast<size_t>(HostLoc::FirstSpill); i < hostloc_info.size(); i++) {
        const auto loc = static_cast<HostLoc>(i);
        if (LocInfo(loc).IsEmpty()) {
            return loc;
        }
    }

    ASSERT_FALSE("All spill locations are full");
}

HostLocInfo& RegAlloc::LocInfo(HostLoc loc) {
    ASSERT(loc != HostLoc::RSP && loc != HostLoc::R15);
    const size_t i = static_cast<size_t>(loc);
    scope_dirty[i / 64] |= u64(1) << (i % 64);
    return hostloc_info[i];
}

const HostLocInfo& RegAlloc::LocInfo(HostLoc loc) const {
    ASSERT(loc != HostLoc::RSP && loc != HostLoc::R15);
    return hostloc_info[static_cast<size_t>(loc)];
}

void RegAlloc::EmitMove(size_t bit_width, HostLoc to, HostLoc from) {
    if (HostLocIsSpill(from) && spill_in_state[SpillIndex(from)].low_word) {
        bit_width = std::min<size_t>(bit_width, 32);
    }
    if (HostLocIsGPR(to)) {
        LoseLateStores(to, true);
        for (u32 g = HostLocIsGPR(from) && bit_width == 64 ? late : 0; g; g &= g - 1) {
            if (auto& hosts = late_stores[static_cast<size_t>(std::countr_zero(g))].hosts; hosts >> static_cast<size_t>(from) & 1) {
                hosts |= static_cast<std::uint16_t>(1 << static_cast<size_t>(to));
            }
        }
    }
    if (HostLocIsXMM(to) && HostLocIsXMM(from)) {
        MAYBE_AVX(movaps, HostLocToXmm(to), HostLocToXmm(from));
    } else if (HostLocIsGPR(to) && HostLocIsGPR(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            code.mov(HostLocToReg64(to), HostLocToReg64(from));
        } else {
            code.mov(HostLocToReg64(to).cvt32(), HostLocToReg64(from).cvt32());
        }
    } else if (HostLocIsXMM(to) && HostLocIsGPR(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            MAYBE_AVX(movq, HostLocToXmm(to), HostLocToReg64(from));
        } else {
            MAYBE_AVX(movd, HostLocToXmm(to), HostLocToReg64(from).cvt32());
        }
    } else if (HostLocIsGPR(to) && HostLocIsXMM(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            MAYBE_AVX(movq, HostLocToReg64(to), HostLocToXmm(from));
        } else {
            MAYBE_AVX(movd, HostLocToReg64(to).cvt32(), HostLocToXmm(from));
        }
    } else if (HostLocIsXMM(to) && HostLocIsSpill(from)) {
        const Xbyak::Address spill_addr = SpillToOpArg(from);
        ASSERT(spill_addr.getBit() >= bit_width);
        switch (bit_width) {
        case 128:
            MAYBE_AVX(movaps, HostLocToXmm(to), spill_addr);
            break;
        case 64:
            MAYBE_AVX(movsd, HostLocToXmm(to), spill_addr);
            break;
        case 32:
        case 16:
        case 8:
            MAYBE_AVX(movss, HostLocToXmm(to), spill_addr);
            break;
        default:
            UNREACHABLE();
        }
    } else if (HostLocIsSpill(to) && HostLocIsXMM(from)) {
        const Xbyak::Address spill_addr = SpillToOpArg(to);
        ASSERT(spill_addr.getBit() >= bit_width);
        switch (bit_width) {
        case 128:
            MAYBE_AVX(movaps, spill_addr, HostLocToXmm(from));
            break;
        case 64:
            MAYBE_AVX(movsd, spill_addr, HostLocToXmm(from));
            break;
        case 32:
        case 16:
        case 8:
            MAYBE_AVX(movss, spill_addr, HostLocToXmm(from));
            break;
        default:
            UNREACHABLE();
        }
    } else if (HostLocIsGPR(to) && HostLocIsSpill(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            code.mov(HostLocToReg64(to), SpillToOpArg(from));
        } else {
            code.mov(HostLocToReg64(to).cvt32(), SpillToOpArg(from));
        }
    } else if (HostLocIsSpill(to) && HostLocIsGPR(from)) {
        ASSERT(bit_width != 128);
        if (bit_width == 64) {
            code.mov(SpillToOpArg(to), HostLocToReg64(from));
        } else {
            code.mov(SpillToOpArg(to), HostLocToReg64(from).cvt32());
        }
    } else {
        ASSERT_FALSE("Invalid RegAlloc::EmitMove");
    }
}

void RegAlloc::EmitExchange(HostLoc a, HostLoc b) {
    if (HostLocIsGPR(a) && HostLocIsGPR(b)) {
        LoseLateStores(a, true);
        LoseLateStores(b, true);
        code.xchg(HostLocToReg64(a), HostLocToReg64(b));
    } else if (HostLocIsXMM(a) && HostLocIsXMM(b)) {
        ASSERT_FALSE("Check your code: Exchanging XMM registers is unnecessary");
    } else {
        ASSERT_FALSE("Invalid RegAlloc::EmitExchange");
    }
}

Xbyak::Address RegAlloc::SpillToOpArg(HostLoc loc) {
    ASSERT(HostLocIsSpill(loc));

    size_t i = static_cast<size_t>(loc) - static_cast<size_t>(HostLoc::FirstSpill);
    ASSERT_MSG(i < SpillCount, "Spill index greater than number of available spill locations");

    using namespace Xbyak::util;
    if (const InState& s = spill_in_state[i]; s.guest >= 0) {
        return xword[r15 + state_offset + static_cast<std::ptrdiff_t>(sizeof(u64)) * s.guest];
    }
    return xword[rsp + reserved_stack_space + ABI_SHADOW_SPACE + offsetof(StackLayout, spill) + i * sizeof(StackLayout::spill[0])];
}

}  // namespace Dynarmic::Backend::X64
