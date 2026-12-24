/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <cstring>
#include <initializer_list>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ostream.h>
#include <mcl/scope_exit.hpp>
#include <mcl/type_traits/integer_of_size.hpp>
#include <xbyak/xbyak.h>
#include <Zydis/Zydis.h>

#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/basic_block.h"

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64_memory.h"
#include "dynarmic/backend/x64/exclusive_monitor_friend.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/common/spin_lock_x64.h"
#include "dynarmic/common/x64_disassemble.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

void A64EmitX64::GenMemory128Accessors() {
    code.align();
    memory_read_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    Devirtualize<&A64::UserCallbacks::MemoryRead128>(conf.callbacks).EmitCallWithReturnPointer(code, [&](Xbyak::Reg64 return_value_ptr, [[maybe_unused]] RegList args) {
        code.mov(code.ABI_PARAM3, code.ABI_PARAM2);
        code.sub(rsp, 8 + 16 + ABI_SHADOW_SPACE);
        code.lea(return_value_ptr, ptr[rsp + ABI_SHADOW_SPACE]);
    });
    code.movups(xmm1, xword[code.ABI_RETURN]);
    code.add(rsp, 8 + 16 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    Devirtualize<&A64::UserCallbacks::MemoryRead128>(conf.callbacks).EmitCall(code);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(xmm1, code.ABI_RETURN);
        code.pinsrq(xmm1, code.ABI_RETURN2, 1);
    } else {
        code.movq(xmm1, code.ABI_RETURN);
        code.movq(xmm2, code.ABI_RETURN2);
        code.punpcklqdq(xmm1, xmm2);
    }
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_read_128, code.getCurr(), "a64_memory_read_128");

    code.align();
    memory_write_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    code.sub(rsp, 8 + 16 + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
    code.movaps(xword[code.ABI_PARAM3], xmm1);
    Devirtualize<&A64::UserCallbacks::MemoryWrite128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8 + 16 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(code.ABI_PARAM3, xmm1);
        code.pextrq(code.ABI_PARAM4, xmm1, 1);
    } else {
        code.movq(code.ABI_PARAM3, xmm1);
        code.punpckhqdq(xmm1, xmm1);
        code.movq(code.ABI_PARAM4, xmm1);
    }
    Devirtualize<&A64::UserCallbacks::MemoryWrite128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_write_128, code.getCurr(), "a64_memory_write_128");

    code.align();
    memory_exclusive_write_128 = code.getCurr<void (*)()>();
#ifdef _WIN32
    code.sub(rsp, 8 + 32 + ABI_SHADOW_SPACE);
    code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
    code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 16]);
    code.movaps(xword[code.ABI_PARAM3], xmm1);
    code.movaps(xword[code.ABI_PARAM4], xmm2);
    Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8 + 32 + ABI_SHADOW_SPACE);
#else
    code.sub(rsp, 8);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.movq(code.ABI_PARAM3, xmm1);
        code.pextrq(code.ABI_PARAM4, xmm1, 1);
        code.movq(code.ABI_PARAM5, xmm2);
        code.pextrq(code.ABI_PARAM6, xmm2, 1);
    } else {
        code.movq(code.ABI_PARAM3, xmm1);
        code.punpckhqdq(xmm1, xmm1);
        code.movq(code.ABI_PARAM4, xmm1);
        code.movq(code.ABI_PARAM5, xmm2);
        code.punpckhqdq(xmm2, xmm2);
        code.movq(code.ABI_PARAM6, xmm2);
    }
    Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive128>(conf.callbacks).EmitCall(code);
    code.add(rsp, 8);
#endif
    code.ret();
    PerfMapRegister(memory_exclusive_write_128, code.getCurr(), "a64_memory_exclusive_write_128");
}

// x86Sim: address folding. An address computed only for plain (not ordered, not exclusive) fastmem loads and stores
// becomes part of each access: [base + index * scale + disp] (LDR/STR/LDP/STP with an offset or a register were an lea,
// or a shift and an lea, before the access). An access keeps its base in argument 1 and gets its index as argument 0,
// scale and disp are in ctx.folded, and the instructions that computed the address are gone. Only with unchecked fastmem
// (no inline range check on the address) outside checked blocks. A fault of such an access is fixed up by
// FaultAdjust. X86SIM_A64_FOLD=0: off.
void A64EmitX64::FoldAddresses(A64EmitContext& ctx) {
    ctx.folded.clear();
    static const bool enabled = [] { const char* e = std::getenv("X86SIM_A64_FOLD"); return !e || std::atoi(e) != 0; }();
    if (!enabled || !FastmemUnchecked(conf) || !exception_handler.SupportsFastmem() || ctx.checked_memory || conf.check_halt_on_memory_access ||
        conf.page_table) {
        return;
    }
    ctx.can_fold = true;
    auto& accesses = ctx.folded;
    for (auto& inst : ctx.block) {
        size_t acc;
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64ReadMemory8:
        case IR::Opcode::A64ReadMemory16:
        case IR::Opcode::A64ReadMemory32:
        case IR::Opcode::A64ReadMemory64:
        case IR::Opcode::A64ReadMemory128:
            acc = 2;
            break;
        case IR::Opcode::A64WriteMemory8:
        case IR::Opcode::A64WriteMemory16:
        case IR::Opcode::A64WriteMemory32:
        case IR::Opcode::A64WriteMemory64:
        case IR::Opcode::A64WriteMemory128:
            acc = 3;
            break;
        default:
            continue;
        }
        if (inst.GetArg(1).IsImmediate() || IsOrdered(inst.GetArg(acc).GetAccType()) || (!do_not_fastmem.empty() && !ShouldFastmem(ctx, &inst))) {
            continue;
        }
        accesses.push_back({&inst, 0, 0});
    }

    // Takes the instruction that computes the base (arg 1) or the index (arg 0) of an access into the access
    const auto fold = [](FoldedAddress& f, size_t arg, bool apply) {
        const IR::Inst* node = f.inst->GetArg(arg).GetInst();
        const bool shift = node->GetOpcode() == IR::Opcode::LogicalShiftLeft64;
        if (shift) {  // an index, or a base that can change places with an unscaled index
            const IR::Value amount = node->GetArg(1);
            if (f.scale != 1 || node->GetArg(0).IsImmediate() || !amount.IsImmediate() || amount.GetU8() < 1 || amount.GetU8() > 3) {
                return false;
            }
            if (apply) {
                if (arg == 1) {
                    const IR::Value index = f.inst->GetArg(0);
                    f.inst->SetArg(1, index);
                }
                f.inst->SetArg(0, node->GetArg(0));
                f.scale = 1 << amount.GetU8();
            }
            return true;
        }
        if (node->GetOpcode() != IR::Opcode::Add64 || node->HasAssociatedPseudoOperation() || node->GetArg(0).IsImmediate() ||
            !node->GetArg(2).IsImmediate() || node->GetArg(2).GetU1()) {
            return false;
        }
        if (node->GetArg(1).IsImmediate()) {
            const u64 imm = node->GetArg(1).GetU64();
            const s64 disp = static_cast<s64>(f.disp + imm * static_cast<u64>(arg == 1 ? 1 : f.scale));
            if (static_cast<s64>(imm) != static_cast<s32>(imm) || disp != static_cast<s32>(disp)) {
                return false;
            }
            if (apply) {
                f.disp = static_cast<s32>(disp);
                f.inst->SetArg(arg, node->GetArg(0));
            }
            return true;
        }
        if (arg != 1 || f.scale != 0) {
            return false;
        }
        if (apply) {
            f.scale = 1;
            f.inst->SetArg(0, node->GetArg(1));
            f.inst->SetArg(1, node->GetArg(0));
        }
        return true;
    };

    // ... when that is all it is used for (its uses by the accesses that can take it, counted, are its uses), until
    // nothing changes: an address is up to three instructions (a shift, the index, an offset)
    std::vector<std::pair<IR::Inst*, size_t>>& uses = fold_scratch;
    const auto uses_of = [&uses](const IR::Inst* node) {
        return std::find_if(uses.begin(), uses.end(), [node](const auto& u) { return u.first == node; });
    };
    for (bool changed = true; changed;) {
        changed = false;
        uses.clear();
        for (auto& f : accesses) {
            for (const size_t arg : {1, 0}) {
                if ((arg == 0 && f.scale == 0) || !fold(f, arg, false)) {
                    continue;
                }
                IR::Inst* const node = f.inst->GetArg(arg).GetInst();
                if (const auto it = uses_of(node); it != uses.end()) {
                    it->second++;
                } else {
                    uses.emplace_back(node, 1);
                }
            }
        }
        std::erase_if(uses, [](const auto& u) { return u.second != u.first->UseCount(); });
        for (auto& f : accesses) {
            for (const size_t arg : {1, 0}) {
                if ((arg == 0 && f.scale == 0) || uses_of(f.inst->GetArg(arg).GetInst()) == uses.end() || !fold(f, arg, false)) {
                    continue;
                }
                fold(f, arg, true);
                changed = true;
            }
        }
        for (const auto& [node, n] : uses) {
            if (!node->HasUses()) {
                node->ClearArgs();
                ctx.block.Instructions().erase(*node);
            }
        }
    }
    SinkPinnedAdds(ctx);
    std::erase_if(accesses, [](const FoldedAddress& f) { return f.scale == 0 && f.disp == 0; });
}

// x86Sim: sign extensions and moves to a vector register that a load can do. A sign extension has to follow its load: a
// value that is moved out of the way before that keeps only the bits its type has.
void A64EmitX64::PlanLoads(A64EmitContext& ctx) {
    using Op = IR::Opcode;
    using LoadAs = IR::Inst::LoadAs;
    if (!ctx.can_fold || !do_not_fastmem.empty()) {
        return;
    }
    const auto load = [](const IR::Value& v) -> IR::Inst* {
        IR::Inst* const read = v.IsImmediate() ? nullptr : v.GetInst();
        return read && read->IsSharedMemoryRead() && read->UseCount() == 1 && !IsOrdered(read->GetArg(2).GetAccType()) ? read : nullptr;
    };
    const IR::Inst* prev = nullptr;
    for (auto& inst : ctx.block) {
        switch (inst.GetOpcode()) {
        case Op::SignExtendByteToWord:
        case Op::SignExtendHalfToWord:
        case Op::SignExtendByteToLong:
        case Op::SignExtendHalfToLong:
        case Op::SignExtendWordToLong:
            if (IR::Inst* const read = load(inst.GetArg(0)); read && read == prev) {
                read->SetLoadAs(inst.GetType() == IR::Type::U32 ? LoadAs::Sext32 : LoadAs::Sext64);
            }
            break;
        case Op::ZeroExtendLongToQuad: {
            IR::Value v = inst.GetArg(0);
            if (!v.IsImmediate() && v.GetInst()->GetOpcode() == Op::ZeroExtendWordToLong && v.GetInst()->UseCount() == 1) {
                v = v.GetInst()->GetArg(0);
            }
            if (IR::Inst* const read = load(v); read && (read->GetType() == IR::Type::U32 || read->GetType() == IR::Type::U64)) {
                read->SetLoadAs(LoadAs::Xmm);
            }
            break;
        }
        default:
            break;
        }
        prev = &inst;
    }
}

void A64EmitX64::PlanLateStores(A64EmitContext& ctx) {
    using Op = IR::Opcode;
    if (!ctx.can_fold || !do_not_fastmem.empty()) {
        return;
    }
    // Backwards: the registers that are written again before anything but a plain access can see them, and per register the
    // last such access before that write
    u32 replaced = 0;
    std::array<const IR::Inst*, 31> last_access;
    const auto reg = [](const IR::Inst& inst) { return static_cast<size_t>(inst.GetArg(0).GetA64RegRef()); };
    for (auto it = ctx.block.end(); it != ctx.block.begin();) {
        const IR::Inst& inst = *--it;
        switch (inst.GetOpcode()) {
        case Op::A64SetW:
        case Op::A64SetX: {
            const size_t r = reg(inst);
            if (PinnedHost(static_cast<int>(r))) {
                break;
            }
            if (inst.HasBackendFlag(IR::Inst::kOnState)) {
                replaced &= ~(u32(1) << r);  // (it reads the register too)
                break;
            }
            if ((replaced >> r & 1) && last_access[r]) {
                inst.SetBackendFlag(IR::Inst::kStoreLate);
                ctx.late_stores.push_back(last_access[r]);
            }
            replaced |= u32(1) << r;
            last_access[r] = nullptr;
            break;
        }
        case Op::A64GetW:
        case Op::A64GetX:
            replaced &= ~(u32(1) << reg(inst));
            break;
        case Op::A64SetS:
        case Op::A64SetD:
        case Op::A64SetQ:
        case Op::A64SetSP:
        case Op::A64SetNZCV:
        case Op::A64SetNZCVRaw:
        case Op::A64SetNZCVIf:
        case Op::A64SetCheckBit:
        case Op::A64PushReturn:
            break;
        default:
            if (inst.IsSharedMemoryReadOrWrite()) {
                for (size_t r = 0; r < last_access.size(); r++) {
                    if ((replaced >> r & 1) && !last_access[r]) {
                        last_access[r] = &inst;
                    }
                }
            } else if (inst.MayHaveSideEffects()) {
                replaced = 0;
            }
            break;
        }
    }
    std::reverse(ctx.late_stores.begin(), ctx.late_stores.end());
}

bool A64EmitX64::StoresLate(A64EmitContext& ctx, IR::Inst* inst, Argument& value, int guest) {
    if (!inst->HasBackendFlag(IR::Inst::kStoreLate)) {
        return false;
    }
    const IR::Inst* const last_access = ctx.late_stores[ctx.next_late_store++];
    if (!value.IsInGpr() || (inst->GetOpcode() == IR::Opcode::A64SetW && !EmitContext::IsZeroExtended32(inst->GetArg(1)))) {
        return false;
    }
    ctx.reg_alloc.StoreLate(ctx.reg_alloc.UseGpr(value), guest, last_access);
    return true;
}

// The site of an unchecked access that ends here
void A64EmitX64::AddFastmemSite(A64EmitContext& ctx, u64 location, const void* fallback) {
    if (auto stores = ctx.reg_alloc.TakeLateStores(); !stores.empty()) {
        ctx.late_sites.push_back({location, mcl::bit_cast<u64>(fallback), std::move(stores)});
        return;
    }
    fastmem_patch_info.emplace(location, FastmemPatchInfo{mcl::bit_cast<u64>(code.getCurr()), mcl::bit_cast<u64>(fallback)});
}

void A64EmitX64::EmitLateRecords(A64EmitContext& ctx) {
    std::vector<u64> records(ctx.late_sites.size());
    for (size_t i = 0; i < records.size(); i++) {
        const auto& site = ctx.late_sites[i];
        const auto same = std::find_if(ctx.late_sites.begin(), ctx.late_sites.begin() + static_cast<std::ptrdiff_t>(i), [&](const auto& s) { return s.stores == site.stores; });
        records[i] = records[static_cast<size_t>(same - ctx.late_sites.begin())];
        if (!records[i]) {
            records[i] = code.getCurr<u64>();
            code.db(kLateRecord);
            code.db(static_cast<int>(site.stores.size()));
            for (const auto& [guest, host] : site.stores) {
                code.db(guest);
                code.db(host);
            }
        }
        fastmem_patch_info.emplace(site.location, FastmemPatchInfo{records[i], site.fallback});
    }
}

// x86Sim: a pre-index access ([sp, #-48]!) computes the address first and writes it to the register after the access
// (which may fault). When that register is pinned and only accesses use the new address before the write, they become
// [old + disp] and the sum moves to the write: one LEA of the pinned register instead of one of another and two copies.
void A64EmitX64::SinkPinnedAdds(A64EmitContext& ctx) {
    for (auto write = ctx.block.begin(); write != ctx.block.end(); ++write) {
        const bool sp = write->GetOpcode() == IR::Opcode::A64SetSP;
        if ((!sp && write->GetOpcode() != IR::Opcode::A64SetX) || !PinnedHost(sp ? 31 : static_cast<int>(write->GetArg(0).GetA64RegRef()))) {
            continue;
        }
        const IR::Value value = write->GetArg(sp ? 0 : 1);
        if (value.IsImmediate()) {
            continue;
        }
        IR::Inst* const add = value.GetInst();
        if (add->GetOpcode() != IR::Opcode::Add64 || add->HasAssociatedPseudoOperation() || add->GetArg(0).IsImmediate() || !add->GetArg(1).IsImmediate() ||
            !add->GetArg(2).IsImmediate() || add->GetArg(2).GetU1()) {
            continue;
        }
        const s64 imm = static_cast<s64>(add->GetArg(1).GetU64());
        const auto new_disp = [&](const FoldedAddress& f) { return s64{f.disp} + imm; };
        const auto uses = [add](const IR::Inst& inst, size_t i) { return !inst.GetArg(i).IsImmediate() && inst.GetArg(i).GetInst() == add; };

        // Backwards from the write to the sum: its uses there
        auto it = write;
        const auto access_of = [&ctx](const IR::Inst& inst) {
            return std::find_if(ctx.folded.rbegin(), ctx.folded.rend(), [&](const FoldedAddress& f) { return f.inst == &inst; });
        };
        bool only_accesses = imm == static_cast<s32>(imm), any = false;
        while (only_accesses && it != ctx.block.begin() && &*--it != add) {
            for (size_t i = 0; i < it->NumArgs(); i++) {
                if (!uses(*it, i)) {
                    continue;
                }
                const auto access = access_of(*it);
                only_accesses = i == 1 && access != ctx.folded.rend() && new_disp(*access) == static_cast<s32>(new_disp(*access));
                any = true;
            }
        }
        if (!only_accesses || !any || &*it != add) {
            continue;
        }
        for (; it != write; ++it) {
            if (it->NumArgs() > 1 && uses(*it, 1)) {
                const auto access = access_of(*it);
                access->disp = static_cast<s32>(new_disp(*access));
                it->SetArg(1, add->GetArg(0));
            }
        }
        ctx.block.Instructions().erase(*add);
        ctx.block.Instructions().insert_before(write, add);
    }
}

Xbyak::Reg64 A64EmitX64::UseAddress(A64EmitContext& ctx, Argument& address, bool ordered, FoldedAddress& near_constant, const FoldedAddress*& folded) {
    if (address.IsImmediate() && ctx.can_fold && !ordered) {
        if (const auto near = ctx.reg_alloc.UseNearImmediate(address)) {
            if (near->second != 0) {
                near_constant.disp = near->second;
                folded = &near_constant;
            }
            return near->first;
        }
    }
    return ctx.reg_alloc.UseGpr(address);
}

Xbyak::RegExp A64EmitX64::FoldedOffset(A64EmitContext& ctx, RegAlloc::ArgumentInfo& args, const FoldedAddress* folded) {
    if (!folded) {
        return {};
    }
    return folded->scale ? ctx.reg_alloc.UseGpr(args[0]) * folded->scale + folded->disp : Xbyak::RegExp{static_cast<size_t>(s64{folded->disp})};
}

// x86Sim: see FaultAdjust. Entered by the fallback's ret with [rsp] = the register's value and [rsp + 8] = the
// access's resume rip.
void A64EmitX64::GenFoldedRestore() {
    for (int i = 0; i < static_cast<int>(folded_restore.size()); i++) {
        code.align();
        folded_restore[i] = code.getCurr<u64>();
        code.pop(Xbyak::Reg64{i});
        code.ret();
    }
    for (int i = 0; i < 16; i++) {
        if (i != 4 && i != 15) {
            const Xbyak::Reg64 reg{i};
            const auto finish = [&](size_t from, size_t to, const Xbyak::Reg& dest, const Xbyak::Reg& source) {
                load_finish[LoadFinishIndex(from, to, i)] = code.getCurr<u64>();
                from == 32 ? code.movsxd(dest.cvt64(), source) : code.movsx(dest, source);
                code.ret(8);
            };
            finish(8, 32, reg.cvt32(), reg.cvt8());
            finish(8, 64, reg, reg.cvt8());
            finish(16, 32, reg.cvt32(), reg.cvt16());
            finish(16, 64, reg, reg.cvt16());
            finish(32, 64, reg, reg.cvt32());
        }
        load_finish_xmm[static_cast<size_t>(i)] = code.getCurr<u64>();
        code.movq(Xbyak::Xmm{i}, rdx);
        code.pop(rdx);
        code.ret();
    }
}

void A64EmitX64::GenPinnedAccessors() {
    for (const bool store : {true, false}) {
        code.align();
        (store ? pinned_store : pinned_load) = code.getCurr<const void*>();
        for (size_t i = 0; i < kPinnedHosts.size(); i++) {
            if (const int g = PinnedGuest(conf, i); g >= 0) {
                const Xbyak::Reg host = HostLocToReg64(kPinnedHosts[i]).changeBit(g == 32 ? 32 : 64);
                const Xbyak::Address state = ptr[r15 + PinnedGuestOffset(g)];
                Xbyak::Label borrowed;
                code.bt(dword[r15 + JSO(pinned_in_state)], static_cast<u8>(kPinnedHosts[i]));
                code.jc(borrowed);
                if (store) {
                    code.mov(state, host);
                } else {
                    code.mov(host, state);
                }
                code.L(borrowed);
            }
        }
        code.ret();
    }
}

void A64EmitX64::GenFastmemFallbacks() {
    for (auto* m : {&read_fallbacks, &write_fallbacks, &exclusive_write_fallbacks}) {
        m->reserve(2048);
    }
    SCOPE_EXIT {
        for (auto* m : {&read_fallbacks, &write_fallbacks, &exclusive_write_fallbacks}) {
            m->shrink_to_fit();
        }
    };
    // A thunk is mostly the save and restore of the caller-saved registers: ~50 of its ~60 instructions, position
    // independent, a few variants for ~6,000 thunks in every process. Each is encoded once and copied after that.
    std::map<std::pair<bool, std::optional<HostLoc>>, std::vector<u8>> sequences;
    const auto emit_sequence = [&](bool save, std::optional<HostLoc> except) {
        auto& bytes = sequences[{save, except}];
        if (!bytes.empty()) {
            std::memcpy(code.getCurr<u8*>(), bytes.data(), bytes.size());
            code.setSize(code.getSize() + bytes.size());
            return;
        }
        const u8* const start = code.getCurr();
        if (save) {
            except ? ABI_PushCallerSaveRegistersAndAdjustStackExcept(code, *except) : ABI_PushCallerSaveRegistersAndAdjustStack(code);
        } else {
            except ? ABI_PopCallerSaveRegistersAndAdjustStackExcept(code, *except) : ABI_PopCallerSaveRegistersAndAdjustStack(code);
        }
        bytes.assign(start, code.getCurr());
    };
    const auto save_all = [&] { emit_sequence(true, std::nullopt); };
    const auto restore_all = [&] { emit_sequence(false, std::nullopt); };
    const auto save_except = [&](HostLoc loc) { emit_sequence(true, loc); };
    const auto restore_except = [&](HostLoc loc) { emit_sequence(false, loc); };

    const std::initializer_list<int> idxes{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const std::array<std::pair<size_t, ArgCallback>, 4> read_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryRead8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryRead16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryRead32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryRead64>(conf.callbacks)},
    }};
    const std::array<std::pair<size_t, ArgCallback>, 4> write_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryWrite8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryWrite16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryWrite32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryWrite64>(conf.callbacks)},
    }};
    const std::array<std::pair<size_t, ArgCallback>, 4> exclusive_write_callbacks{{
        {8, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive8>(conf.callbacks)},
        {16, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive16>(conf.callbacks)},
        {32, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive32>(conf.callbacks)},
        {64, Devirtualize<&A64::UserCallbacks::MemoryWriteExclusive64>(conf.callbacks)},
    }};

    for (bool ordered : {false, true}) {
        for (int vaddr_idx : idxes) {
            if (vaddr_idx == 4 || vaddr_idx == 15) {
                continue;
            }

            for (int value_idx : idxes) {
                code.align();
                read_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                save_except(HostLocXmmIdx(value_idx));
                code.call(pinned_store);  // before rdi and rsi, which may be pinned, get the arguments
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                if (ordered) {
                    code.mfence();
                }
                code.call(memory_read_128);
                code.call(pinned_load);
                if (value_idx != 1) {
                    code.movaps(Xbyak::Xmm{value_idx}, xmm1);
                }
                restore_except(HostLocXmmIdx(value_idx));
                code.ret();
                PerfMapRegister(read_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)], code.getCurr(), "a64_read_fallback_128");

                code.align();
                write_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                save_all();
                code.call(pinned_store);  // before rdi and rsi, which may be pinned, get the arguments
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                if (value_idx != 1) {
                    code.movaps(xmm1, Xbyak::Xmm{value_idx});
                }
                code.call(memory_write_128);
                code.call(pinned_load);
                if (ordered) {
                    code.mfence();
                }
                restore_all();
                code.ret();
                PerfMapRegister(write_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)], code.getCurr(), "a64_write_fallback_128");

                code.align();
                exclusive_write_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                save_except(HostLoc::RAX);
                code.call(pinned_store);  // before rdi and rsi, which may be pinned, get the arguments
                if (value_idx != 1) {
                    code.movaps(xmm1, Xbyak::Xmm{value_idx});
                }
                if (code.HasHostFeature(HostFeature::SSE41)) {
                    code.movq(xmm2, rax);
                    code.pinsrq(xmm2, rdx, 1);
                } else {
                    code.movq(xmm2, rax);
                    code.movq(xmm0, rdx);
                    code.punpcklqdq(xmm2, xmm0);
                }
                if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                    code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                }
                code.call(memory_exclusive_write_128);
                code.call(pinned_load);
                restore_except(HostLoc::RAX);
                code.ret();
                PerfMapRegister(exclusive_write_fallbacks[std::make_tuple(ordered, 128, vaddr_idx, value_idx)], code.getCurr(), "a64_exclusive_write_fallback_128");

                if (value_idx == 4 || value_idx == 15) {
                    continue;
                }

                for (const auto& [bitsize, callback] : read_callbacks) {
                    code.align();
                    read_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                    save_except(HostLocRegIdx(value_idx));
                    code.call(pinned_store);  // before rdi and rsi, which may be pinned, get the arguments
                    if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                    }
                    if (ordered) {
                        code.mfence();
                    }
                    callback.EmitCall(code);
                    code.call(pinned_load);
                    if (value_idx != code.ABI_RETURN.getIdx()) {
                        code.mov(Xbyak::Reg64{value_idx}, code.ABI_RETURN);
                    }
                    restore_except(HostLocRegIdx(value_idx));
                    code.ZeroExtendFrom(bitsize, Xbyak::Reg64{value_idx});
                    code.ret();
                    if (PerfMapEnabled()) {
                        PerfMapRegister(read_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)], code.getCurr(), fmt::format("a64_read_fallback_{}", bitsize));
                    }
                }

                for (const auto& [bitsize, callback] : write_callbacks) {
                    code.align();
                    write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                    save_all();
                    code.call(pinned_store);  // before rdi and rsi, which may be pinned, get the arguments
                    if (vaddr_idx == code.ABI_PARAM3.getIdx() && value_idx == code.ABI_PARAM2.getIdx()) {
                        code.xchg(code.ABI_PARAM2, code.ABI_PARAM3);
                    } else if (vaddr_idx == code.ABI_PARAM3.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        if (value_idx != code.ABI_PARAM3.getIdx()) {
                            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
                        }
                    } else {
                        if (value_idx != code.ABI_PARAM3.getIdx()) {
                            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
                        }
                        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        }
                    }
                    code.ZeroExtendFrom(bitsize, code.ABI_PARAM3);
                    callback.EmitCall(code);
                    code.call(pinned_load);
                    if (ordered) {
                        code.mfence();
                    }
                    restore_all();
                    code.ret();
                    if (PerfMapEnabled()) {
                        PerfMapRegister(write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)], code.getCurr(), fmt::format("a64_write_fallback_{}", bitsize));
                    }
                }

                for (const auto& [bitsize, callback] : exclusive_write_callbacks) {
                    code.align();
                    exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)] = code.getCurr<void (*)()>();
                    save_except(HostLoc::RAX);
                    code.call(pinned_store);  // before rdi and rsi, which may be pinned, get the arguments
                    if (vaddr_idx == code.ABI_PARAM3.getIdx() && value_idx == code.ABI_PARAM2.getIdx()) {
                        code.xchg(code.ABI_PARAM2, code.ABI_PARAM3);
                    } else if (vaddr_idx == code.ABI_PARAM3.getIdx()) {
                        code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        if (value_idx != code.ABI_PARAM3.getIdx()) {
                            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
                        }
                    } else {
                        if (value_idx != code.ABI_PARAM3.getIdx()) {
                            code.mov(code.ABI_PARAM3, Xbyak::Reg64{value_idx});
                        }
                        if (vaddr_idx != code.ABI_PARAM2.getIdx()) {
                            code.mov(code.ABI_PARAM2, Xbyak::Reg64{vaddr_idx});
                        }
                    }
                    code.ZeroExtendFrom(bitsize, code.ABI_PARAM3);
                    code.mov(code.ABI_PARAM4, rax);
                    code.ZeroExtendFrom(bitsize, code.ABI_PARAM4);
                    callback.EmitCall(code);
                    code.call(pinned_load);
                    restore_except(HostLoc::RAX);
                    code.ret();
                    if (PerfMapEnabled()) {
                        PerfMapRegister(exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr_idx, value_idx)], code.getCurr(), fmt::format("a64_exclusive_write_fallback_{}", bitsize));
                    }
                }
            }
        }
    }
}

#define Axx A64
#define AxxJSO(field) JSO(field)
#include "dynarmic/backend/x64/emit_x64_memory.cpp.inc"
#undef AxxJSO
#undef Axx

void A64EmitX64::EmitA64ReadMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
}

void A64EmitX64::EmitA64ReadMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryRead<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<8, &A64::UserCallbacks::MemoryWrite8>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<16, &A64::UserCallbacks::MemoryWrite16>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<32, &A64::UserCallbacks::MemoryWrite32>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<64, &A64::UserCallbacks::MemoryWrite64>(ctx, inst);
}

void A64EmitX64::EmitA64WriteMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    EmitMemoryWrite<128, &A64::UserCallbacks::MemoryWrite64>(ctx, inst);
}

void A64EmitX64::EmitA64ClearExclusive(A64EmitContext&, IR::Inst*) {
    EmitEndReservation();
}

void A64EmitX64::EmitEndReservation() {
    if (OwnReservation(conf)) {
        code.mov(qword[r15 + JSO(own_excl_address)], kNoReservation);
    } else {
        code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<8, &A64::UserCallbacks::MemoryRead8>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<16, &A64::UserCallbacks::MemoryRead16>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<32, &A64::UserCallbacks::MemoryRead32>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<64, &A64::UserCallbacks::MemoryRead64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveReadMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveReadMemoryInline<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    } else {
        EmitExclusiveReadMemory<128, &A64::UserCallbacks::MemoryRead128>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory8(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<8, &A64::UserCallbacks::MemoryWriteExclusive8>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<8, &A64::UserCallbacks::MemoryWriteExclusive8>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory16(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<16, &A64::UserCallbacks::MemoryWriteExclusive16>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<16, &A64::UserCallbacks::MemoryWriteExclusive16>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory32(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<32, &A64::UserCallbacks::MemoryWriteExclusive32>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<32, &A64::UserCallbacks::MemoryWriteExclusive32>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory64(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<64, &A64::UserCallbacks::MemoryWriteExclusive64>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<64, &A64::UserCallbacks::MemoryWriteExclusive64>(ctx, inst);
    }
}

void A64EmitX64::EmitA64ExclusiveWriteMemory128(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.fastmem_exclusive_access) {
        EmitExclusiveWriteMemoryInline<128, &A64::UserCallbacks::MemoryWriteExclusive128>(ctx, inst);
    } else {
        EmitExclusiveWriteMemory<128, &A64::UserCallbacks::MemoryWriteExclusive128>(ctx, inst);
    }
}

void A64EmitX64::EmitCheckMemoryAbort(A64EmitContext&, IR::Inst* inst, Xbyak::Label* end) {
    if (!conf.check_halt_on_memory_access) {
        return;
    }

    Xbyak::Label skip;

    const A64::LocationDescriptor current_location{IR::LocationDescriptor{inst->GetArg(0).GetU64()}};

    code.test(dword[r15 + JSO(halt_reason)], static_cast<u32>(HaltReason::MemoryAbort));
    if (end) {
        code.jz(*end, code.T_NEAR);
    } else {
        code.jz(skip, code.T_NEAR);
    }
    code.mov(rax, current_location.PC());
    code.mov(qword[r15 + JSO(pc)], rax);
    code.ForceReturnFromRunCode();
    code.L(skip);
}

}  // namespace Dynarmic::Backend::X64

// ---- LSE atomics (designgears/x86sim) --------------------------------------------------------------------------
// Inline lock-prefixed x86 on the fastmem address (r13 + vaddr). x86 locked RMWs are full barriers, so the
// acquire/release variants need nothing extra. Callback memory uses the embedder's compare-exchange.

namespace Dynarmic::Backend::X64 {

namespace {

u64 SizedRead(A64::UserCallbacks* cb, u64 vaddr, size_t log2) {
    switch (log2) {
    case 0: return cb->MemoryRead8(vaddr);
    case 1: return cb->MemoryRead16(vaddr);
    case 2: return cb->MemoryRead32(vaddr);
    default: return cb->MemoryRead64(vaddr);
    }
}

void SizedWrite(A64::UserCallbacks* cb, u64 vaddr, size_t log2, u64 value) {
    switch (log2) {
    case 0: cb->MemoryWrite8(vaddr, static_cast<u8>(value)); break;
    case 1: cb->MemoryWrite16(vaddr, static_cast<u16>(value)); break;
    case 2: cb->MemoryWrite32(vaddr, static_cast<u32>(value)); break;
    default: cb->MemoryWrite64(vaddr, value); break;
    }
}

s64 SignExtendSized(u64 v, size_t log2) {
    const int shift = 64 - (8 << log2);
    return static_cast<s64>(v << shift) >> shift;
}

u64 AtomicRMWFallback(A64::UserCallbacks* cb, u64 vaddr, u64 operand, u64 imm) {
    const size_t log2 = imm & 0xf;
    const size_t size = size_t{1} << log2;
    const u64 mask = log2 == 3 ? ~u64(0) : (u64(1) << (8 << log2)) - 1;
    u64 old = 0;
    operand &= mask;
    bool atomic = true;
    for (;;) {
        u64 nv = 0;
        switch (imm >> 4) {
        case 0: nv = old + operand; break;
        case 1: nv = old & ~operand; break;
        case 2: nv = old ^ operand; break;
        case 3: nv = old | operand; break;
        case 4: nv = SignExtendSized(old, log2) > SignExtendSized(operand, log2) ? old : operand; break;
        case 5: nv = SignExtendSized(old, log2) < SignExtendSized(operand, log2) ? old : operand; break;
        case 6: nv = old > operand ? old : operand; break;
        case 7: nv = old < operand ? old : operand; break;
        default: nv = operand; break;
        }
        if (!atomic) {
            SizedWrite(cb, vaddr, log2, nv);
            return old;
        }
        switch (cb->MemoryAtomicCompareExchange(vaddr, size, &old, &nv)) {
        case A64::AtomicCompareExchangeResult::Mismatch:
            continue;
        case A64::AtomicCompareExchangeResult::Unsupported:
            old = SizedRead(cb, vaddr, log2) & mask;
            atomic = false;
            continue;
        case A64::AtomicCompareExchangeResult::Exchanged:
        case A64::AtomicCompareExchangeResult::Abort:
            return old;
        }
    }
}

template<size_t log2>
u64 AtomicCASFallback(A64::UserCallbacks* cb, u64 vaddr, u64 expected, u64 desired) {
    const u64 mask = log2 == 3 ? ~u64(0) : (u64(1) << (8 << log2)) - 1;
    u64 old = expected & mask;
    if (cb->MemoryAtomicCompareExchange(vaddr, size_t{1} << log2, &old, &desired) ==
        A64::AtomicCompareExchangeResult::Unsupported) {
        old = SizedRead(cb, vaddr, log2) & mask;
        if (old == (expected & mask)) {
            SizedWrite(cb, vaddr, log2, desired);
        }
    }
    return old;
}

void AtomicCAS128Fallback(A64::UserCallbacks* cb, u64 vaddr, A64::Vector* expected, const A64::Vector* desired) {
    const auto result = cb->MemoryAtomicCompareExchange(vaddr, sizeof(*expected), expected, desired);
    ASSERT_MSG(result != A64::AtomicCompareExchangeResult::Unsupported,
               "CASP (128-bit) requires an atomic compare-exchange callback or fastmem");
}

Xbyak::Address SizedPtr(BlockOfCode& code, size_t log2, const Xbyak::RegExp& e) {
    switch (log2) {
    case 0: return code.byte[e];
    case 1: return code.word[e];
    case 2: return code.dword[e];
    default: return code.qword[e];
    }
}

Xbyak::Reg SizedReg(const Xbyak::Reg64& r, size_t log2) {
    switch (log2) {
    case 0: return r.cvt8();
    case 1: return r.cvt16();
    case 2: return r.cvt32();
    default: return r;
    }
}

// dst = zero- or sign-extension of the low (8 << log2) bits of src, as a 64-bit value.
void Extend(BlockOfCode& code, const Xbyak::Reg64& dst, const Xbyak::Reg64& src, size_t log2, bool sign) {
    switch (log2) {
    case 0: sign ? code.movsx(dst, src.cvt8()) : code.movzx(dst.cvt32(), src.cvt8()); break;
    case 1: sign ? code.movsx(dst, src.cvt16()) : code.movzx(dst.cvt32(), src.cvt16()); break;
    case 2: sign ? code.movsxd(dst, src.cvt32()) : code.mov(dst.cvt32(), src.cvt32()); break;
    default: if (dst != src) code.mov(dst, src); break;
    }
}

// Darwin's top-byte-ignore: plain loads/stores reach a tagged address through the fastmem fallback (inline check or
// fault -> callback), atomics have no fallback site (a tagged address used to assert "not a fastmem patch location").
// Drop the tag inline instead: two shifts on a scratch copy of the address.
void StripTag(BlockOfCode& code, const Xbyak::Reg64& vaddr) {
    code.shl(vaddr, 8);
    code.shr(vaddr, 8);
}

}  // namespace

void A64EmitX64::EmitA64AtomicRMW(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const u8 imm = args[3].GetImmediateU8();
    const size_t log2 = imm & 0xf;
    const unsigned op = imm >> 4;

    if (!conf.fastmem_pointer) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2], args[3]);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        code.CallFunction(&AtomicRMWFallback);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (op == 0 || op == 8) {
        const Xbyak::Reg64 value = ctx.reg_alloc.UseScratchGpr(args[2]);
        const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
        StripTag(code, vaddr);
        const auto mem = SizedPtr(code, log2, FastmemBase(conf, vaddr));
        if (op == 0) {
            code.lock();
            code.xadd(mem, SizedReg(value, log2));
        } else {
            code.xchg(mem, SizedReg(value, log2));  // xchg with memory is implicitly locked
        }
        Extend(code, value, value, log2, false);
        ctx.reg_alloc.DefineValue(inst, value);
        return;
    }

    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    const Xbyak::Reg64 operand = ctx.reg_alloc.UseScratchGpr(args[2]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();
    const bool is_signed = op == 4 || op == 5;
    const bool is_minmax = op >= 4;
    const Xbyak::Reg64 cur = is_minmax ? ctx.reg_alloc.ScratchGpr() : tmp;
    if (is_minmax) {
        Extend(code, operand, operand, log2, is_signed);
    } else if (op == 1) {
        code.not_(operand);
    }

    const auto mem = SizedPtr(code, log2, FastmemBase(conf, vaddr));
    switch (log2) {
    case 0: code.movzx(eax, mem); break;
    case 1: code.movzx(eax, mem); break;
    case 2: code.mov(eax, mem); break;
    default: code.mov(rax, mem); break;
    }

    Xbyak::Label loop;
    code.L(loop);
    if (is_minmax) {
        Extend(code, cur, rax, log2, is_signed);
        code.mov(tmp, cur);
        code.cmp(cur, operand);
        switch (op) {
        case 4: code.cmovl(tmp, operand); break;   // SMAX: cur < operand -> operand
        case 5: code.cmovg(tmp, operand); break;   // SMIN
        case 6: code.cmovb(tmp, operand); break;   // UMAX
        case 7: code.cmova(tmp, operand); break;   // UMIN
        }
    } else {
        code.mov(tmp, rax);
        switch (op) {
        case 1: code.and_(tmp, operand); break;  // CLR (operand already inverted)
        case 2: code.xor_(tmp, operand); break;
        case 3: code.or_(tmp, operand); break;
        }
    }
    code.lock();
    code.cmpxchg(mem, SizedReg(tmp, log2));
    code.jnz(loop);

    Extend(code, rax, rax, log2, false);
    ctx.reg_alloc.DefineValue(inst, rax);
}

void A64EmitX64::EmitA64AtomicCAS8(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 0);
}

void A64EmitX64::EmitA64AtomicCAS16(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 1);
}

void A64EmitX64::EmitA64AtomicCAS32(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 2);
}

void A64EmitX64::EmitA64AtomicCAS64(A64EmitContext& ctx, IR::Inst* inst) {
    EmitAtomicCAS(ctx, inst, 3);
}

void A64EmitX64::EmitAtomicCAS(A64EmitContext& ctx, IR::Inst* inst, size_t log2) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (!conf.fastmem_pointer) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2], args[3]);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        static constexpr auto fallback = std::array{
            &AtomicCASFallback<0>, &AtomicCASFallback<1>, &AtomicCASFallback<2>, &AtomicCASFallback<3>,
        };
        code.CallFunction(fallback[log2]);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    ctx.reg_alloc.UseScratch(args[2], HostLoc::RAX);
    const Xbyak::Reg64 desired = ctx.reg_alloc.UseGpr(args[3]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    code.lock();
    code.cmpxchg(SizedPtr(code, log2, FastmemBase(conf, vaddr)), SizedReg(desired, log2));
    Extend(code, rax, rax, log2, false);
    ctx.reg_alloc.DefineValue(inst, rax);
}

void A64EmitX64::EmitA64AtomicCAS128(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (!conf.fastmem_pointer) {
        constexpr u32 stack_space = 32 + ABI_SHADOW_SPACE;
        const auto vaddr = ctx.reg_alloc.UseGpr(args[1]);
        const auto expected = ctx.reg_alloc.UseXmm(args[2]);
        const auto desired = ctx.reg_alloc.UseXmm(args[3]);
        const auto result = ctx.reg_alloc.ScratchXmm();
        ctx.reg_alloc.EndOfAllocScope();

        ctx.reg_alloc.HostCall(nullptr);
        ctx.reg_alloc.AllocStackSpace(stack_space);
        code.mov(code.ABI_PARAM2, vaddr);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        code.lea(code.ABI_PARAM4, ptr[rsp + ABI_SHADOW_SPACE + 16]);
        code.movups(xword[code.ABI_PARAM3], expected);
        code.movups(xword[code.ABI_PARAM4], desired);
        code.mov(code.ABI_PARAM1, mcl::bit_cast<u64>(conf.callbacks));
        code.CallFunction(&AtomicCAS128Fallback);
        code.movups(result, xword[rsp + ABI_SHADOW_SPACE]);
        ctx.reg_alloc.ReleaseStackSpace(stack_space);
        ctx.reg_alloc.DefineValue(inst, result);
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }
    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
    ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    const Xbyak::Xmm expected = ctx.reg_alloc.UseXmm(args[2]);
    const Xbyak::Xmm desired = ctx.reg_alloc.UseXmm(args[3]);
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseScratchGpr(args[1]);
    StripTag(code, vaddr);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();

    code.movq(rax, expected);
    code.movq(rbx, desired);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.pextrq(rdx, expected, 1);
        code.pextrq(rcx, desired, 1);
    } else {
        code.movaps(result, expected);
        code.punpckhqdq(result, result);
        code.movq(rdx, result);
        code.movaps(result, desired);
        code.punpckhqdq(result, result);
        code.movq(rcx, result);
    }
    code.lock();
    code.cmpxchg16b(ptr[FastmemBase(conf, vaddr)]);
    code.movq(result, rax);
    if (code.HasHostFeature(HostFeature::SSE41)) {
        code.pinsrq(result, rdx, 1);
    } else {
        const Xbyak::Xmm hi = ctx.reg_alloc.ScratchXmm();
        code.movq(hi, rdx);
        code.punpcklqdq(result, hi);
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

}  // namespace Dynarmic::Backend::X64
