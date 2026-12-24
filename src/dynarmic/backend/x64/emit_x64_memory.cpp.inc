/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/macro/concatenate_tokens.hpp>

#define AxxEmitX64 CONCATENATE_TOKENS(Axx, EmitX64)
#define AxxEmitContext CONCATENATE_TOKENS(Axx, EmitContext)
#define AxxJitState CONCATENATE_TOKENS(Axx, JitState)
#define AxxUserConfig Axx::UserConfig

namespace {
using Vector = std::array<u64, 2>;
}

std::optional<AxxEmitX64::DoNotFastmemMarker> AxxEmitX64::ShouldFastmem(AxxEmitContext& ctx, IR::Inst* inst) const {
    if (!conf.fastmem_pointer || !exception_handler.SupportsFastmem()) {
        return std::nullopt;
    }

    const auto marker = std::make_tuple(ctx.Location(), inst->GetName());
    if (do_not_fastmem.count(marker) > 0) {
        return std::nullopt;
    }
    return marker;
}

FakeCall AxxEmitX64::FastmemCallback(u64 rip_) {
    const FastmemPatchInfo* iter = fastmem_patch_info.Lookup(rip_);

    if (!iter) {
        fmt::print("dynarmic: Segfault happened within JITted code at rip = {:016x}\n", rip_);
        fmt::print("Segfault wasn't at a fastmem patch location!\n");
        fmt::print("Now dumping code.......\n\n");
        Common::DumpDisassembledX64((void*)(rip_ & ~u64(0xFFF)), 0x1000);
        ASSERT_FALSE("iter != fastmem_patch_info.end()");
    }

    FakeCall result{
        .call_rip = iter->callback,
        .ret_rip = iter->resume_rip,
    };
    FaultAdjust(rip_, result);

    if (const auto mit = fastmem_recompile_markers.find(rip_); mit != fastmem_recompile_markers.end()) {
        const auto marker = mit->second;
        do_not_fastmem.insert(marker);
        InvalidateBasicBlocks({std::get<0>(marker)});
    }

    return result;
}

// x86Sim: a fault of an unchecked access whose instruction does more than its fallback, which reads the address from one
// register and the value from (or writes it to) another:
// - a folded one ([base + index * scale + disp], A64EmitContext::folded): the fallback reads the address from
//   FoldedAddrReg, which the fault handler sets for the call (FakeCall::addr_reg). With unchecked fastmem only folded
//   accesses have a displacement or an index.
// - a load that sign-extends or writes a vector register (IR::Inst::LoadAs): the fallback returns to load_finish.
// - a store from a vector register, and such a load: the fallback has the value in XmmFaultReg.
void AxxEmitX64::FaultAdjust(u64 rip, FakeCall& fc) {
    if (!FastmemUnchecked(conf)) {
        return;
    }
    ZydisDecoder decoder;
    ZydisDecoderInit(&decoder, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    ZydisDecodedInstruction ins;
    ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
    if (!ZYAN_SUCCESS(ZydisDecoderDecodeFull(&decoder, reinterpret_cast<const void*>(rip), 15, &ins, ops))) {
        return;
    }
    if (const u8* const record = reinterpret_cast<const u8*>(fc.ret_rip); *record == kLateRecord) {  // (PlanLateStores)
        fc.ret_rip = rip + ins.length;
        fc.state_stores = record + 2;
        fc.state_store_count = record[1];
        fc.state_reg0 = JSO(reg);
    }
    const ZydisDecodedOperand* mem = nullptr;
    int value = -1, xmm = -1;
    for (size_t i = 0; i < ins.operand_count_visible; i++) {
        if (ops[i].type == ZYDIS_OPERAND_TYPE_MEMORY) {
            mem = &ops[i];
        } else if (ops[i].type == ZYDIS_OPERAND_TYPE_REGISTER) {
            if (ZydisRegisterGetClass(ops[i].reg.value) == ZYDIS_REGCLASS_XMM) {
                xmm = ZydisRegisterGetId(ops[i].reg.value);
            } else {
                value = ZydisRegisterGetId(ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, ops[i].reg.value));
            }
        }
    }
    if (!mem || ZydisRegisterGetWidth(ZYDIS_MACHINE_MODE_LONG_64, mem->mem.base) != 64) {
        return;
    }
    const int base = ZydisRegisterGetId(mem->mem.base);
    const bool folded = mem->mem.disp.value != 0 || mem->mem.index != ZYDIS_REGISTER_NONE;
    if (ins.mnemonic == ZYDIS_MNEMONIC_MOVSX || ins.mnemonic == ZYDIS_MNEMONIC_MOVSXD) {
        fc.finish_rip = load_finish[LoadFinishIndex(ops[1].size, ops[0].size, value)];
    } else if (ins.mnemonic == ZYDIS_MNEMONIC_MOVQ || ins.mnemonic == ZYDIS_MNEMONIC_MOVD) {
        const bool write = mem == &ops[0];
        fc.saved_reg = XmmFaultReg(base, folded, write);
        fc.saved_from_xmm = write ? xmm : -1;
        fc.finish_rip = write ? folded_restore[static_cast<size_t>(fc.saved_reg)] : load_finish_xmm[static_cast<size_t>(xmm)];
    }
    if (!folded) {
        return;
    }
    fc.addr_reg = FoldedAddrReg(value);
    fc.base = base;
    fc.index = mem->mem.index == ZYDIS_REGISTER_NONE ? -1 : ZydisRegisterGetId(mem->mem.index);
    fc.scale = mem->mem.scale;
    fc.disp = mem->mem.disp.value;
    fc.restore_rip = folded_restore[static_cast<size_t>(fc.addr_reg)];
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryRead(AxxEmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    const auto fastmem_marker = ShouldFastmem(ctx, inst);

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.HostCall(nullptr, {}, args[1]);
            if (ordered) {
                code.mfence();
            }
            code.CallFunction(memory_read_128);
            ctx.reg_alloc.DefineValue(inst, xmm1);
        } else {
            ctx.reg_alloc.HostCall(inst, {}, args[1]);
            if (ordered) {
                code.mfence();
            }
            Devirtualize<callback>(conf.callbacks).EmitCall(code);
            code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
        }
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    FoldedAddress near_constant{};
    const FoldedAddress* folded = ctx.Folded(inst);
    const Xbyak::Reg64 vaddr = UseAddress(ctx, args[1], ordered, near_constant, folded);
    const Xbyak::RegExp offset = FoldedOffset(ctx, args, folded);

    // x86Sim: the load does what its user would (PlanLoads); after a fault, FaultAdjust does
    if constexpr (bitsize != 128) {
        if (const auto as = inst->GetLoadAs(); as != IR::Inst::LoadAs::Zext) {
            const bool to_xmm = as == IR::Inst::LoadAs::Xmm;
            const Xbyak::RegExp src = folded ? vaddr + offset : vaddr;
            const Xbyak::Reg result = to_xmm ? Xbyak::Reg{ctx.reg_alloc.ScratchXmm()} : Xbyak::Reg{ctx.reg_alloc.ResultGpr(inst)};
            const int value_idx = to_xmm ? XmmFaultReg(vaddr.getIdx(), folded, false) : result.getIdx();
            const u64 location = mcl::bit_cast<u64>(code.getCurr());
            if (to_xmm) {
                bitsize == 32 ? code.movd(Xbyak::Xmm{result.getIdx()}, dword[src]) : code.movq(Xbyak::Xmm{result.getIdx()}, qword[src]);
            } else if constexpr (bitsize == 32) {
                code.movsxd(result.cvt64(), dword[src]);
            } else {
                code.movsx(result.changeBit(as == IR::Inst::LoadAs::Sext32 ? 32 : 64), bitsize == 8 ? code.byte[src] : word[src]);
            }
            AddFastmemSite(ctx, location, mcl::bit_cast<const void*>(read_fallbacks[std::make_tuple(false, bitsize, folded ? FoldedAddrReg(to_xmm ? -1 : value_idx) : vaddr.getIdx(), value_idx)]));
            ctx.reg_alloc.DefineValue(inst, result);
            return;
        }
    }

    const int value_idx = bitsize == 128 ? ctx.reg_alloc.ScratchXmm().getIdx() : ctx.reg_alloc.ResultGpr(inst).getIdx();

    const auto wrapped_fn = read_fallbacks[std::make_tuple(ordered, bitsize, folded ? FoldedAddrReg(bitsize == 128 ? -1 : value_idx) : vaddr.getIdx(), value_idx)];

    SharedLabel abort = GenSharedLabel(), end = GenSharedLabel();
    bool end_bound = false;

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling = false;
        const auto src_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);
        ASSERT(!folded || (!require_abort_handling && !ordered));

        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, folded ? src_ptr + offset : src_ptr, ordered);

        if (!require_abort_handling && !conf.check_halt_on_memory_access) {
            // x86Sim RAM 3: no inline check, so no out-of-line stub: a fault calls the fallback and returns here.
            code.L(*end);
            end_bound = true;
            const u64 loc = mcl::bit_cast<u64>(location);
            AddFastmemSite(ctx, loc, mcl::bit_cast<const void*>(wrapped_fn));
            if (conf.recompile_on_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }
        } else ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);

            const u64 loc = mcl::bit_cast<u64>(location);
            fastmem_patch_info.emplace(loc, FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
            });
            if (conf.recompile_on_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }

            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto src_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);
            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    }
    if (!end_bound) {
        code.L(*end);
    }

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Xmm{value_idx});
    } else {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Reg64{value_idx});
    }
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryWrite(AxxEmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    const auto fastmem_marker = ShouldFastmem(ctx, inst);

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.Use(args[1], ABI_PARAM2);
            ctx.reg_alloc.Use(args[2], HostLoc::XMM1);
            ctx.reg_alloc.EndOfAllocScope();
            ctx.reg_alloc.HostCall(nullptr);
            code.CallFunction(memory_write_128);
        } else {
            ctx.reg_alloc.HostCall(nullptr, {}, args[1], args[2]);
            Devirtualize<callback>(conf.callbacks).EmitCall(code);
        }
        if (ordered) {
            code.mfence();
        }
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    FoldedAddress near_constant{};
    const FoldedAddress* folded = ctx.Folded(inst);
    const Xbyak::Reg64 vaddr = UseAddress(ctx, args[1], ordered, near_constant, folded);
    const Xbyak::RegExp offset = FoldedOffset(ctx, args, folded);

    // x86Sim: from the vector register the value is in; after a fault, FaultAdjust moves it to a general-purpose one
    if constexpr (bitsize == 32 || bitsize == 64) {
        if (args[2].IsInXmm() && ctx.can_fold && !ordered && fastmem_marker) {
            const Xbyak::Xmm value = ctx.reg_alloc.UseXmm(args[2]);
            const Xbyak::RegExp dest = folded ? vaddr + offset : vaddr;
            const u64 location = mcl::bit_cast<u64>(code.getCurr());
            bitsize == 32 ? code.movd(dword[dest], value) : code.movq(qword[dest], value);
            AddFastmemSite(ctx, location, mcl::bit_cast<const void*>(write_fallbacks[std::make_tuple(false, bitsize, folded ? FoldedAddrReg(-1) : vaddr.getIdx(), XmmFaultReg(vaddr.getIdx(), folded, true))]));
            return;
        }
    }

    const int value_idx = bitsize == 128
                            ? ctx.reg_alloc.UseXmm(args[2]).getIdx()
                            : (ordered ? ctx.reg_alloc.UseScratchGpr(args[2]).getIdx() : ctx.reg_alloc.UseGpr(args[2]).getIdx());

    const auto wrapped_fn = write_fallbacks[std::make_tuple(ordered, bitsize, folded ? FoldedAddrReg(bitsize == 128 ? -1 : value_idx) : vaddr.getIdx(), value_idx)];

    SharedLabel abort = GenSharedLabel(), end = GenSharedLabel();
    bool end_bound = false;

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling = false;
        const auto dest_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);
        ASSERT(!folded || (!require_abort_handling && !ordered));

        const auto location = EmitWriteMemoryMov<bitsize>(code, folded ? dest_ptr + offset : dest_ptr, value_idx, ordered);

        if (!require_abort_handling && !conf.check_halt_on_memory_access) {
            // x86Sim RAM 3: no inline check, so no out-of-line stub: a fault calls the fallback and returns here.
            code.L(*end);
            end_bound = true;
            const u64 loc = mcl::bit_cast<u64>(location);
            AddFastmemSite(ctx, loc, mcl::bit_cast<const void*>(wrapped_fn));
            if (conf.recompile_on_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }
        } else ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);

            const u64 loc = mcl::bit_cast<u64>(location);
            fastmem_patch_info.emplace(loc, FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
            });
            if (conf.recompile_on_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }

            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto dest_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);
            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    }
    if (!end_bound) {
        code.L(*end);
    }
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    ASSERT_MSG(!SharedTranslations(conf), "shared translations need fastmem_exclusive_access");
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;

        ctx.reg_alloc.HostCall(inst, {}, args[1]);

        code.mov(code.byte[r15 + offsetof(AxxJitState, exclusive_state)], u8(1));
        code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(&conf));
        if (ordered) {
            code.mfence();
        }
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr) -> T {
                return conf.global_monitor->ReadAndMark<T>(conf.processor_id, vaddr, [&]() -> T {
                    return (conf.callbacks->*callback)(vaddr);
                });
            });
        code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
    } else {
        const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
        ctx.reg_alloc.Use(args[1], ABI_PARAM2);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(nullptr);

        code.mov(code.byte[r15 + offsetof(AxxJitState, exclusive_state)], u8(1));
        code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(&conf));
        ctx.reg_alloc.AllocStackSpace(16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        if (ordered) {
            code.mfence();
        }
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& ret) {
                ret = conf.global_monitor->ReadAndMark<Vector>(conf.processor_id, vaddr, [&]() -> Vector {
                    return (conf.callbacks->*callback)(vaddr);
                });
            });
        code.movups(result, xword[rsp + ABI_SHADOW_SPACE]);
        ctx.reg_alloc.ReleaseStackSpace(16 + ABI_SHADOW_SPACE);

        ctx.reg_alloc.DefineValue(inst, result);
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    ASSERT_MSG(!SharedTranslations(conf), "shared translations need fastmem_exclusive_access");
    inst->SetBackendFlag(IR::Inst::kUpperBitsUnknown);  // (the status a call returns)
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    if constexpr (bitsize != 128) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2]);
    } else {
        ctx.reg_alloc.Use(args[1], ABI_PARAM2);
        ctx.reg_alloc.Use(args[2], HostLoc::XMM1);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(inst);
    }

    Xbyak::Label end;

    code.mov(code.ABI_RETURN, u32(1));
    code.cmp(code.byte[r15 + offsetof(AxxJitState, exclusive_state)], u8(0));
    code.je(end);
    code.mov(code.byte[r15 + offsetof(AxxJitState, exclusive_state)], u8(0));
    code.mov(code.ABI_PARAM1, reinterpret_cast<u64>(&conf));
    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;

        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, T value) -> u32 {
                return conf.global_monitor->DoExclusiveOperation<T>(conf.processor_id, vaddr,
                                                                    [&](T expected) -> bool {
                                                                        return (conf.callbacks->*callback)(vaddr, value, expected);
                                                                    })
                         ? 0
                         : 1;
            });
        if (ordered) {
            code.mfence();
        }
    } else {
        ctx.reg_alloc.AllocStackSpace(16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        code.movaps(xword[code.ABI_PARAM3], xmm1);
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& value) -> u32 {
                return conf.global_monitor->DoExclusiveOperation<Vector>(conf.processor_id, vaddr,
                                                                         [&](Vector expected) -> bool {
                                                                             return (conf.callbacks->*callback)(vaddr, value, expected);
                                                                         })
                         ? 0
                         : 1;
            });
        if (ordered) {
            code.mfence();
        }
        ctx.reg_alloc.ReleaseStackSpace(16 + ABI_SHADOW_SPACE);
    }
    code.L(end);

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!exception_handler.SupportsFastmem()) {
        EmitExclusiveReadMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    if constexpr (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    // (nothing reads vaddr after the load that writes the value)
    const int value_idx = bitsize == 128 ? ctx.reg_alloc.ScratchXmm().getIdx() : ctx.reg_alloc.ResultGpr(inst).getIdx();
    // x86Sim: pinned registers leave six; the access itself uses rax-rdx only while tmp and tmp2 hold nothing
    const bool own = OwnReservation(conf);
    const Xbyak::Reg64 tmp = bitsize == 128 || own ? rax : ctx.reg_alloc.ScratchGpr();
    const Xbyak::Reg64 tmp2 = bitsize == 128 || own ? rdx : ctx.reg_alloc.ScratchGpr();

    const auto wrapped_fn = read_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];

    if (own) {
        code.mov(qword[r15 + JSO(own_excl_address)], vaddr);
    } else {
        EmitExclusiveLock(code, conf, tmp, tmp2.cvt32());

        code.mov(code.byte[r15 + offsetof(AxxJitState, exclusive_state)], u8(1));
        EmitExclusiveSlotPointer(code, conf, tmp, false);
        code.mov(qword[tmp], vaddr);
    }

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    if (fastmem_marker) {
        SharedLabel abort = GenSharedLabel(), end = GenSharedLabel();
        bool require_abort_handling = false;

        const auto src_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, ordered);

        const u64 loc = mcl::bit_cast<u64>(location);
        fastmem_patch_info.emplace(loc, FastmemPatchInfo{
            mcl::bit_cast<u64>(code.getCurr()),
            mcl::bit_cast<u64>(wrapped_fn),
        });
        if (conf.recompile_on_exclusive_fastmem_failure) {
            fastmem_recompile_markers.emplace(loc, *fastmem_marker);
        }

        code.L(*end);

        if (require_abort_handling) {
            ctx.deferred_emits.emplace_back([=, this] {
                code.L(*abort);
                code.call(wrapped_fn);
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        code.call(wrapped_fn);
    }

    if (own) {
        EmitWriteMemoryMov<bitsize>(code, r15 + JSO(own_excl_value), value_idx, false);
    } else {
        EmitExclusiveSlotPointer(code, conf, tmp, true);
        EmitWriteMemoryMov<bitsize>(code, tmp, value_idx, false);

        EmitExclusiveUnlock(code, conf, tmp, tmp2.cvt32());
    }

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Xmm{value_idx});
    } else {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Reg64{value_idx});
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!exception_handler.SupportsFastmem()) {
        EmitExclusiveWriteMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    const auto value = [&] {
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
            return ctx.reg_alloc.UseXmm(args[2]);
        } else {
            ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
            return ctx.reg_alloc.UseGpr(args[2]);
        }
    }();
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    // x86Sim: pinned registers leave few. Without the monitor's lock the status is written last, in tmp, and until the
    // new value goes to rcx that is free
    const bool lock = !conf.HasOptimization(OptimizationFlag::Unsafe_IgnoreGlobalMonitor);
    const Xbyak::Reg64 tmp = bitsize == 128 ? rcx : ctx.reg_alloc.ScratchGpr();
    const Xbyak::Reg32 status = lock ? ctx.reg_alloc.ScratchGpr().cvt32() : tmp.cvt32();

    const auto wrapped_fn = exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value.getIdx())];

    EmitExclusiveLock(code, conf, tmp, eax);

    SharedLabel end = GenSharedLabel();

    const bool own = OwnReservation(conf);
    code.mov(status, u32(1));
    if (own) {
        code.cmp(qword[r15 + JSO(own_excl_address)], vaddr);
        code.jne(*end, code.T_NEAR);
        code.mov(qword[r15 + JSO(own_excl_address)], kNoReservation);
    } else {
        EmitExclusiveSlotPointer(code, conf, rax, false);
        code.cmp(code.byte[r15 + offsetof(AxxJitState, exclusive_state)], u8(0));
        code.je(*end, code.T_NEAR);
        code.cmp(qword[rax], vaddr);
        code.jne(*end, code.T_NEAR);

        EmitExclusiveTestAndClear(code, conf, vaddr, tmp, rax);

        code.mov(code.byte[r15 + offsetof(AxxJitState, exclusive_state)], u8(0));
        EmitExclusiveSlotPointer(code, conf, tmp, true);
    }

    const Xbyak::RegExp expected = own ? r15 + JSO(own_excl_value) : Xbyak::RegExp{tmp};
    if constexpr (bitsize == 128) {
        code.mov(rax, qword[expected + 0]);
        code.mov(rdx, qword[expected + 8]);
    } else {
        EmitReadMemoryMov<bitsize>(code, rax.getIdx(), expected, false);
    }

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    if (fastmem_marker) {
        SharedLabel abort = GenSharedLabel();
        bool require_abort_handling = false;

        const auto dest_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling, tmp);
        if constexpr (bitsize == 128) {
            if (code.HasHostFeature(HostFeature::SSE41)) {
                code.movq(rbx, value);
                code.pextrq(rcx, value, 1);
            } else {
                code.movaps(xmm0, value);
                code.movq(rbx, xmm0);
                code.punpckhqdq(xmm0, xmm0);
                code.movq(rcx, xmm0);
            }
        }

        const auto location = code.getCurr();

        if constexpr (bitsize == 128) {
            code.lock();
            code.cmpxchg16b(ptr[dest_ptr]);
        } else {
            switch (bitsize) {
            case 8:
                code.lock();
                code.cmpxchg(code.byte[dest_ptr], value.cvt8());
                break;
            case 16:
                code.lock();
                code.cmpxchg(word[dest_ptr], value.cvt16());
                break;
            case 32:
                code.lock();
                code.cmpxchg(dword[dest_ptr], value.cvt32());
                break;
            case 64:
                code.lock();
                code.cmpxchg(qword[dest_ptr], value.cvt64());
                break;
            default:
                UNREACHABLE();
            }
        }

        code.setnz(status.cvt8());
        if (!lock && !(own && bitsize != 128 && !require_abort_handling)) {  // (else it still is 1)
            code.movzx(status, status.cvt8());
        }

        ctx.deferred_emits.emplace_back([=, this] {
            code.L(*abort);
            code.call(wrapped_fn);

            const u64 loc = mcl::bit_cast<u64>(location);
            fastmem_patch_info.emplace(loc, FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
            });
            if (conf.recompile_on_exclusive_fastmem_failure) {
                fastmem_recompile_markers.emplace(loc, *fastmem_marker);
            }

            code.cmp(al, 0);
            code.setz(status.cvt8());
            code.movzx(status.cvt32(), status.cvt8());
            code.jmp(*end, code.T_NEAR);
        });
    } else {
        code.call(wrapped_fn);
        code.cmp(al, 0);
        code.setz(status.cvt8());
        code.movzx(status.cvt32(), status.cvt8());
    }

    code.L(*end);

    EmitExclusiveUnlock(code, conf, tmp, eax);

    ctx.reg_alloc.DefineValue(inst, status);

    EmitCheckMemoryAbort(ctx, inst);
}

#undef AxxEmitX64
#undef AxxEmitContext
#undef AxxJitState
#undef AxxUserConfig
