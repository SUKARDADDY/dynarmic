/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>

#include <array>
#include <bit>
#include <map>
#include <mutex>
#include <optional>
#include <tuple>

#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/fastmem_table.h"
#include "dynarmic/backend/x64/reg_alloc.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

// x86Sim RAM 3: see A64::UserConfig::fastmem_unchecked
inline bool FastmemUnchecked(const A64::UserConfig& conf) {
    return conf.fastmem_unchecked && conf.fastmem_pointer && *conf.fastmem_pointer == 0 && !conf.silently_mirror_fastmem
        && conf.fastmem_address_space_bits == 47;
}
// The fastmem address of vaddr for code that does not check the range itself (LSE atomics, CAS).
inline Xbyak::RegExp FastmemBase(const A64::UserConfig& conf, Xbyak::Reg64 vaddr) {
    if (FastmemUnchecked(conf)) {
        return vaddr;
    }
    return Xbyak::util::r13 + vaddr;
}


struct FoldedAddress {
    IR::Inst* inst;
    int scale;
    s32 disp;
};

struct A64EmitContext final : public EmitContext {
    A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block);

    A64::LocationDescriptor Location() const;
    bool IsSingleStep() const;
    FP::FPCR FPCR(bool fpcr_controlled = true) const override;

    bool HasOptimization(OptimizationFlag flag) const override {
        return conf.HasOptimization(flag);
    }

    const A64::UserConfig& conf;
    /// x86Sim: set when the block emits a HostCall (CallSVC, etc.); those blocks are not persisted.
    bool has_host_call = false;
    /// x86Sim RAM 3: unchecked fastmem, but this block's accesses faulted often: emit the inline check here.
    bool checked_memory = false;

    // x86Sim: accesses whose address A64EmitX64::FoldAddresses took apart: [arg 1 + arg 0 * scale + disp] (scale 0: no
    // index; arg 0, the location descriptor, is not used by such an access otherwise)
    std::vector<FoldedAddress> folded;
    bool can_fold = false;
    size_t next_folded = 0;
    // x86Sim: per A64SetX / SetW with kStoreLate, in the block's order: the last access whose fault has to see it
    std::vector<const IR::Inst*> late_stores;
    size_t next_late_store = 0;
    // x86Sim: accesses whose fault has to store guest registers: {address, fallback, what to store}
    struct LateSite {
        u64 location, fallback;
        RegAlloc::LateStores stores;
    };
    std::vector<LateSite> late_sites;
    const FoldedAddress* Folded(const IR::Inst* inst) {  // (asked for each access once, in the block's order, as folded is)
        return next_folded < folded.size() && folded[next_folded].inst == inst ? &folded[next_folded++] : nullptr;
    }
};

// x86Sim Perf 14: the host registers of UserConfig::pinned_regs' entries
inline constexpr std::array<HostLoc, std::tuple_size_v<decltype(A64::UserConfig::pinned_regs)>> kPinnedHosts = {
    HostLoc::R12, HostLoc::R13, HostLoc::R14, HostLoc::RBP,  // callee-saved
    // caller-saved: kept over a call by RegAlloc::HostCall, over a block lookup by RunCodeCallbacks::lookup_hook. rax, rbx,
    // rcx and rdx stay for the instructions that need them; the block terminals and handlers use only those.
    HostLoc::R8, HostLoc::R9, HostLoc::R10, HostLoc::R11, HostLoc::RDI, HostLoc::RSI,
};
inline bool PinnedIsCallerSaved(size_t i) { return i >= 4; }
/// The guest register of entry i (-1: none, or an earlier entry has it)
inline int PinnedGuest(const A64::UserConfig& conf, size_t i) {
    const auto& p = conf.pinned_regs;
    return std::find(p.begin(), p.begin() + i, p[i]) == p.begin() + i ? p[i] : -1;
}
inline std::ptrdiff_t PinnedGuestOffset(int guest) {
    return guest == 32 ? JSO(cpsr_nzcv) : guest == 31 ? JSO(sp) : JSO(reg) + static_cast<std::ptrdiff_t>(sizeof(u64)) * guest;
}
/// Stores the pinned registers to the JitState / loads them from it (only: the caller-saved ones)
inline void EmitPinned(BlockOfCode& code, const A64::UserConfig& conf, bool store, bool caller_saved_only = false) {
    for (size_t i = 0; i < kPinnedHosts.size(); i++) {
        const int g = PinnedGuest(conf, i);
        if (g < 0 || (caller_saved_only && !PinnedIsCallerSaved(i))) {
            continue;
        }
        const Xbyak::Reg h = HostLocToReg64(kPinnedHosts[i]).changeBit(g == 32 ? 32 : 64);
        const Xbyak::Address at = code.ptr[code.r15 + PinnedGuestOffset(g)];
        if (store) {
            code.mov(at, h);
        } else {
            code.mov(h, at);
        }
    }
}

class A64EmitX64 final : public EmitX64 {
public:
    A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface);
    ~A64EmitX64() override;

    /**
     * Emit host machine code for a basic block with intermediate representation `block`.
     * @note block is modified.
     */
    BlockDescriptor Emit(IR::Block& block);

    /// x86Sim: emit a hand-written x86 objc_msgSend cache probe for conf.inline_objc_*.
    BlockDescriptor EmitInlineObjCMsgSend(IR::LocationDescriptor descriptor);

    /// x86Sim: persistent translation cache (dyld shared-cache blocks without host calls).
    size_t SavePersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                               u64 cache_lo, u64 cache_hi);
    /// shared_image: map the code from a relocated, linked copy of the file (`<path>.<layout hash>.map`, written by the
    /// first process with this layout when ASLR is off) so processes share its pages (Stage 4 step 2).
    size_t LoadPersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                               u64 cache_lo, u64 cache_hi, bool shared_image = false);
    std::vector<u64> DynamicDescriptors(u64 lo, u64 hi);  // Speed 31 (Jit::GetDynamicDescriptors)
    // x86Sim: fastmem faults taken, blocks retranslated with the address check (X86SIM_A64_PROFILE)
    u64 FastmemFaults() const { return fastmem_faults; }
    static std::string BlockCountHistogram();  // x86Sim: X86SIM_A64_BLOCKCOUNT
    CodePtr EmitInterpStub(const void* fn);  // x86Sim: tiered translation (UserConfig::interpret_threshold)
    u64 CheckedRetranslations() const { return checked_retranslations; }
    std::vector<u64> UsedImageDescriptors(u64 lo, u64 hi);  // RAM 2 (Jit::GetUsedImageDescriptors)
    void ForgetUsedImageBlocks();  // Jit::ForgetUsedImageBlocks
    static std::vector<u64> ReadPersistentDescriptors(const std::string& path, const u8 cache_uuid[16], u64 build_id);
    /// x86Sim Speed 18 (chunked AOT image): when set, Emit appends the block's direct successors (link targets, call
    /// return addresses) here, so a static builder can follow them.
    std::vector<u64>* aot_successors = nullptr;
    /// x86Sim: the block that will be emitted right behind the one being emitted (its descriptor; 0: not known)
    u64 following = 0;
    /// Save only the code from code_off on (one chunk's slot) as an "A64CK01" chunk file; offsets stay slab-absolute.
    size_t SaveChunk(const std::string& path, const u8 cache_uuid[16], u64 build_id, u64 cache_lo, u64 cache_hi, u64 code_off);
    /// Start a chunk: drop every registered block and emit from code_off on.
    void BeginChunk(u64 code_off);
    /// Constant pool bytes of a chunk or image file (empty on failure).
    static std::vector<u8> ReadPersistentPool(const std::string& path);
    /// Restore the union pool and put new constants from byte offset region_off on (parallel builders: disjoint regions).
    void SetConstantPoolRegion(const std::vector<u8>& pool, size_t region_off);

    void ClearCache() override;
    /// x86sim-retail: drops every live-translated block (not the static image's) and gives their memory back: the code
    /// pages (but those holding a pointer in `pinned`), the block, link, fastmem, reloc and range records, the fast
    /// dispatch table. The caller holds the shared lock and knows no thread runs translated code. Returns code bytes
    /// released.
    size_t DropLiveTranslations(const std::vector<CodePtr>& pinned);

    // x86sim: true when any translated (or static-image) block was found in the ranges
    // function_entry: see Jit::InvalidateFunctionEntry
    bool InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges, bool function_entry = false);

    /// x86Sim Speed 8 (shared translations): GetBlock's FastDispatch probe (one atomic 16-byte read of the entry the
    /// dispatcher would use) and fill (only with the shared mutex held).
    CodePtr FastDispatchProbe(u64 location_descriptor) const;
    void FastDispatchFill(u64 location_descriptor, CodePtr code_ptr);
    /// Default on (Speed 9); X86SIM_A64_GETBLOCK_FD=0: the old way (the dispatcher's miss path fills).
    static bool GetBlockFillsFastDispatch();

    // x86Sim: with shared_translations, guards the block map, patch/fastmem info and emission.
    std::recursive_mutex shared_mutex;

    struct PersistEntry {
        u64 location_descriptor;
        CodePtr entrypoint;
        size_t size;
    };
    /// x86Sim: approximate host bytes held by the emitter's maps, one "name MB" list for memlog.
    std::string MemoryReport() const;

    /// x86Sim: emitter-recorded relocation for absolute host Imm64 embeds (AOT stage 4 precursor).
    /// On load: *(u64*)(code_begin + offset) += new_base[kind] - old_base[kind].
    enum class RelocKind : u8 {
        CodeBegin = 0,          // JIT translated-code slab (GetCodeBegin)
        ReturnFromRun = 1,      // dispatcher leave
        ForceReturn = 2,
        TermFastDispatch = 3,   // terminal_handler_fast_dispatch_hint
        TermPopRSB = 4,
        FastDispatchTable = 5,  // fast_dispatch_table.data()
        ObjcHitCounter = 6,
        ObjcMissCounter = 7,
        CallbackThis = 8,       // conf.callbacks
        Count = 9,
    };
    struct RelocEntry {
        u32 offset;  // byte offset from GetCodeBegin()
        RelocKind kind;
    };
    std::vector<RelocEntry, MetaAlloc<RelocEntry, kMetaRelocs>> reloc_entries;

    /// Emit `mov reg, Imm64(value)` and record a reloc when value is relative to `kind`.
    void EmitMovAbs64(const Xbyak::Reg64& reg, u64 value, RelocKind kind);
    // x86Sim Typing 1: the fast dispatch probe inline (see EmitInlineFastDispatch)
    void EmitInlineFastDispatch(IR::LocationDescriptor location, bool in_rax);
    bool block_sets_fpcr = true;  // whether the block being emitted writes FPCR (its exits' FPCR is not its entry's)
    bool InlineFastDispatch() const;
    // x86Sim: return prediction (A64JitState::rsb_codeptrs)
    bool UsesReturnTable(IR::LocationDescriptor location, bool is_single_step) const;
    void EmitReturn(const Xbyak::Reg64& pc, const Xbyak::Reg64& sp);  // jumps out; sp is clobbered
    // x86Sim: guest calls are host calls, guest returns host returns, so the CPU's own return stack predicts them. A guest
    // call is `call target - 1`: every block has a `pop rcx` in front of its entry, so rsp is the same in every block. Behind
    // the call is the return site, a link to the block the guest returns to. Its address is what the call stores in the pair
    // of its SP, and what a return pushes for its `ret`. Only the pairs decide where a return goes: one that does not match
    // its call (longjmp, a stack switch) just is not predicted. Whatever leaves by another way than these keeps the return
    // stack in step where it is cheap: a call that misses calls its handler, a return that misses returns to it.
    // A block that runs on into the next one, or a jump that became a nop, has the kCallEntry as the last byte of an
    // instruction that does nothing (Emit, PatchLink).
    static constexpr u8 kCallEntry = 0x59;  // pop rcx
    void EmitCallEntry(size_t align);  // aligns, and puts the kCallEntry in front
    void EmitCallLink(const IR::LocationDescriptor& target, bool check_halt);
    void EmitReturnSite();
    bool in_call = false;  // the terminal being emitted is a guest call's (after an A64PushReturn)
    IR::LocationDescriptor return_location{0};
    Xbyak::Label return_site;
    bool pc_in_rax = false;  // the A64SetPC being emitted ends the block: its value goes to rax, a miss stores it
    int stub_pc = -1;  // host register of the PC an A64StubGuard compared (ZF: it is the linked target)
    bool lr_is_pc = false;  // the A64PushReturn being emitted, or the next one, pushes the constant just written to X30
    std::vector<A64JitState*> threads;  // under shared_mutex
    void AddThread(A64JitState* s);
    void RemoveThread(A64JitState* s);
    const void* ReturnMiss() const { return terminal_handler_pop_rsb_hint; }
    u32 FastDispatchMask() const { return static_cast<u32>(fast_dispatch_table_mask); }

protected:
    const A64::UserConfig conf;
    A64::Jit* jit_interface;
    BlockRangeInformation<u64> block_ranges;

    // x86Sim: the slot of a location is its PC's low bits (one per instruction), so the probe of a block with FPCR 0 is
    // an and and a compare with the raw PC. An all-zero entry is empty: PC 0 belongs to entry 0, which never holds an
    // all-zero key (EmptyFastDispatchKey). A location with FPCR bits goes to another slot than its PC alone, so the
    // raw PC of a branch to a tagged address never finds it.
    struct FastDispatchEntry {
        u64 location_descriptor = 0;
        const void* code_ptr = nullptr;
    };
    static_assert(sizeof(FastDispatchEntry) == 0x10);
    // x86Sim: 64K entries (1 MB) instead of 1M (16 MB, all touched when cleared): there is one Jit per guest thread
    // x86Sim: 256K entries (4 MB); 64K thrashed with 175K-750K-block hot sets (SpringBoard startup: ~35% in GetBlock).
    // x86Sim Speed 7: set per process before the emitter exists (SetFastDispatchEntries): 64K for daemons.
    const size_t fast_dispatch_table_size = NextFastDispatchEntries();
    const u64 fast_dispatch_table_mask = (fast_dispatch_table_size - 1) << 2;  // of the PC; the byte offset is 4 times that
    static u64 FastDispatchHash(u64 location_descriptor) { return location_descriptor ^ (location_descriptor >> 54); }
    void EmptyFastDispatchEntry(FastDispatchEntry* e);
    static size_t NextFastDispatchEntries();
    // x86Sim: mapped right after the code cache (a fixed address relative to it, so code that embeds the table's
    // address is identical in processes with the same code cache address: shared AOT image). 16-byte atomic entries.
    struct FastDispatchStorage {
        explicit FastDispatchStorage(BlockOfCode& code);
        ~FastDispatchStorage();
        FastDispatchEntry* data() const { return table; }
        FastDispatchEntry* begin() const { return table; }
        FastDispatchEntry* end() const { return table + size; }
        size_t size;
        void fill(const FastDispatchEntry& v) { std::fill(begin(), end(), v); }
        FastDispatchEntry* table;
    } fast_dispatch_table{code};
    // x86Sim: a link site of shared translations: `jcc rel32` (cc: the x64 condition) or `jmp rel32` (kJmp). Linked, it
    // goes to its target's code; a jmp to the code right behind it is a nop. Not linked, it goes to its way out,
    // `mov rax, pc; jmp unlinked`: in the cold area, or behind the block (LateWayOut). Linking changes the rel32, of a
    // jmp all 5 bytes, at once (PatchCode).
    // The guest's calls too: `call rel32` (kCall), to the kCallEntry in front of the target's entry.
    static constexpr int kJmp = -1, kCall = -2;
    void EmitLink(int cc, const IR::LocationDescriptor& target, const void* unlinked);
    void PatchLink(PatchInformation::Kind kind, CodePtr site, u32 stub, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) override;
    // Where a site that is not linked goes
    static const u8* WayOut(const u8* site, u32 stub, const IR::LocationDescriptor& target_desc);
    static constexpr size_t SiteSize(PatchInformation::Kind kind) { return kind == PatchInformation::JCC ? 6 : 5; }
    // A saved link of a code section of that size
    static bool ValidLink(u32 site_off, u32 kind, u64 code_size) {
        const auto k = static_cast<PatchInformation::Kind>(kind & 0xFF);
        return k == PatchInformation::FALL || (k <= PatchInformation::CALL && u64(site_off) + SiteSize(k) <= code_size);
    }
    struct LateWayOut {
        const u8* site;
        u64 pc;
        const void* unlinked;
    };
    std::vector<LateWayOut> late_ways_out;  // of the block being emitted
    void EmitLateWaysOut();
    const u8* link_end = nullptr;  // the end of the last link site and its halt exit: nothing runs on from here but a nop
    // x86Sim: in a builder (aot_successors) a block that is translated right behind the jump to it takes the jump's place: the
    // block before it runs on into it (PatchInformation::FALL). The jump that ends at link_end:
    struct Jump {
        const u8* begin = nullptr;  // with its prefixes (null: none)
        u32 size = 0;
        u32 site = 0;  // PatchTable::Added
        u64 from = 0, target = 0;
    };
    Jump last_jump;
    u64 emitting = 0;  // the block being emitted
    Jump TakeJump(u64 location);
    void KeepJump(const Jump& jump, const std::array<u8, 16>& bytes);
    // x86Sim: what a block hardly ever runs (the ways out while it is not linked, or halted) does not lie between the
    // blocks, where it was a third of the bytes of small ones, but in cold areas: pieces of the code space, each for the
    // code behind it. X86SIM_A64_COLD_AREAS=0: behind each block.
    const bool cold_on;
    u8* cold_at = nullptr;
    u8* cold_end = nullptr;
    const u8* cold_from = nullptr;                   // where the code began that the areas' size follows
    std::vector<std::pair<u32, u32>> cold_areas;     // (offset from the code's begin, size), saved with the code
    u64 loaded_code_size = 0;                        // of a file's code at the code's begin (LoadPersistentCache)
    void ReserveCold();
    bool ColdRoom(size_t bytes) const { return cold_on && cold_at + bytes + 16 <= cold_end; }
    template<typename F>
    const u8* EmitCold(size_t align, F&& emit) {
        const CodePtr back = code.getCurr();
        code.SetCodePtr(cold_at);
        code.align(align);
        const u8* const at = code.getCurr<const u8*>();
        emit();
        cold_at = code.getCurr<u8*>();
        ASSERT(cold_at <= cold_end);
        code.SetCodePtr(back);
        return at;
    }
    void ClearFastDispatchTable();
    // x86Sim Perf 14: pinned guest registers (UserConfig::pinned_regs) in kPinnedHosts
    std::optional<Xbyak::Reg64> PinnedHost(int guest) const {
        for (size_t i = 0; i < kPinnedHosts.size(); i++) {
            if (conf.pinned_regs[i] == guest) {
                return HostLocToReg64(kPinnedHosts[i]);
            }
        }
        return std::nullopt;
    }
    // x86Sim: decides, before the block is emitted, which values are computed in the host register of the pinned guest
    // register they go to, and which low parts of a register are read in place (IR::Inst's backend flags)
    void PlanValues(A64EmitContext& ctx);
    // x86Sim: x9 = x9 op y with neither x9 used otherwise: op [state], y. The operation leaves the block's list (its
    // operand is emitted here); add and sub of a constant have a form that keeps the host flags. SUBS too, where it is.
    void PlanStateOps(A64EmitContext& ctx);
    void EmitStateOp(A64EmitContext& ctx, IR::Inst* op, const Xbyak::Address& addr);
    // x86Sim: ADD x, y, z, LSL #1-3: the shift goes into the LEA (IR::Inst::GetIndexShift)
    void PlanIndexShifts(A64EmitContext& ctx);
    static bool StateOpKeepsFlags(const IR::Inst* op) { return op->GetOpcode() == IR::Opcode::Add64; }
    void EmitGetPinned(A64EmitContext& ctx, IR::Inst* inst, const Xbyak::Reg64& pinned, bool is_32bit);
    void EmitSetPinned(A64EmitContext& ctx, IR::Inst* inst, size_t arg, const Xbyak::Reg64& pinned, bool is_32bit);
    void EmitPinnedStore() { EmitPinned(code, conf, true); }
    void EmitPinnedLoad() { EmitPinned(code, conf, false); }
    // Ends the thread's reservation (CLREX, and svc: the kernel returns with an ERET)
    void EmitEndReservation();
    // For the memory fallbacks: subroutines that store and load them (except A64JitState::pinned_in_state)
    void GenPinnedAccessors();
    const void* pinned_store = nullptr;
    const void* pinned_load = nullptr;
    void LoadGuestX(const Xbyak::Reg64& dst, int guest);
    void StoreGuestX(int guest, const Xbyak::Reg64& src);
    FastDispatchEntry* FastDispatchSlot(u64 location_descriptor) const;

    void (*memory_read_128)();
    void (*memory_write_128)();
    void (*memory_exclusive_write_128)();
    void GenMemory128Accessors();

    // x86Sim: (ordered, bitsize, address register, value register) -> the fallback: ~2K each, made once per process and only
    // looked up. GenFastmemFallbacks emits those of one (ordered, address register) behind each other, 16-byte aligned: 2
    // bytes each, from the first one's address (15 KB in all; as sorted vectors they were 190 KB in every process).
    struct FallbackMap {
        using Fn = void (*)();
        using Key = std::tuple<bool, size_t, int, int>;
        Fn operator[](const Key& key) const {  // null: there is none
            const u16 at = offsets[Index(key)];
            return at ? reinterpret_cast<Fn>(groups[Group(key)] + (u64{at} << 4)) : nullptr;
        }
        void Set(const Key& key, Fn fn) {
            const u64 at = reinterpret_cast<u64>(fn);
            u64& group = groups[Group(key)];
            if (!group) {
                group = at - 16;
            }
            ASSERT(at > group && (at - group) % 16 == 0 && (at - group) >> 4 <= 0xFFFF);
            offsets[Index(key)] = static_cast<u16>((at - group) >> 4);
        }
        template<typename F>
        void ForEach(F&& f) const {
            for (size_t i = 0; i < offsets.size(); i++) {
                const Key key{i >= kPerOrder, size_t{8} << (i / 256 % 5), static_cast<int>(i / 16 % 16), static_cast<int>(i % 16)};
                if (const Fn fn = (*this)[key]) {
                    f(key, fn);
                }
            }
        }

    private:
        static constexpr size_t kPerOrder = 5 * 16 * 16;
        static size_t Group(const Key& key) { return std::get<0>(key) * 16 + std::get<2>(key); }
        static size_t Index(const Key& key) {
            return std::get<0>(key) * kPerOrder + static_cast<size_t>(std::countr_zero(std::get<1>(key) / 8)) * 256 + std::get<2>(key) * 16 + std::get<3>(key);
        }
        std::array<u64, 2 * 16> groups{};
        std::array<u16, 2 * kPerOrder> offsets{};
    };
    FallbackMap read_fallbacks;
    FallbackMap write_fallbacks;
    FallbackMap exclusive_write_fallbacks;
    void GenFastmemFallbacks();

    const void* terminal_handler_pop_rsb_hint;  // x86Sim: a return without a prediction: dispatches to X30
    const void* terminal_handler_return_miss;   // ... in place of a `ret`
    const void* terminal_handler_call_dispatch;  // x86Sim: a guest call that is not linked: called, the guest PC in rax
    const void* terminal_handler_rsb_stale = nullptr;  // drops this thread's pairs (rcx: the new generation), dispatches
    const void* terminal_handler_fast_dispatch_hint = nullptr;
    // x86Sim Load 1: unlinked shared link sites jump here with the guest PC in rax (EmitLink)
    const void* terminal_handler_store_pc_dispatch = nullptr;
    const void* terminal_handler_store_pc_return = nullptr;
    const void* terminal_handler_store_pc_halt = nullptr;  // out of the run loop
    // x86Sim Perf 1: the code pointer pushed for a return whose block is not linked (not translated yet, or a site in the
    // mapped AOT image, whose sites are only linked at load to blocks of the image): the dispatch to X30, which probes
    // the table inline and calls LookupBlock only on a real miss. Like a FastDispatchHint terminal it does not check
    // halt_reason (CheckHalt terminals do: every svc block).
    CodePtr UnlinkedRsbTarget() const {
        return static_cast<CodePtr>(terminal_handler_pop_rsb_hint);
    }
    void GenTerminalHandlers();

    // Microinstruction emitters
    void EmitPushRSB(EmitContext& ctx, IR::Inst* inst);
#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) void EmitA64##name(A64EmitContext& ctx, IR::Inst* inst);
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const override;

    // Fastmem information
    using DoNotFastmemMarker = std::tuple<IR::LocationDescriptor, unsigned>;
    // x86Sim: keep the fault→fallback map to two u64s. The marker/recompile flag live in a
    // side map that stays empty when recompile_on_fastmem_failure is false (our default),
    // shrinking ~1.5M-entry bucket storage from ~224 MB (56 B/entry) to ~128 MB (32 B/entry).
    FastmemTable fastmem_patch_info;
    // x86Sim RAM 3 (under the fastmem callback's lock): fastmem faults; fault rip -> count; blocks retranslated with
    // the inline address check after one of their sites faulted kCheckAfterFaults times (unchecked fastmem only).
    u64 fastmem_faults = 0;
    std::map<u64, u64> fault_sites;
    tsl::robin_set<u64> checked_blocks;
    // x86Sim Perf 1d: the image block containing a host address, without a scan of every block (OnFastmemFault): the
    // image's blocks by offset, in the mapped .idx (4 bytes a block), as built by each process they would read the whole
    // block array under the emitter lock.
    const u32* static_by_code = nullptr;  // in the .idx, or own_by_code; null: not built yet
    std::vector<u32> own_by_code;         // without a mapped .idx
    std::vector<u32> BlocksByCode() const;
    std::optional<u64> StaticImageBlockAt(u64 off);
    size_t checked_retranslations = 0;
    static constexpr u64 kCheckAfterFaults = 8;
    void OnFastmemFault(u64 rip);
public:
    /// x86Sim: the location descriptor of the block (dynamic or static image) whose code contains host address rip.
    std::optional<u64> BlockContaining(u64 rip);
    u64* shared_invalidate_gen = nullptr;  // SharedCode::invalidate_gen (bumped when a block is retranslated checked)
protected:
    std::vector<FastmemTable::StaticEntry> static_fm_own;  // static fastmem sites when the index file is not mapped
    void PublishStaticIndex(const std::string& idx_path, std::vector<FastmemTable::StaticEntry> fm, std::vector<u64> cbs, bool complete);
    bool MapStaticIndex(const std::string& idx_path, u8* begin);
    tsl::robin_map<u64, DoNotFastmemMarker> fastmem_recompile_markers;
    std::set<DoNotFastmemMarker> do_not_fastmem;
    std::optional<DoNotFastmemMarker> ShouldFastmem(A64EmitContext& ctx, IR::Inst* inst) const;
    FakeCall FastmemCallback(u64 rip);
    // x86Sim: folded [base + index * scale + disp] accesses (A64EmitContext::folded)
    void FoldAddresses(A64EmitContext& ctx);
    void SinkPinnedAdds(A64EmitContext& ctx);
    // x86Sim: sign extensions and moves to a vector register that a load does itself (IR::Inst::LoadAs)
    void PlanLoads(A64EmitContext& ctx);
    // x86Sim: writes of guest registers that only a fault can see (IR::Inst::kStoreLate). An access after such a write has a
    // record behind the block of what its fault has to store: kLateRecord, a count, and a guest and a host register each.
    // Its patch info points there in place of the instruction after the access.
    static constexpr u8 kLateRecord = 0x06;  // (no instruction starts with it)
    void PlanLateStores(A64EmitContext& ctx);
    bool StoresLate(A64EmitContext& ctx, IR::Inst* inst, Argument& value, int guest);
    void AddFastmemSite(A64EmitContext& ctx, u64 location, const void* fallback);
    void EmitLateRecords(A64EmitContext& ctx);
    // The base of an access: a constant address near a constant that is in a register is folded too
    static Xbyak::Reg64 UseAddress(A64EmitContext& ctx, Argument& address, bool ordered, FoldedAddress& near_constant, const FoldedAddress*& folded);
    static Xbyak::RegExp FoldedOffset(A64EmitContext& ctx, RegAlloc::ArgumentInfo& args, const FoldedAddress* folded);
    // The register a folded access's fallback takes the address in: not the one of its value (-1: that is a vector)
    static int FoldedAddrReg(int value) { return value == 0 ? 1 : 0; }
    void FaultAdjust(u64 rip, FakeCall& fc);
    // The register in which the fallback of an access that has its value in a vector register takes or leaves it: rdx, or
    // rcx when a store has its address in rdx
    static int XmmFaultReg(int vaddr, bool folded, bool write) { return write && !folded && vaddr == 2 ? 1 : 2; }
    void GenFoldedRestore();
    std::vector<std::pair<IR::Inst*, size_t>> fold_scratch;
    std::array<u64, 3> folded_restore{};  // rax, rcx, rdx
    // What is left to do after the fallback of a sign-extending load, per size and register
    static size_t LoadFinishIndex(size_t from, size_t to, int reg) { return (from == 32 ? 4 : (from == 16 ? 2 : 0) + (to == 64)) * 16 + static_cast<size_t>(reg); }
    std::array<u64, 5 * 16> load_finish{};
    std::array<u64, 16> load_finish_xmm{};  // of a load to a vector register: from rdx, which it restores

    // Memory access helpers
    void EmitCheckMemoryAbort(A64EmitContext& ctx, IR::Inst* inst, Xbyak::Label* end = nullptr);
    void EmitAtomicCAS(A64EmitContext& ctx, IR::Inst* inst, size_t log2);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryRead(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryWrite(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemoryInline(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemoryInline(A64EmitContext& ctx, IR::Inst* inst);

    // Terminal instruction emitters
    void EmitStoreHostFlags(bool borrow_implied, bool no_overflow);
    // EmitContext::nzcv_borrow_implied / nzcv_no_overflow of the NZCV that NzcvStore::AtExit stores
    bool exit_borrow_implied = false;
    bool exit_no_overflow = false;
    IR::NzcvRecipe exit_recipe;
    void EmitStoreNzcvRecipe(const IR::NzcvRecipe& recipe);
    // x86Sim: a side exit's taken path (EmitA64SideExitIf/IfBit)
    void EmitSideExitLink(A64EmitContext& ctx, IR::LocationDescriptor target);
    bool side_exit_zf_is_bit = false;  // the IsZero emitted right before left ZF = the side exit's bit
    void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;

    // Patching
    void Unpatch(const IR::LocationDescriptor& target_desc) override;
    void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) override;
    void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) override;
    void EmitPatchRel32(u8 opcode, CodePtr target);
    void AlignPatch(size_t offset, size_t size);  // the bytes [offset, offset + size) of the next instruction will be patched
    static void PatchCode(const void* at, const void* bytes, size_t size);
    void EmitCondBranch(u8 cc, const IR::Terminal& then_, const IR::Terminal& else_, IR::LocationDescriptor initial_location, bool is_single_step, bool store_nzcv);
    u64 next_pc = 0;  // the instruction after the block being emitted
    bool Follows(const IR::Terminal& way) const;  // way out `way` leads to `following`
};

}  // namespace Dynarmic::Backend::X64
