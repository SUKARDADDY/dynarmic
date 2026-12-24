/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <sys/mman.h>
#include "dynarmic/common/vma_name.h"
#include <new>

#include <mcl/assert.hpp>
#include <mcl/bitsizeof.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>
#include <xbyak/xbyak.h>
#include <xbyak/xbyak_util.h>

#include "dynarmic/backend/exception_handler.h"
#include "dynarmic/backend/x64/reg_alloc.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/ir/location_descriptor.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::IR {
class Block;
class Inst;
}  // namespace Dynarmic::IR

namespace Dynarmic {
enum class OptimizationFlag : u32;
}  // namespace Dynarmic

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

using A64FullVectorWidth = std::integral_constant<size_t, 128>;

// Array alias that always sizes itself according to the given type T
// relative to the size of a vector register. e.g. T = u32 would result
// in a std::array<u32, 4>.
template<typename T>
using VectorArray = std::array<T, A64FullVectorWidth::value / mcl::bitsizeof<T>>;

template<typename T>
using HalfVectorArray = std::array<T, A64FullVectorWidth::value / mcl::bitsizeof<T> / 2>;

// x86Sim: when a NZCV that is in the host flags only has to be stored: where it is set (the flags or the block's recipe),
// or on the way out through the block's If terminal, as each side needs it (Term::LinkBlock::nzcv_need), or never
enum class NzcvStore { Now, RecipeNow, AtExit, Never };

struct EmitContext {
    EmitContext(RegAlloc& reg_alloc, IR::Block& block);
    virtual ~EmitContext();

    void EraseInstruction(IR::Inst* inst);

    virtual FP::FPCR FPCR(bool fpcr_controlled = true) const = 0;

    virtual bool HasOptimization(OptimizationFlag flag) const = 0;

    RegAlloc& reg_alloc;
    IR::Block& block;

    std::vector<std::function<void()>> deferred_emits;

    // x86Sim: the op being emitted leaves the NZCV of its GetNZCVFromOp in the host flags only, in the sub form
    // (nzcv_util.h); the SetNZCV right after them is the only use and stores it when something needs the stored word
    bool nzcv_in_host_flags = false;
    // x86Sim: ... and it is a logical operation none of whose readers use the borrow (always 1: the guest's C is 0): the
    // host's CF stays 0, and the store sets it in the word
    bool nzcv_borrow_implied = false;
    // x86Sim: ... and its V is 0 whatever the operands are: stored with S set in place of L
    bool nzcv_no_overflow = false;

    // x86Sim: the value whose computation left ZF = (value == 0), while only moves were emitted since: IsZero needs no test
    const IR::Inst* zf_value = nullptr;
    bool ZeroFlagIsOf(const IR::Value& v) const { return !v.IsImmediate() && v.GetInst() == zf_value; }

    // x86Sim: a vector whose bits 64-127 its producer cleared (movq, or a load of 8 bytes)
    static bool IsZeroUpper(const IR::Value& v) {
        if (v.IsImmediate()) {
            return false;
        }
        switch (v.GetInst()->GetOpcode()) {
        case IR::Opcode::VectorZeroUpper:
        case IR::Opcode::ZeroExtendLongToQuad:
        case IR::Opcode::A64GetS:
        case IR::Opcode::A64GetD:
            return true;
        default:
            return false;
        }
    }
    // x86Sim: a value that was loaded with the extension its user (this argument's) stands for (IR::Inst::LoadAs)
    static bool IsLoadedAs(const IR::Value& v, IR::Inst::LoadAs as) {
        return !v.IsImmediate() && v.GetInst()->GetLoadAs() == as;
    }
    // x86Sim: a U32 value whose producer writes a 32-bit register (so bits 32-63 of its host register are zero; spills
    // and moves keep all 64 bits), or a U8 / U16 one read from memory with movzx
    static bool IsZeroExtended32(const IR::Value& v) {
        if (v.IsImmediate()) {
            return false;
        }
        const IR::Inst* i = v.GetInst();
        if (i->HasBackendFlag(IR::Inst::kUpperBitsUnknown) || i->HasBackendFlag(IR::Inst::kLowPartInPlace)) {
            return false;
        }
        switch (i->GetOpcode()) {
        case IR::Opcode::A64GetW:
        case IR::Opcode::A64ReadMemory8:
        case IR::Opcode::A64ReadMemory16:
        case IR::Opcode::A64ReadMemory32:
        case IR::Opcode::Add32:
        case IR::Opcode::Sub32:
        case IR::Opcode::Mul32:
        case IR::Opcode::UnsignedDiv32:
        case IR::Opcode::And32:
        case IR::Opcode::AndNot32:
        case IR::Opcode::Or32:
        case IR::Opcode::Eor32:
        case IR::Opcode::Not32:
        case IR::Opcode::ConditionalSelect32:
        case IR::Opcode::LeastSignificantWord:
        case IR::Opcode::MostSignificantWord:
        case IR::Opcode::ReplicateBit32:
        case IR::Opcode::ByteReverseWord:
        case IR::Opcode::CountLeadingZeros32:
        case IR::Opcode::CountTrailingZeros32:
        case IR::Opcode::ReverseBits32:
        case IR::Opcode::SignExtendByteToWord:
        case IR::Opcode::SignExtendHalfToWord:
        case IR::Opcode::ZeroExtendByteToWord:
        case IR::Opcode::ZeroExtendHalfToWord:
        case IR::Opcode::A64ExclusiveWriteMemory8:
        case IR::Opcode::A64ExclusiveWriteMemory16:
        case IR::Opcode::A64ExclusiveWriteMemory32:
        case IR::Opcode::A64ExclusiveWriteMemory64:
        case IR::Opcode::A64ExclusiveWriteMemory128:
            return true;
        case IR::Opcode::LogicalShiftLeft32:
        case IR::Opcode::LogicalShiftRight32:
        case IR::Opcode::ArithmeticShiftRight32:
        case IR::Opcode::RotateRight32:
        case IR::Opcode::LogicalShiftLeftMasked32:
        case IR::Opcode::LogicalShiftRightMasked32:
        case IR::Opcode::ArithmeticShiftRightMasked32:
            // by a constant other than 0: a 32-bit shift that writes its register
            return i->GetArg(1).IsImmediate() && (i->GetArg(1).GetImmediateAsU64() & 31) != 0;
        default:
            return false;
        }
    }
};

using SharedLabel = std::shared_ptr<Xbyak::Label>;

inline SharedLabel GenSharedLabel() {
    return std::make_shared<Xbyak::Label>();
}

// x86Sim: the hash of the per-process block maps (block_descriptors, patch_information's heads). std::hash<u64> is
// the identity in libstdc++, and tsl's power-of-two policy masks its low bits: guest PCs are 4-aligned and clustered,
// so 3 of 4 buckets were never used and inserts walked long Robin Hood chains (at load factor 0.9, past 100% of the
// buckets in use): 20% of SpringBoard's CPU in a boot without the translation cache went to those two inserts.
// Fibonacci hashing, as LockFreeBlockMap's.
struct PcHash {
    size_t operator()(u64 k) const noexcept { return (k * 0x9E3779B97F4A7C15ull) >> 24; }
};
struct LocationHash {
    size_t operator()(const IR::LocationDescriptor& x) const noexcept { return PcHash{}(x.Value()); }
};

class EmitX64 {
public:
    struct BlockDescriptor {
        CodePtr entrypoint;  // Entrypoint of emitted code
        u32 size;            // Length in bytes of emitted code
        u32 persistable = 0; // x86Sim: no host calls, may go to the persistent cache (was a separate vector)
    };

    explicit EmitX64(BlockOfCode& code);
    virtual ~EmitX64();

    /// Looks up an emitted host block in the cache.
    /// (callers hold the emitter lock)
    std::optional<BlockDescriptor> GetBasicBlock(IR::LocationDescriptor descriptor);
    /// x86Sim: lock-free GetBasicBlock for the dispatcher hit path (shared translations: GetBasicBlock needs the
    /// shared mutex, this does not): the AOT image's (immutable) index, then the live-translated blocks.
    CodePtr LookupEntrypoint(IR::LocationDescriptor descriptor) const {
        const u64 k = descriptor.Value();
        if (const StaticImage::Block* const b = static_image.Find(k)) {
            return static_image.code_begin + b->off;
        }
        return lf_map.Lookup(k);
    }
    /// x86Sim debug (GETBLOCK_FD_VERIFY): descriptor whose block starts at ep (block_descriptors, then the static
    /// image); 0 if none. Linear; call only on a mismatch, with the shared mutex held.
    u64 OwnerOf(CodePtr ep) const;

    /// Empties the entire cache.
    virtual void ClearCache();

    /// Invalidates a selection of basic blocks.
    /// x86Sim: returns them with the blocks that run on into one of them (PatchInformation::FALL), which go too
    tsl::robin_set<IR::LocationDescriptor> InvalidateBasicBlocks(tsl::robin_set<IR::LocationDescriptor> locations);

protected:
    // Microinstruction emitters
#define OPCODE(name, type, ...) void Emit##name(EmitContext& ctx, IR::Inst* inst);
#define A32OPC(...)
#define A64OPC(...)
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    virtual std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const = 0;
    void EmitAddCycles(size_t cycles);
    Xbyak::Label EmitCond(IR::Cond cond);
    BlockDescriptor RegisterBlock(const IR::LocationDescriptor& location_descriptor, CodePtr entrypoint, size_t size);
    void PushRSBHelper(Xbyak::Reg64 loc_desc_reg, Xbyak::Reg64 index_reg, IR::LocationDescriptor target, bool loc_desc_loaded = false);
    // x86Sim Perf 14: the guest NZCV (x64 flag layout) kept in a host register (UserConfig::pinned_regs entry 32)
    std::optional<Xbyak::Reg32> nzcv_pinned;
    // x86Sim Perf 21: the host flags still are the guest NZCV just set (SetNZCV right after the arithmetic, nothing that
    // changes them emitted since), in the sub form: EmitCond branches on them directly
    bool host_flags_hold_nzcv = false;
    // x86Sim: for the SetNZCV being emitted, or the last one
    NzcvStore nzcv_store = NzcvStore::Now;
    // x86Sim: the host condition (the low nibble of jcc / setcc / cmovcc) for cond on host flags in the sub form
    static u8 HostCond(IR::Cond cond);
    // x86Sim: tests the stored NZCV word (sub form) for cond and returns the host condition that is true when cond is.
    // tmp is needed when TestNeedsTmp says so
    u8 TestStoredNzcv(IR::Cond cond, Xbyak::Reg32 tmp);
    bool TestNeedsTmp(IR::Cond cond) const;
    // x86Sim: bit 0 of tmp = L of the stored word (the other bits: anything)
    void EmitStoredL(Xbyak::Reg32 tmp);
    // x86Sim: whether the stored word has L or S (nzcv_util.h): known after a store in the same block
    enum class StoredL { Unknown, InBit0, IsN };
    StoredL stored_l = StoredL::Unknown;
    void EmitConditionalSelect(EmitContext& ctx, IR::Inst* inst, int bitsize);
    // x86Sim Perf 22: ZF is the check bit just set (SetCheckBit of an IsZero emitted right before, nothing since)
    bool host_zf_is_check_bit = false;
    // x86Sim: CF is the check bit just set (SetCheckBit of a TestBit emitted right before, nothing since)
    bool host_cf_is_check_bit = false;
    // x86Sim: the IsZero / TestBit being emitted only feeds the SetCheckBit right after it, which is the block's last
    // instruction before a CheckBit terminal: it sets the host flag only (no setcc), and that SetCheckBit stores nothing
    bool check_bit_flag_only = false;

    void EmitVerboseDebuggingOutput(RegAlloc& reg_alloc);

    // Terminal instruction emitters
    void EmitTerminal(const IR::Terminal& terminal, IR::LocationDescriptor initial_location, bool is_single_step);
    virtual void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;

    // Patching
    // x86Sim: one tagged vector instead of four std::vectors (96 B/value → 24 B).
    // With ~1M pending link targets that cut the robin_map bucket array ~224 MB → ~80 MB.
    struct PatchInformation {
        // CALL: a guest call's `call rel32` (A64EmitX64::EmitCallLink).
        // FALL: no jump: the target's code is right behind the block. Nothing to patch: when the target goes, so does the
        // block (InvalidateBasicBlocks). Only in the static image (Fall)
        enum Kind : u8 { JG = 0, JZ = 1, JMP = 2, MOV_RCX = 3, JCC = 4, CALL = 5, FALL = 6 };
    };
    // x86Sim (Speed 6): link sites per target as singly linked lists in one pool: a robin_map target -> head (index+1)
    // and 12 bytes per site (site pointer tagged with the kind in its top bits, next index). Was a robin_map of
    // std::vector (40 B buckets for every block ever registered, since Patch() used operator[]): SpringBoard 195 MB.
    class PatchTable {
    public:
        // x86Sim (Speed 11): robin hood probing stays short at 0.9; the default 0.5 left half of the 24 B buckets empty
        PatchTable() { heads.max_load_factor(0.9f); }
        // x86sim-retail: empty, its memory given back (clear keeps the bucket arrays and the vectors' capacity)
        void Release() {
            decltype(heads){}.swap(heads);
            heads.max_load_factor(0.9f);
            decltype(sites){}.swap(sites);
            decltype(next){}.swap(next);
        }
        // stub: how many 16-byte units the site's way out lies before it (0: behind it, in the block; A64EmitX64::EmitLink)
        void Add(const IR::LocationDescriptor& target, PatchInformation::Kind kind, CodePtr site, u32 stub = 0) {
            u32& head = heads[target.Value()];
            ASSERT(stub <= kMaxStub && reinterpret_cast<u64>(site) <= kSiteMask);
            sites.push_back(reinterpret_cast<u64>(site) | (static_cast<u64>(stub) << 47) | (static_cast<u64>(kind) << 61));
            next.push_back(head);
            head = static_cast<u32>(sites.size());
        }
        u32 Added() const { return static_cast<u32>(sites.size()); }
        /// The site that was the n-th to be added (Added() then) needs no patching any more
        void Fall(u32 n) {
            sites[n - 1] |= u64(7) << 61;
        }
        bool count(const IR::LocationDescriptor& target) const { return heads.count(target.Value()) != 0; }
        template<typename F>
        void ForEachSite(const IR::LocationDescriptor& target, F&& f) const {
            const auto it = heads.find(target.Value());
            for (u32 i = it == heads.end() ? 0 : it->second; i; i = next[i - 1]) {
                if (Falls(sites[i - 1])) {
                    continue;
                }
                f(static_cast<PatchInformation::Kind>(sites[i - 1] >> 61), reinterpret_cast<CodePtr>(sites[i - 1] & kSiteMask), Stub(sites[i - 1]));
            }
        }
        template<typename F>
        void ForEach(F&& f) const {
            for (const auto& [target, head] : heads) {
                for (u32 i = head; i; i = next[i - 1]) {
                    if (Falls(sites[i - 1])) {
                        continue;
                    }
                    f(target, static_cast<PatchInformation::Kind>(sites[i - 1] >> 61), reinterpret_cast<CodePtr>(sites[i - 1] & kSiteMask), Stub(sites[i - 1]));
                }
            }
        }
        void clear() {
            heads.clear();
            sites.clear();
            next.clear();
        }
        size_t size() const { return heads.size(); }
        size_t MemoryBytes() const { return heads.bucket_count() * 24 + sites.capacity() * 8 + next.capacity() * 4; }
        static constexpr u32 kMaxStub = (1u << 14) - 1;

    private:
        static bool Falls(u64 site) { return (site >> 61) == 7; }
        static constexpr u64 kSiteMask = (u64(1) << 47) - 1;
        static u32 Stub(u64 site) { return static_cast<u32>(site >> 47) & kMaxStub; }
        tsl::robin_map<u64, u32, PcHash, std::equal_to<u64>, MetaAlloc<std::pair<u64, u32>, kMetaLinks>> heads;
        std::vector<u64, MetaAlloc<u64, kMetaLinks>> sites;
        std::vector<u32, MetaAlloc<u32, kMetaLinks>> next;
    };
    void Patch(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr);
    // x86Sim: shared translations. Patch sites are aligned so a link/unlink is one atomic store (other threads may be
    // executing the site); `patching` tells EmitPatch* whether it rewrites an existing site.
    bool atomic_patch_sites = false;
    bool patching = false;
    virtual void Unpatch(const IR::LocationDescriptor& target_desc);
    virtual void EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr = nullptr) = 0;
    virtual void EmitPatchMovRcx(CodePtr target_code_ptr = nullptr) = 0;
    // x86Sim: a jump or call site of shared translations (A64EmitX64::EmitLink)
    virtual void PatchLink(PatchInformation::Kind, CodePtr /*site*/, u32 /*stub*/, const IR::LocationDescriptor&, CodePtr /*target_code_ptr*/) {}

    // State
    BlockOfCode& code;
    ExceptionHandler exception_handler;
    tsl::robin_map<IR::LocationDescriptor, BlockDescriptor, LocationHash, std::equal_to<IR::LocationDescriptor>,
                   MetaAlloc<std::pair<IR::LocationDescriptor, BlockDescriptor>, kMetaBlocks>>
        block_descriptors;
    // x86Sim: insert-only open-addressing mirror of block_descriptors (key -> entrypoint), written under the shared
    // mutex (single writer), read without it. Removal clears the code pointer and keeps the key, so probe chains stay
    // intact. A reader may get an entrypoint that is invalidated right after; the locked path had the same window.
    struct LockFreeBlockMap {
        struct Entry {
            std::atomic<u64> key{0};
            std::atomic<CodePtr> code{nullptr};
        };
        struct Table {
            u64 mask;
            u64 pad;
            Entry e[1];
        };
        // Grows by doubling at 75% load; the old table is published away, then zeroed with MADV_DONTNEED (kept
        // mapped), so a reader still probing it sees empty keys = miss.
        std::atomic<Table*> table{nullptr};
        size_t used = 0;
        LockFreeBlockMap();
        ~LockFreeBlockMap();
        static size_t Hash(u64 k) { return (k * 0x9E3779B97F4A7C15ull) >> 24; }
        CodePtr Lookup(u64 k) const {
            const Table* t = table.load(std::memory_order_acquire);
            for (size_t i = Hash(k) & t->mask;; i = (i + 1) & t->mask) {
                const u64 e = t->e[i].key.load(std::memory_order_acquire);
                if (e == k) return k ? t->e[i].code.load(std::memory_order_acquire) : nullptr;
                if (e == 0) return nullptr;
            }
        }
        void Set(u64 k, CodePtr c);
        void Clear();
        size_t MemoryBytes() const { return (table.load()->mask + 1) * sizeof(Entry); }
        static Table* Alloc(size_t n);
        static void Insert(Table* t, u64 k, CodePtr c);
    } lf_map;
    PatchTable patch_information;

    // x86Sim (Speed 7): the AOT image's metadata as sorted arrays, in a file mapped shared by every process with the
    // same layout (or private arrays). Was copied into block_descriptors/lf_map/patch_information/block_ranges/
    // fastmem for all ~1M blocks in every AOT process (~300 MB each). Blocks, link sites and PC ranges are queried
    // here, and a process writes only a used bit per block: with 10M blocks an entry per used block in a map of the
    // process's own (a binary search of the whole array, a lock and ~800 page faults of a growing table per launch)
    // cost more than looking in the shared index each time. Image-internal sites are linked in the mapped code already.
    // Invalidated blocks get a dead bit and are never found here again.
    struct StaticImage {
        struct Block {
            u64 desc;
            u32 off;   // entrypoint - code begin
            u32 size;
        };
        struct Link {
            u64 target;
            u32 site_off;
            u32 kind;  // PatchInformation::Kind, and the site's stub << 8 (PatchTable::Add)
            // FALL: site_off and the bits above the kind are the PC of the block that runs on into target
            static Link Fall(u64 target, u64 from) {
                return {target, static_cast<u32>(from), PatchInformation::FALL | static_cast<u32>(Pc(from) >> 32) << 8};
            }
            u64 From() const { return (target & ~Pc(~u64(0))) | u64(kind >> 8) << 32 | site_off; }
        };
        bool active = false;
        u8* code_begin = nullptr;
        const Block* blocks = nullptr;  // sorted by (Pc(desc), desc)
        size_t n_blocks = 0;
        const Link* links = nullptr;  // sorted by target
        size_t n_links = 0;
        // pages[i] ... pages[i + 1]: the blocks whose PC is in the i-th kPage bytes from first_pc on (null: search all)
        static constexpr u64 kPage = 1024;
        const u32* pages = nullptr;
        size_t n_pages = 0;
        u64 first_pc = 0;
        // x86Sim (RAM 2): one bit per image block, in fresh anonymous zero pages instead of a zero-filled vector.
        // assign() wrote every word (~0.5 MB per bitset per process for a 4.2M-block image, all private dirty);
        // here a page becomes resident only when a bit in it is set.
        struct ZeroBits {
            u64* w = nullptr;
            size_t n = 0;  // words
            ZeroBits() = default;
            ZeroBits(const ZeroBits&) = delete;
            ZeroBits& operator=(const ZeroBits&) = delete;
            ZeroBits(ZeroBits&& o) noexcept : w(o.w), n(o.n) { o.w = nullptr; o.n = 0; }
            ZeroBits& operator=(ZeroBits&& o) noexcept {
                if (this != &o) {
                    Free();
                    w = o.w;
                    n = o.n;
                    o.w = nullptr;
                    o.n = 0;
                }
                return *this;
            }
            ~ZeroBits() { Free(); }
            void Free() {
                if (w) munmap(w, n * sizeof(u64));
                w = nullptr;
                n = 0;
            }
            void assign(size_t words, u64 /*zero*/) {
                Free();
                if (!words) return;
                void* p = mmap(nullptr, words * sizeof(u64), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
                if (p == MAP_FAILED) throw std::bad_alloc();
                w = static_cast<u64*>(p);
                n = words;
            }
            size_t size() const { return n; }
            u64& operator[](size_t i) { return w[i]; }
            u64 operator[](size_t i) const { return w[i]; }
        };
        ZeroBits dead;
        ZeroBits live;  // found by a lookup since the start (static blocks never go into block_descriptors)
        void* map = nullptr;
        size_t map_len = 0;
        std::vector<Block> own_blocks;
        std::vector<Link> own_links;
        std::vector<u32> own_pages;

        static u64 Pc(u64 desc) { return desc & ((u64(1) << 56) - 1); }
        static bool BlockLess(const Block& a, const Block& b) { return Pc(a.desc) != Pc(b.desc) ? Pc(a.desc) < Pc(b.desc) : a.desc < b.desc; }
        // index of desc's block or n_blocks
        size_t Index(u64 desc) const;
        void MakePages();  // own_pages, for blocks whose PCs are not too far apart
        bool Dead(size_t i) const { return (__atomic_load_n(&dead.w[i >> 6], __ATOMIC_ACQUIRE) >> (i & 63)) & 1; }
        void Kill(size_t i) { __atomic_fetch_or(&dead.w[i >> 6], u64(1) << (i & 63), __ATOMIC_RELEASE); }
        bool Live(size_t i) const { return (live[i >> 6] >> (i & 63)) & 1; }
        // desc's block unless it is dead, marked as used. Without the lock: everything but the two bits is immutable.
        const Block* Find(u64 desc) const {
            if (!active) return nullptr;
            const size_t i = Index(desc);
            if (i >= n_blocks || Dead(i)) return nullptr;
            if (!Live(i)) __atomic_fetch_or(&live.w[i >> 6], u64(1) << (i & 63), __ATOMIC_RELAXED);
            return &blocks[i];
        }
        std::pair<const Link*, const Link*> Sites(u64 target) const;
        void Reset();
    } static_image;
    std::vector<StaticImage::Link> falls;  // (FALL) of blocks that are not in the static image: a builder's
    // static sites of target_desc, relinked to target_code_ptr (nullptr: unlinked)
    void PatchStaticSites(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr);
    void PatchSite(PatchInformation::Kind kind, CodePtr location, u32 stub, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr);
};

}  // namespace Dynarmic::Backend::X64
