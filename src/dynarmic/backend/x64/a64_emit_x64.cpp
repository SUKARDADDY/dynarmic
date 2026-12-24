/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/common/vma_name.h"
#include <bit>
#include <cerrno>
#include <dirent.h>
#include <dlfcn.h>
#include <sched.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ctime>
#include <sys/mman.h>
#include <thread>
#include <signal.h>
#include <sys/file.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/personality.h>
#include <malloc.h>
#include <fcntl.h>
#include "dynarmic/backend/x64/a64_emit_x64.h"
#include <immintrin.h>
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <atomic>
#include <cstdlib>
#include <string>
#include <cstring>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <boost/container/static_vector.hpp>
#include <fmt/format.h>
#include <fmt/ostream.h>
#include <mcl/assert.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>
#include <mcl/type_traits/integer_of_size.hpp>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/common/crypto/qarma.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

// x86sim: how far a block translated ahead of time (a jitcache file's or the static image's) is taken to reach. Those
// files keep a block's guest start, not its length, so an invalidation of [first, last] used to drop only the blocks
// that start in it: code written into the middle of a cached block (a patch of the runtime's own code, e.g.
// libsimshim's) kept running its old translation. A block runs to its first branch; 4 KB (1024 instructions) covers
// what compiled code has between branches. Too long only costs a retranslation of a neighbouring cached block, on
// the rare write into cached code; JIT-translated blocks keep their exact ranges.
constexpr u64 kCachedBlockReach = 4096;
// ... and how far before its start (A64NzcvExitPass looks at the code around a block, both ways)
constexpr u64 kCachedBlockLookBack = Optimization::kNzcvLookaheadReach;
static_assert(Optimization::kNzcvLookaheadReach <= kCachedBlockReach);

// x86Sim: a return site's `jmp rel32` (PatchInformation::MOV_RCX): rel32 at +1
constexpr u64 kReturnSiteSize = 5;

// x86Sim: cold areas: a new one when less than kColdMin bytes are left or the code is kColdReach past what is left
constexpr size_t kColdAreaMin = 4096, kColdAreaMax = 32768, kColdMin = 1024, kColdReach = 192 * 1024;

using namespace Xbyak::util;

A64EmitContext::A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block)
        : EmitContext(reg_alloc, block), conf(conf) {
    // Any HostCall in this block marks it non-persistable (absolute host fn/this embeds).
    reg_alloc.SetHostCallFlag(&has_host_call);
}

A64::LocationDescriptor A64EmitContext::Location() const {
    return A64::LocationDescriptor{block.Location()};
}

bool A64EmitContext::IsSingleStep() const {
    return Location().SingleStepping();
}

FP::FPCR A64EmitContext::FPCR(bool fpcr_controlled) const {
    return fpcr_controlled ? Location().FPCR() : Location().FPCR().ASIMDStandardValue();
}

static size_t g_fd_entries = 0x40000;

void SetFastDispatchEntries(size_t n) {
    if (n >= 0x1000 && n <= 0x100000 && (n & (n - 1)) == 0) {
        g_fd_entries = n;
    }
}

size_t A64EmitX64::NextFastDispatchEntries() {
    return g_fd_entries;
}

A64EmitX64::FastDispatchStorage::FastDispatchStorage(BlockOfCode& code) : size(g_fd_entries) {
    const size_t bytes = size * sizeof(FastDispatchEntry);
    const u64 hint = (reinterpret_cast<u64>(code.getCode()) + code.GetTotalCodeSize() + 0x10000 + 0xFFFF) & ~u64(0xFFFF);
    void* p = mmap(reinterpret_cast<void*>(hint), bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED) {
        p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    }
    ASSERT(p != MAP_FAILED);
    NameVma(p, bytes, "a64:fastdispatch");
    table = static_cast<FastDispatchEntry*>(p);
}

A64EmitX64::FastDispatchStorage::~FastDispatchStorage() {
    munmap(table, size * sizeof(FastDispatchEntry));
}

A64EmitX64::A64EmitX64(BlockOfCode& code, A64::UserConfig conf, A64::Jit* jit_interface)
        : EmitX64(code), conf(conf), jit_interface{jit_interface}, cold_on(conf.shared_translations && [] {
              const char* const e = std::getenv("X86SIM_A64_COLD_AREAS");
              return !e || std::atoi(e) != 0;
          }()) {
    atomic_patch_sites = conf.shared_translations;
    GenMemory128Accessors();
    GenPinnedAccessors();
    GenFastmemFallbacks();
    GenFoldedRestore();
    GenTerminalHandlers();
    code.PreludeComplete();
    ClearFastDispatchTable();

    exception_handler.SetFastmemCallback([this](u64 rip_) {
        std::unique_lock lock{shared_mutex, std::defer_lock};
        if (this->conf.shared_translations) {
            lock.lock();
        }
        OnFastmemFault(rip_);
        return FastmemCallback(rip_);
    });
}

// x86Sim RAM 3: unchecked fastmem faults on an address above 47 bits (Swift's tagged _StringObject pointers,
// Darwin's top-byte tags). A site that keeps faulting (a few hot Swift string accessors) is not worth a signal per
// access: after kCheckAfterFaults its block is invalidated and retranslated with the inline check (checked_blocks).
// Runs in the SIGSEGV handler with the emitter lock held, like dynarmic's recompile_on_fastmem_failure; the faulting
// thread returns into the old code, which stays in the cache (invalidation only unlinks).
void A64EmitX64::OnFastmemFault(u64 rip) {
    fastmem_faults++;
    if (fault_sites.size() >= 65536 && !fault_sites.count(rip)) {
        return;
    }
    if (++fault_sites[rip] != kCheckAfterFaults || !FastmemUnchecked(conf)) {
        return;
    }
    const std::optional<u64> loc = BlockContaining(rip);
    if (!loc || !checked_blocks.insert(*loc).second) {
        return;
    }
    checked_retranslations++;
    if (static const bool log = std::getenv("X86SIM_A64_CHECKLOG") != nullptr; log) {
        std::fprintf(stderr, "dynarmic: fastmem site %#llx faulted %llu times: block %#llx retranslated with the address check\n",
                     (unsigned long long)rip, (unsigned long long)kCheckAfterFaults, (unsigned long long)A64::LocationDescriptor{IR::LocationDescriptor{*loc}}.PC());
    }
    InvalidateBasicBlocks({IR::LocationDescriptor{*loc}});
    if (shared_invalidate_gen) {
        ++*shared_invalidate_gen;
    }
}

std::optional<u64> A64EmitX64::BlockContaining(u64 rip) {
    for (const auto& [l, bd] : block_descriptors) {
        const u64 e = reinterpret_cast<u64>(bd.entrypoint);
        if (rip >= e && rip < e + bd.size) {
            return l.Value();
        }
    }
    if (static_image.active && rip >= reinterpret_cast<u64>(static_image.code_begin)) {
        return StaticImageBlockAt(rip - reinterpret_cast<u64>(static_image.code_begin));
    }
    return std::nullopt;
}

// The image's blocks by the place of their code. Made with the index file: in the block table, which is in the order of
// guest PCs, the blocks around a place are spread over their library's part of it (200 us to look through it for one
// address, ~50 times in an app's launch).
std::vector<u32> A64EmitX64::BlocksByCode() const {
    std::vector<u32> v(static_image.n_blocks);
    std::iota(v.begin(), v.end(), 0u);
    std::sort(v.begin(), v.end(), [&](u32 a, u32 b) { return std::pair{static_image.blocks[a].off, a} < std::pair{static_image.blocks[b].off, b}; });
    return v;
}

std::optional<u64> A64EmitX64::StaticImageBlockAt(u64 off) {
    if (!static_by_code) {
        own_by_code = BlocksByCode();
        static_by_code = own_by_code.data();
    }
    const u32* const it = std::upper_bound(static_by_code, static_by_code + static_image.n_blocks, off, [&](u64 o, u32 i) { return o < static_image.blocks[i].off; });
    if (it == static_by_code) {
        return std::nullopt;
    }
    const auto& b = static_image.blocks[it[-1]];
    return off < u64(b.off) + b.size && !static_image.Dead(it[-1]) ? std::optional<u64>{b.desc} : std::nullopt;
}

A64EmitX64::~A64EmitX64() = default;

namespace {
// x86Sim Speed 18: direct successors of a block (static AOT discovery follows them).
void CollectSuccessors(const IR::Terminal& t, std::vector<u64>& out) {
    if (const auto* lb = boost::get<IR::Term::LinkBlock>(&t)) {
        out.push_back(lb->next.Value());
    } else if (const auto* lf = boost::get<IR::Term::LinkBlockFast>(&t)) {
        out.push_back(lf->next.Value());
    } else if (const auto* in = boost::get<IR::Term::Interpret>(&t)) {
        out.push_back(in->next.Value());
    } else if (const auto* i = boost::get<IR::Term::If>(&t)) {
        CollectSuccessors(i->then_, out);
        CollectSuccessors(i->else_, out);
    } else if (const auto* c = boost::get<IR::Term::CheckBit>(&t)) {
        CollectSuccessors(c->then_, out);
        CollectSuccessors(c->else_, out);
    } else if (const auto* h = boost::get<IR::Term::CheckHalt>(&t)) {
        CollectSuccessors(h->else_, out);
    }
}
}  // namespace

// x86Sim (measurement, X86SIM_A64_BLOCKCOUNT=1): every translated block counts its executions (a prologue increment),
// for the histogram of how often translated blocks run (BlockCountHistogram): is translating cold code worth it?
namespace {
constexpr u32 kBcMax = 1u << 23;
const bool g_bc_on = std::getenv("X86SIM_A64_BLOCKCOUNT") != nullptr;
u32* g_bc_counts = nullptr;
u16* g_bc_insns = nullptr;
std::atomic<u32> g_bc_n{0};
}  // namespace

std::string A64EmitX64::BlockCountHistogram() {
    if (!g_bc_on || !g_bc_counts) return {};
    const u32 n = std::min(g_bc_n.load(), kBcMax);
    static const u64 edges[] = {1, 2, 4, 8, 16, 64, 1024, ~0ull};
    u64 blocks[8] = {}, insns[8] = {};
    for (u32 i = 0; i < n; i++) {
        const u64 c = __atomic_load_n(&g_bc_counts[i], __ATOMIC_RELAXED);
        size_t b = 0;
        while (c > edges[b]) b++;
        blocks[b]++;
        insns[b] += g_bc_insns[i];
    }
    std::string s = "blockcount (executions <= N: blocks/guest insns):";
    char buf[64];
    for (size_t b = 0; b < 8; b++) {
        std::snprintf(buf, sizeof buf, " %s%llu: %llu/%llu", b == 7 ? ">" : "<=", (unsigned long long)(b == 7 ? 1024 : edges[b]),
                      (unsigned long long)blocks[b], (unsigned long long)insns[b]);
        s += buf;
    }
    return s;
}

// x86Sim: how often the block at entry ran (its bit width), when blocks count
static u64 RunsClass(const u8* entry) {
    constexpr std::array<u8, 3> prologue{0x50, 0x48, 0xB8};  // push rax; mov rax, &count (Emit)
    if (!g_bc_on || std::memcmp(entry, prologue.data(), prologue.size()) != 0) {
        return 0;
    }
    const u32* count;
    std::memcpy(&count, entry + prologue.size(), sizeof count);
    return static_cast<u64>(std::bit_width(__atomic_load_n(count, __ATOMIC_RELAXED)));
}

namespace {
bool IsNzcvOf(const IR::Value& nzcv, const IR::Inst* nz, const IR::Inst* op) {
    return !nzcv.IsImmediate() && nzcv.GetInst() == nz && nz->GetOpcode() == IR::Opcode::GetNZCVFromOp && !nz->GetArg(0).IsImmediate() &&
           nz->GetArg(0).GetInst() == op;
}

// x86Sim: operations that can leave their NZCV in the host flags (EmitContext::nzcv_in_host_flags)
bool SetsNzcvFlags(IR::Opcode op) {
    return op == IR::Opcode::Sub32 || op == IR::Opcode::Sub64 || op == IR::Opcode::Add32 || op == IR::Opcode::Add64 ||
           op == IR::Opcode::And32 || op == IR::Opcode::And64;
}

bool IsConditionalSelect(IR::Opcode op) {
    return op == IR::Opcode::ConditionalSelect32 || op == IR::Opcode::ConditionalSelect64 || op == IR::Opcode::ConditionalSelectNZCV;
}

bool IsRegisterSet(IR::Opcode op) {
    return op == IR::Opcode::A64SetW || op == IR::Opcode::A64SetX || op == IR::Opcode::A64SetS || op == IR::Opcode::A64SetD ||
           op == IR::Opcode::A64SetQ || op == IR::Opcode::A64SetSP;
}

// x86Sim: the code emitted for inst leaves the host flags alone (with RegAlloc::preserve_flags): moves, extensions, a
// select on those flags, and the additions EmitAdd / EmitSub do with lea
bool KeepsHostFlags(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case IR::Opcode::Identity:
    case IR::Opcode::A64GetW:
    case IR::Opcode::A64GetX:
    case IR::Opcode::A64GetSP:
    case IR::Opcode::A64GetS:
    case IR::Opcode::A64GetD:
    case IR::Opcode::A64GetQ:
    case IR::Opcode::ConditionalSelect32:
    case IR::Opcode::ConditionalSelect64:
    case IR::Opcode::ConditionalSelectNZCV:
    case IR::Opcode::LeastSignificantWord:
    case IR::Opcode::LeastSignificantHalf:
    case IR::Opcode::LeastSignificantByte:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::SignExtendByteToLong:
    case IR::Opcode::SignExtendHalfToLong:
    case IR::Opcode::SignExtendWordToLong:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::ZeroExtendByteToLong:
    case IR::Opcode::ZeroExtendHalfToLong:
    case IR::Opcode::ZeroExtendWordToLong:
    case IR::Opcode::Not32:
    case IR::Opcode::Not64:
        return true;
    case IR::Opcode::Add32:
    case IR::Opcode::Add64:
        return !inst.HasAssociatedPseudoOperation() && inst.GetArg(2).IsImmediate() && !inst.GetArg(2).GetU1();
    case IR::Opcode::Sub32:
    case IR::Opcode::Sub64: {
        const IR::Value b = inst.GetArg(1);
        if (inst.HasAssociatedPseudoOperation() || !inst.GetArg(2).IsImmediate() || !inst.GetArg(2).GetU1() || !b.IsImmediate()) {
            return false;
        }
        const s64 imm = static_cast<s64>(b.GetImmediateAsU64());
        return imm > -s64(0x80000000) && imm <= s64(0x7FFFFFFF);
    }
    case IR::Opcode::A64SetX:
    case IR::Opcode::A64SetSP: {  // (an operation done in the state has a form without flags for additions only)
        if (!inst.HasBackendFlag(IR::Inst::kOnState)) {
            return true;
        }
        const IR::Inst* const operation = inst.GetArg(inst.GetOpcode() == IR::Opcode::A64SetSP ? 0 : 1).GetInst();
        return operation->GetOpcode() == IR::Opcode::Add64 || operation->HasBackendFlag(IR::Inst::kOnState);  // (or done before)
    }
    default:
        return IsRegisterSet(inst.GetOpcode());
    }
}

// x86Sim: an upper bound of an unsigned value
u64 MaxValue(const IR::Value& v, int depth = 4) {
    if (v.IsImmediate()) {
        return v.GetImmediateAsU64();
    }
    const IR::Inst& i = *v.GetInst();
    const auto arg = [&](size_t n) { return depth ? MaxValue(i.GetArg(n), depth - 1) : ~u64(0); };
    const bool word = i.GetType() == IR::Type::U32;
    const u64 any = word ? 0xFFFF'FFFF : ~u64(0);
    switch (i.GetOpcode()) {
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendByteToLong:
        return 0xFF;
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::ZeroExtendHalfToLong:
        return 0xFFFF;
    case IR::Opcode::ZeroExtendWordToLong:
    case IR::Opcode::LeastSignificantWord:
        return std::min<u64>(arg(0), 0xFFFF'FFFF);
    case IR::Opcode::And32:
    case IR::Opcode::And64:
        return std::min({arg(0), arg(1), any});
    case IR::Opcode::LogicalShiftRight32:
    case IR::Opcode::LogicalShiftRight64:
        return i.GetArg(1).IsImmediate() && i.GetArg(1).GetU8() < 32 ? std::min(arg(0), any) >> i.GetArg(1).GetU8() : any;
    case IR::Opcode::ConditionalSelect32:
    case IR::Opcode::ConditionalSelect64:
        return depth ? std::min(std::max(MaxValue(i.GetArg(1), depth - 1), MaxValue(i.GetArg(2), depth - 1)), any) : any;
    default:
        return any;
    }
}

// x86Sim: whether the V of inst's NZCV is 0 for any operands: a logical operation, a - 0, or a - b without the top bit
// in either
bool NeverOverflows(const IR::Inst& inst) {
    const bool word = inst.GetOpcode() == IR::Opcode::Sub32;
    switch (inst.GetOpcode()) {
    case IR::Opcode::And32:
    case IR::Opcode::And64:
        return true;
    case IR::Opcode::Sub32:
    case IR::Opcode::Sub64: {
        if (!inst.GetArg(2).IsImmediate() || !inst.GetArg(2).GetU1()) {
            return false;
        }
        const u64 top = word ? u64(1) << 31 : u64(1) << 63;
        const u64 b = MaxValue(inst.GetArg(1));
        return b == 0 || (b < top && MaxValue(inst.GetArg(0)) < top);
    }
    default:
        return false;
    }
}

// x86Sim: whether a condition with C in it reads the NZCV set at `set`
bool BorrowRead(IR::Block& block, IR::Block::iterator set) {
    const auto reads = [](IR::Cond c) { return c == IR::Cond::CS || c == IR::Cond::CC || c == IR::Cond::HI || c == IR::Cond::LS; };
    for (auto i = std::next(set); i != block.end(); ++i) {
        const IR::Opcode op = i->GetOpcode();
        if ((IsConditionalSelect(op) || op == IR::Opcode::A64SideExitIf || op == IR::Opcode::A64SetNZCVIf) && reads(i->GetArg(0).GetCond())) {
            return true;
        }
        if (i->WritesToCPSR()) {
            return false;
        }
    }
    const auto* branch = boost::get<IR::Term::If>(&block.TerminalRef());
    return branch && reads(branch->if_);
}

IR::NzcvNeed NeedOfNzcv(const IR::Terminal& exit) {
    const auto* link = boost::get<IR::Term::LinkBlock>(&exit);
    return link ? link->nzcv_need : IR::NzcvNeed::Word;
}

// x86Sim: whether, where and how the NZCV word set at `set` (whose value also is in the host flags) has to be stored. Never
// when the block sets NZCV again before a guest memory access (it may fault, and the fault handler reads the state) or any
// other effect, and every condition in between is answered by the host flags. When it is the block's last: as the code
// after the block needs it (A64NzcvExitPass)
NzcvStore WhenToStoreNzcv(IR::Block& block, IR::Block::iterator set) {
    using IR::NzcvNeed;
    using Store = NzcvStore;
    bool in_host_flags = true, accessed = false;
    for (auto i = std::next(set); i != block.end(); ++i) {
        const IR::Opcode op = i->GetOpcode();
        if (op == IR::Opcode::A64SetNZCVIf) {
            return in_host_flags && !accessed ? Store::Never : Store::Now;
        }
        if (op == IR::Opcode::A64SetNZCV || op == IR::Opcode::A64SetNZCVRaw) {
            return !accessed ? Store::Never : block.GetNzcvRecipe(*set) ? Store::RecipeNow : Store::Now;
        }
        if (i->IsMemoryReadOrWrite()) {
            accessed = true;
        } else if (i->ReadsFromCPSR() ? !(in_host_flags && IsConditionalSelect(op))
                                      : (i->MayHaveSideEffects() && !IsRegisterSet(op) && op != IR::Opcode::A64SetCheckBit && op != IR::Opcode::A64PushReturn)) {
            return Store::Now;
        }
        in_host_flags = in_host_flags && KeepsHostFlags(*i);
    }
    NzcvNeed a = NeedOfNzcv(block.TerminalRef()), b = a;
    bool at_exit = false;
    if (const auto* branch = boost::get<IR::Term::If>(&block.TerminalRef())) {
        if (!in_host_flags) {
            return Store::Now;  // the condition is read from the word
        }
        a = NeedOfNzcv(branch->then_);
        b = branch->if_ == IR::Cond::AL || branch->if_ == IR::Cond::NV ? a : NeedOfNzcv(branch->else_);
        at_exit = a != b && !accessed;
    } else if (const auto* check = boost::get<IR::Term::CheckBit>(&block.TerminalRef())) {
        a = NeedOfNzcv(check->then_);
        b = NeedOfNzcv(check->else_);
    }
    if (at_exit) {
        return Store::AtExit;
    }
    switch (std::min(a, b)) {
    case NzcvNeed::Word: return Store::Now;
    case NzcvNeed::Recipe: return Store::RecipeNow;
    default: return accessed ? Store::RecipeNow : Store::Never;
    }
}

// x86Sim: a compare whose flags are read after the host flags are gone (CMP + CCMP: the second compare comes first) had
// to store them for that. When nothing else needs the stored word, the compare is done again right before each such
// read, on the same values: one instruction, and the store goes.
void RepeatCompares(IR::Block& block) {
    std::vector<IR::Block::iterator> reads;
    for (auto set = block.begin(); set != block.end();) {
        const auto next = std::next(set);
        if (set->GetOpcode() != IR::Opcode::A64SetNZCV || set->GetArg(0).IsImmediate()) {
            set = next;
            continue;
        }
        IR::Inst* const nz = set->GetArg(0).GetInst();
        IR::Inst* const op = nz->GetOpcode() == IR::Opcode::GetNZCVFromOp && nz->UseCount() == 1 && !nz->GetArg(0).IsImmediate() ? nz->GetArg(0).GetInst() : nullptr;
        if (!op || !SetsNzcvFlags(op->GetOpcode()) || (op->NumArgs() == 3 && !op->GetArg(2).IsImmediate())) {
            set = next;
            continue;
        }
        reads.clear();
        bool replaced = false, first_read = false, in_host_flags = true;
        for (auto i = next; i != block.end() && !replaced; ++i) {
            const IR::Opcode o = i->GetOpcode();
            replaced = o == IR::Opcode::A64SetNZCV || o == IR::Opcode::A64SetNZCVRaw || o == IR::Opcode::A64SetNZCVIf;
            if (IsConditionalSelect(o) || o == IR::Opcode::A64SetNZCVIf) {
                if (in_host_flags) {
                    first_read |= reads.empty();
                } else {
                    reads.push_back(i);
                    in_host_flags = true;
                }
            } else if (!replaced && (i->ReadsFromCPSR() || (i->MayHaveSideEffects() && !IsRegisterSet(o)))) {
                break;
            }
            in_host_flags = in_host_flags && KeepsHostFlags(*i);
        }
        if (replaced && !reads.empty()) {
            for (const auto& i : reads) {
                const auto again = op->NumArgs() == 3 ? block.PrependNewInst(i, op->GetOpcode(), {op->GetArg(0), op->GetArg(1), op->GetArg(2)})
                                                      : block.PrependNewInst(i, op->GetOpcode(), {op->GetArg(0), op->GetArg(1)});
                const auto flags = block.PrependNewInst(i, IR::Opcode::GetNZCVFromOp, {IR::Value{&*again}});
                block.PrependNewInst(i, IR::Opcode::A64SetNZCV, {IR::Value{&*flags}});
            }
            if (!first_read) {
                set->Invalidate();
                block.Instructions().erase(set);
                nz->Invalidate();
                block.Instructions().erase(nz);
                if (!op->HasUses()) {
                    op->Invalidate();
                    block.Instructions().erase(op);
                }
            }
        }
        set = next;
    }
}
}  // namespace

A64EmitX64::BlockDescriptor A64EmitX64::Emit(IR::Block& block) {
    if (conf.very_verbose_debugging_output) {
        std::puts(IR::DumpBlock(block).c_str());
    }
    if (aot_successors) {
        CollectSuccessors(block.TerminalRef(), *aot_successors);
        // the way to the next instruction last: a builder that takes the last one first gets the function in its order (kNextPc)
        std::stable_partition(aot_successors->begin(), aot_successors->end(), [&](u64 d) { return d != block.EndLocation().Value(); });
        for (const auto& inst : block) {
            if (inst.GetOpcode() == IR::Opcode::A64PushReturn) {
                aot_successors->push_back(inst.GetArg(0).GetU64());
            }
            // x86Sim: side exits' targets
            if (inst.GetOpcode() == IR::Opcode::A64SideExitIf) {
                aot_successors->push_back(inst.GetArg(1).GetU64());
            } else if (inst.GetOpcode() == IR::Opcode::A64SideExitIfBit) {
                aot_successors->push_back(inst.GetArg(2).GetU64());
            }
        }
    }

    RepeatCompares(block);

    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    const std::vector<HostLoc> gpr_order = [this] {
        std::vector<HostLoc> gprs{any_gpr};
        if (conf.page_table) {
            gprs.erase(std::find(gprs.begin(), gprs.end(), HostLoc::R14));
        }
        if (conf.fastmem_pointer && !FastmemUnchecked(conf)) {
            gprs.erase(std::find(gprs.begin(), gprs.end(), HostLoc::R13));
        }
        // Perf 14: pinned guest registers own theirs
        for (size_t i = 0; i < kPinnedHosts.size(); i++) {
            if (PinnedGuest(conf, i) >= 0) {
                if (auto it = std::find(gprs.begin(), gprs.end(), kPinnedHosts[i]); it != gprs.end()) {
                    gprs.erase(it);
                }
            }
        }
        return gprs;
    }();

    RegAlloc reg_alloc{code, gpr_order, any_xmm};
    if (const auto p = PinnedHost(32)) {
        nzcv_pinned = p->cvt32();
    }
    A64EmitContext ctx{conf, reg_alloc, block};
    for (size_t i = 0; i < kPinnedHosts.size(); i++) {
        if (const int g = PinnedGuest(conf, i); g >= 0) {
            reg_alloc.AddPinned(kPinnedHosts[i], PinnedGuestOffset(g), PinnedIsCallerSaved(i));
        }
    }
    reg_alloc.SetStateOffset(JSO(reg));
    ctx.checked_memory = !checked_blocks.empty() && checked_blocks.count(block.Location().Value());
    FoldAddresses(ctx);
    PlanStateOps(ctx);
    PlanIndexShifts(ctx);
    PlanLoads(ctx);
    // Off: libarm64jit's on_fault reads the guest registers itself (LoadPinnedFromHost) when an app has its own SIGSEGV
    // handler, and does not know these records. On again once it applies them. (-0.4% cost)
    if (static const bool late = std::getenv("X86SIM_A64_LATE_STORES") != nullptr; late) {
        PlanLateStores(ctx);
    }
    PlanValues(ctx);
    code.SetCallFlag(&ctx.has_host_call);
    SCOPE_EXIT {
        code.SetCallFlag(nullptr);
    };

    // Start emitting.
    // x86Sim Load 1: block entries 4-byte aligned (were 16). With the two guard int3s a block's tail padding averaged
    // ~10 bytes: ~10% of the AOT image, whose slab cannot hold the whole hot set, and of every hot code line.
    // x86Sim: not aligned with cold areas: a block begins where the jump to it, at the end of the one before, becomes a nop
    if (cold_on) {
        ReserveCold();
    }
    emitting = block.Location().Value();
    const Jump jump = TakeJump(emitting);
    std::array<u8, 16> jump_bytes{};
    if (jump.begin) {
        std::memcpy(jump_bytes.data(), jump.begin, jump.size);
        code.SetCodePtr(jump.begin);
        code.mov(cl, kCallEntry);  // (no block expects anything in rcx)
    } else {
        EmitCallEntry(cold_on ? 1 : 4);
    }
    const u8* const entrypoint = code.getCurr();
    if (g_bc_on && !ctx.IsSingleStep()) {
        if (!g_bc_counts) {
            g_bc_counts = static_cast<u32*>(std::calloc(kBcMax, sizeof(u32)));
            g_bc_insns = static_cast<u16*>(std::calloc(kBcMax, sizeof(u16)));
        }
        const u32 i = g_bc_n.fetch_add(1);
        if (i < kBcMax) {
            g_bc_insns[i] = static_cast<u16>(std::min<size_t>(block.CycleCount(), 65535));
            code.push(rax);  // (RunsClass)
            code.mov(rax, reinterpret_cast<u64>(&g_bc_counts[i]));
            code.inc(dword[rax]);
            code.pop(rax);
        }
    }

    ASSERT(block.GetCondition() == IR::Cond::AL);

    block_sets_fpcr = std::any_of(block.begin(), block.end(), [](const IR::Inst& i) { return i.GetOpcode() == IR::Opcode::A64SetFPCR; });
    // x86Sim: an indirect branch's PC stays in rax for the inline probe; the way out of a miss stores it
    const bool probes_pc = boost::get<IR::Term::FastDispatchHint>(&block.TerminalRef()) != nullptr && InlineFastDispatch() && !block_sets_fpcr &&
                           !ctx.IsSingleStep() && !conf.enable_cycle_counting && !conf.very_verbose_debugging_output;
    pc_in_rax = false;
    stub_pc = -1;
    next_pc = A64::LocationDescriptor{block.EndLocation()}.PC();
    host_flags_hold_nzcv = false;
    nzcv_store = NzcvStore::Now;
    stored_l = StoredL::Unknown;
    host_cf_is_check_bit = false;
    IR::Inst* prev_inst = nullptr;
    IR::Inst* prev_prev_inst = nullptr;
    // x86Sim: the block ends in a CheckBit terminal right after its last instruction (nothing emitted in between)
    const bool ends_in_check_bit = boost::get<IR::Term::CheckBit>(&block.TerminalRef()) != nullptr && !conf.enable_cycle_counting &&
                                   !conf.very_verbose_debugging_output;
    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst* inst = &*iter;
        const IR::Opcode op = inst->GetOpcode();

        // x86Sim Perf 21: SetNZCV of GetNZCVFromOp(op) right after op and its pseudo-op leaves the host flags = NZCV
        const bool flags_after = op == IR::Opcode::A64SetNZCV && prev_inst && IsNzcvOf(inst->GetArg(0), prev_inst, prev_prev_inst);
        // x86Sim: ... and when that SetNZCV is the only use, the op and its pseudo-op make no value of the flags: the
        // SetNZCV stores them, if anything can read the stored word (EmitContext::nzcv_in_host_flags)
        if (op == IR::Opcode::A64SetNZCV) {
            nzcv_store = ctx.nzcv_in_host_flags && !conf.very_verbose_debugging_output && !conf.enable_cycle_counting ? WhenToStoreNzcv(block, iter) : NzcvStore::Now;
        } else if (op != IR::Opcode::GetNZCVFromOp) {
            const auto nz = std::next(iter);
            ctx.nzcv_in_host_flags = SetsNzcvFlags(op) && nz != block.end() && nz->UseCount() == 1 && std::next(nz) != block.end() &&
                                     std::next(nz)->GetOpcode() == IR::Opcode::A64SetNZCV && IsNzcvOf(std::next(nz)->GetArg(0), &*nz, inst);
            ctx.nzcv_no_overflow = ctx.nzcv_in_host_flags && NeverOverflows(*inst);
            ctx.nzcv_borrow_implied = ctx.nzcv_in_host_flags && (op == IR::Opcode::And32 || op == IR::Opcode::And64) && !BorrowRead(block, std::next(nz));
        }
        // x86Sim: a side exit or a conditional select after the SetNZCV of Perf 21, with only instructions that keep the
        // host flags in between, uses them. The register allocator loads immediates with mov meanwhile
        // (RegAlloc::preserve_flags).
        const bool flags_before = host_flags_hold_nzcv;
        const bool select = IsConditionalSelect(op);
        const bool keeps_flags = KeepsHostFlags(*inst);
        host_flags_hold_nzcv = flags_before && (op == IR::Opcode::A64SideExitIf || op == IR::Opcode::A64SetNZCVIf || keeps_flags);
        ctx.reg_alloc.preserve_flags = host_flags_hold_nzcv;
        if (keeps_flags && !select) {
            ctx.reg_alloc.preserve_flags |= ctx.zf_value != nullptr;
        } else if (op != IR::Opcode::IsZero32 && op != IR::Opcode::IsZero64) {
            ctx.zf_value = nullptr;  // (the operations that set it do so while they are emitted)
        }
        // x86Sim Perf 22: SetCheckBit(IsZero(x)) right after the IsZero: its test left ZF = the bit (TestBit: CF)
        const bool check_of_prev = op == IR::Opcode::A64SetCheckBit && !inst->GetArg(0).IsImmediate() && inst->GetArg(0).GetInst() == prev_inst;
        const bool zf_after = check_of_prev && (prev_inst->GetOpcode() == IR::Opcode::IsZero32 || prev_inst->GetOpcode() == IR::Opcode::IsZero64);
        const bool cf_after = check_of_prev && prev_inst->GetOpcode() == IR::Opcode::TestBit;
        // x86Sim: ... and when that SetCheckBit is the last instruction before a CheckBit terminal, the IsZero / TestBit
        // sets the flag only and the SetCheckBit stores nothing (EmitX64::check_bit_flag_only)
        {
            const auto next = std::next(iter);
            if (op == IR::Opcode::IsZero32 || op == IR::Opcode::IsZero64 || op == IR::Opcode::TestBit) {
                check_bit_flag_only = ends_in_check_bit && inst->UseCount() == 1 && next != block.end() && std::next(next) == block.end() &&
                                      next->GetOpcode() == IR::Opcode::A64SetCheckBit && !next->GetArg(0).IsImmediate() && next->GetArg(0).GetInst() == inst;
            } else if (op == IR::Opcode::A64SetCheckBit) {
                check_bit_flag_only = ends_in_check_bit && (zf_after || cf_after) && next == block.end();
            } else {
                check_bit_flag_only = false;
            }
        }
        host_zf_is_check_bit = false;
        host_cf_is_check_bit = false;
        // x86Sim: ... and a bit side exit of the IsZero right before it: ZF is the bit
        side_exit_zf_is_bit = inst->GetOpcode() == IR::Opcode::A64SideExitIfBit && !inst->GetArg(0).IsImmediate() &&
                              prev_inst && inst->GetArg(0).GetInst() == prev_inst &&
                              (prev_inst->GetOpcode() == IR::Opcode::IsZero32 || prev_inst->GetOpcode() == IR::Opcode::IsZero64);

        pc_in_rax = probes_pc && op == IR::Opcode::A64SetPC && std::next(iter) == block.end();
        // x86Sim: a call's X30 and the push after it need the same constant: loaded once (EmitA64PushReturn)
        if (op != IR::Opcode::A64PushReturn) {
            const auto next = std::next(iter);
            lr_is_pc = op == IR::Opcode::A64SetX && inst->GetArg(0).GetA64RegRef() == A64::Reg::R30 && inst->GetArg(1).IsImmediate() &&
                         next != block.end() && next->GetOpcode() == IR::Opcode::A64PushReturn && UsesReturnTable(block.Location(), ctx.IsSingleStep()) &&
                         A64::LocationDescriptor{IR::LocationDescriptor{next->GetArg(0).GetU64()}}.PC() == inst->GetArg(1).GetU64();
        }
        ctx.reg_alloc.BeginInst(block, inst);
        if (op == IR::Opcode::A64SetX || op == IR::Opcode::A64SetW) {
            ctx.reg_alloc.LeaveState(static_cast<int>(inst->GetArg(0).GetA64RegRef()));
            ctx.reg_alloc.DropLateStore(static_cast<int>(inst->GetArg(0).GetA64RegRef()));
        } else if (op == IR::Opcode::Sub64 && inst->HasBackendFlag(IR::Inst::kOnState)) {
            ctx.reg_alloc.LeaveState(static_cast<int>(inst->GetArg(0).GetU64()));
        }

        // Call the relevant Emit* member function.
        switch (inst->GetOpcode()) {
#define OPCODE(name, type, ...)            \
    case IR::Opcode::name:                 \
        A64EmitX64::Emit##name(ctx, inst); \
        break;
#define A32OPC(...)
#define A64OPC(name, type, ...)               \
    case IR::Opcode::A64##name:               \
        A64EmitX64::EmitA64##name(ctx, inst); \
        break;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

        default:
            ASSERT_MSG(false, "Invalid opcode: {}", inst->GetOpcode());
            break;
        }

        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.RestorePinned();
        ctx.reg_alloc.preserve_flags = false;
        if (op == IR::Opcode::A64SetNZCV) {
            ctx.nzcv_in_host_flags = false;
        }
        check_bit_flag_only = false;
        host_flags_hold_nzcv = flags_after || (flags_before && keeps_flags);
        host_zf_is_check_bit = zf_after;
        host_cf_is_check_bit = cf_after;
        prev_prev_inst = prev_inst;
        prev_inst = inst;

        if (conf.very_verbose_debugging_output) {
            EmitVerboseDebuggingOutput(reg_alloc);
            host_flags_hold_nzcv = false;  // the dump's code changed the host flags
            ctx.zf_value = nullptr;
            host_zf_is_check_bit = false;
            host_cf_is_check_bit = false;
        }
    }

    reg_alloc.AssertNoMoreUses();

    if (conf.enable_cycle_counting) {
        EmitAddCycles(block.CycleCount());
        host_flags_hold_nzcv = false;  // its sub changed the host flags
        host_zf_is_check_bit = false;
        host_cf_is_check_bit = false;
    }
    EmitX64::EmitTerminal(block.TerminalRef(), ctx.Location().SetSingleStepping(false), ctx.IsSingleStep());
    ASSERT(!in_call);
    block_sets_fpcr = true;
    host_flags_hold_nzcv = false;
    host_zf_is_check_bit = false;
    host_cf_is_check_bit = false;
    if (!cold_on || code.getCurr<const u8*>() != link_end || !late_ways_out.empty()) {
        EmitLateWaysOut();
        code.int3();
    }

    for (auto& deferred_emit : ctx.deferred_emits) {
        deferred_emit();
    }
    if (!ctx.deferred_emits.empty()) {
        code.int3();  // Load 1: the guard after deferred code only when there is some (one int3 already ends the terminal)
    }
    EmitLateRecords(ctx);
    if (jump.begin && ctx.has_host_call) {
        KeepJump(jump, jump_bytes);
    } else if (jump.begin) {
        block_descriptors.find(IR::LocationDescriptor{jump.from}).value().size -= jump.size - static_cast<size_t>(entrypoint - jump.begin);
        falls.push_back(StaticImage::Link::Fall(jump.target, jump.from));
        patch_information.Fall(jump.site);
    }

    const size_t size = static_cast<size_t>(code.getCurr() - entrypoint);

    const A64::LocationDescriptor descriptor{block.Location()};
    const A64::LocationDescriptor end_location{block.EndLocation()};

    const auto range = boost::icl::discrete_interval<u64>::closed(std::min(descriptor.PC(), block.LookaheadBegin()), std::max(end_location.PC(), block.LookaheadEnd()) - 1);
    block_ranges.AddRange(range, descriptor);

    auto bd = RegisterBlock(descriptor, entrypoint, size);
    // Track persistable blocks (no host calls; PC filter applied at save time).
    if (!ctx.has_host_call && !ctx.IsSingleStep()) {
        block_descriptors.find(descriptor).value().persistable = 1;
        bd.persistable = 1;
    }
    return bd;
}

// x86Sim: hand-written objc_msgSend cache probe matching iOS 27.0 sim libobjcMsgSend
// (isa mask 0x7ffffffffffff8, cache at class+0x10, HIGH_16_BIG_ADDRS, bucket {imp^class, sel},
// post-index ldp #-16). One x86 block; hit → FastDispatch to IMP; miss → uncached; nil → LR.
A64EmitX64::BlockDescriptor A64EmitX64::EmitInlineObjCMsgSend(IR::LocationDescriptor location) {
    ASSERT(conf.inline_objc_msgsend != 0);
    ASSERT(conf.inline_objc_uncached != 0);

    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    EmitCallEntry(16);
    const u8* const entrypoint = code.getCurr();

    constexpr u64 kIsaMask = 0x7ffffffffffff8ull;
    constexpr u64 kCacheOffset = 0x10;

    const auto reg_off = [](size_t i) {
        return JSO(reg) + sizeof(u64) * i;
    };
    const auto vec_off = [](size_t i) {
        // Each V register is 2×u64 in A64JitState::vec.
        return JSO(vec) + sizeof(u64) * 2 * i;
    };

    Xbyak::Label not_an_object, nil_path, tagged_path, miss_path, hit_path, first_missed, wrap_loop, probe_loop, probe_hit;
    constexpr auto Near = Xbyak::CodeGenerator::T_NEAR;

    // Only registers that are never pinned: rax, rbx, rcx, rdx. obj = x0 and sel = x1 where they are pinned, else rax, rcx
    const Xbyak::Reg64 obj = PinnedHost(0).value_or(rax);
    const Xbyak::Reg64 sel = PinnedHost(1).value_or(rcx);
    if (!PinnedHost(0)) {
        LoadGuestX(obj, 0);
    }
    if (!PinnedHost(1)) {
        LoadGuestX(sel, 1);
    }

    code.test(obj, obj);
    code.jle(not_an_object, Near);  // nil, or MSB set ⇒ tagged

    // class = *obj & isa_mask. A top-byte tag on the object pointer is rare: the load faults and its fallback drops the
    // tag, as for any other unchecked fastmem load; when it did so often, this block is retranslated with the tag dropped
    // here (OnFastmemFault)
    if (FastmemUnchecked(conf) && exception_handler.SupportsFastmem() && !checked_blocks.count(location.Value())) {
        const u64 load = reinterpret_cast<u64>(code.getCurr());
        code.mov(rdx, qword[obj]);  // raw isa
        fastmem_patch_info.emplace(load, FastmemPatchInfo{
            reinterpret_cast<u64>(code.getCurr()),
            reinterpret_cast<u64>(read_fallbacks[std::make_tuple(false, size_t{64}, obj.getIdx(), rdx.getIdx())]),
        });
    } else {
        code.mov(rdx, obj);
        code.shl(rdx, 8);
        code.shr(rdx, 8);
        code.mov(rdx, qword[rdx]);
    }
    code.mov(rbx, kIsaMask);
    code.and_(rdx, rbx);

    // The cache word, read once (other threads replace it): buckets = low 48 bits, mask = high 16. It stays in `word`
    // for first_missed. The bucket the selector hashes to, buckets + (sel & mask) * 16, nearly always is the one.
    const bool word_in_rcx = PinnedHost(1).has_value();
    const Xbyak::Reg64 word = word_in_rcx ? rcx : rax;
    code.mov(word, qword[rdx + kCacheOffset]);
    if (!word_in_rcx) {
        code.movq(xmm0, word);
    }
    code.mov(rbx, word);
    code.shr(rbx, 48);
    code.and_(ebx, sel.cvt32());
    code.add(ebx, ebx);
    if (word_in_rcx && code.HasHostFeature(HostFeature::BMI2)) {
        code.mov(eax, 48);
        code.bzhi(rax, word, rax);
    } else {
        if (word_in_rcx) {
            code.mov(rax, word);
        }
        code.shl(rax, 16);
        code.shr(rax, 16);
    }
    code.cmp(sel, qword[rax + rbx * 8 + 8]);  // the selector first: see the LDP note in load_store_register_pair.cpp
    code.jne(first_missed, Near);
    code.mov(rax, qword[rax + rbx * 8]);  // stored_imp

    code.L(hit_path);
    code.xor_(rax, rdx);  // imp ^= class
    // Optional counters (conf.inline_objc_hit_counter non-null).
    if (conf.inline_objc_hit_counter) {
        EmitMovAbs64(rbx, reinterpret_cast<u64>(conf.inline_objc_hit_counter), RelocKind::ObjcHitCounter);
        code.lock();
        code.inc(qword[rbx]);
    }
    if (InlineFastDispatch()) {
        // x86Sim Typing 1: the IMP's fast dispatch probe here (its own indirect jump; FPCR is the block's)
        block_sets_fpcr = false;
        EmitInlineFastDispatch(location, true);
        block_sets_fpcr = true;
    } else {
        code.jmp(terminal_handler_store_pc_dispatch);
    }
    code.int3();

    // Down from that bucket to the first, then from the last one down to it. x15 = x16 = class, for
    // __objc_msgSend_uncached and to keep it here (scratch registers: an IMP takes nothing in them)
    code.L(first_missed);
    StoreGuestX(15, rdx);
    StoreGuestX(16, rdx);
    code.mov(rdx, rax);                 // buckets
    code.lea(rax, ptr[rax + rbx * 8]);  // the bucket
    code.L(probe_loop);
    code.mov(rbx, qword[rax + 8]);
    code.cmp(rbx, sel);
    code.je(probe_hit, Near);
    code.test(rbx, rbx);
    code.jz(miss_path, Near);
    code.sub(rax, 16);
    code.cmp(rax, rdx);
    code.jae(probe_loop);

    if (word_in_rcx) {
        code.mov(rbx, word);
    } else {
        code.movq(rbx, xmm0);
    }
    code.shr(rbx, 48);  // mask
    code.mov(rax, rbx);
    code.shl(rax, 4);
    code.add(rax, rdx);  // the last bucket
    code.and_(ebx, sel.cvt32());
    code.shl(rbx, 4);
    code.add(rdx, rbx);  // the first one probed
    code.L(wrap_loop);
    code.mov(rbx, qword[rax + 8]);
    code.cmp(rbx, sel);
    code.je(probe_hit, Near);
    code.test(rbx, rbx);
    code.jz(miss_path, Near);
    code.sub(rax, 16);
    code.cmp(rax, rdx);
    code.ja(wrap_loop);
    code.jmp(miss_path, Near);

    code.L(probe_hit);
    code.mov(rax, qword[rax]);
    LoadGuestX(rdx, 16);
    code.jmp(hit_path, Near);

    code.L(miss_path);
    if (conf.inline_objc_miss_counter) {
        EmitMovAbs64(rbx, reinterpret_cast<u64>(conf.inline_objc_miss_counter), RelocKind::ObjcMissCounter);
        code.lock();
        code.inc(qword[rbx]);
    }
    code.mov(rax, conf.inline_objc_uncached);
    code.mov(qword[r15 + JSO(pc)], rax);
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jmp(terminal_handler_fast_dispatch_hint);
    } else {
        code.ReturnFromRunCode();
    }

    code.L(not_an_object);
    code.jz(nil_path, Near);  // (jle's flags)
    code.L(tagged_path);
    if (conf.inline_objc_miss_counter) {
        EmitMovAbs64(rbx, reinterpret_cast<u64>(conf.inline_objc_miss_counter), RelocKind::ObjcMissCounter);
        code.lock();
        code.inc(qword[rbx]);
    }
    code.mov(rax, conf.inline_objc_tagged ? conf.inline_objc_tagged : conf.inline_objc_uncached);
    code.mov(qword[r15 + JSO(pc)], rax);
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jmp(terminal_handler_fast_dispatch_hint);
    } else {
        code.ReturnFromRunCode();
    }

    code.L(nil_path);
    // Match Apple nil msgSend: x0=0, x1=0, d0–d3=0, return to LR
    code.xor_(eax, eax);
    StoreGuestX(0, rax);
    StoreGuestX(1, rax);
    for (size_t i = 0; i < 4; i++) {
        code.mov(qword[r15 + vec_off(i)], u64(0));
        code.mov(qword[r15 + vec_off(i) + 8], u64(0));
    }
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    if (UsesReturnTable(location, false)) {
        LoadGuestX(rax, 30);
        LoadGuestX(rcx, 31);
        EmitReturn(rax, rcx);
    } else {
        code.jmp(terminal_handler_pop_rsb_hint);  // to X30
    }

    code.int3();

    const size_t size = static_cast<size_t>(code.getCurr() - entrypoint);
    const A64::LocationDescriptor descriptor{location};
    // Cover a small window so IC IVAU near the entry still finds us.
    const auto range = boost::icl::discrete_interval<u64>::closed(descriptor.PC(), descriptor.PC() + 7);
    block_ranges.AddRange(range, descriptor);
    PerfMapRegister(entrypoint, code.getCurr(), "a64_inline_objc_msgSend");
    auto bd = RegisterBlock(descriptor, entrypoint, size);
    block_descriptors.find(descriptor).value().persistable = 1;
    return bd;
}

namespace {

// <base>.tmp.<pid>.<random>: every phone has its own pid namespace, so the same program has the same pid in each
// (x86sim#843). Open it with O_EXCL.
std::string UniqueTmpPath(const std::string& base) {
    u64 rnd = 0;
    if (getrandom(&rnd, sizeof rnd, 0) != static_cast<ssize_t>(sizeof rnd)) {
        rnd = 0;
    }
    char suf[48];
    std::snprintf(suf, sizeof suf, ".tmp.%d.%016llx", static_cast<int>(getpid()), static_cast<unsigned long long>(rnd));
    return base + suf;
}

// A64JC04: reloc table + fastmem sites with callback rebound by fallback key (not absolute prelude addr).
// A64JC05: also persist the x86 constant pool (RIP targets from movi/FP immediates).
// A64JC06: block link sites (target, site offset, kind) so loaded blocks are linked, not dispatched (Speed 5).
constexpr char kPersistMagic[8] = {'A', '6', '4', 'J', 'C', '0', '6', '\0'};
// x86Sim Speed 18: one chunk (library / executable) of a chunked AOT image, see SaveChunk / AssembleChunks.
constexpr char kChunkMagic[8] = {'A', '6', '4', 'C', 'K', '0', '1', '\0'};
constexpr u64 kWholeSlab = ~0ull;

// The .idx beside a .map (PublishStaticIndex). Also part of both files' name: builds with the same layout share a name,
// and an index in another format would be refused by every process and never replaced.
constexpr char kIndexMagic[8] = {'A', '6', '4', 'I', 'D', 'X', '0', '6'};
struct PersistHeader {
    char magic[8];
    u8 uuid[16];
    u64 build_id;
    u64 code_size;
    u64 n_blocks;
    u64 prelude_size;  // GetCodeBegin() - allocation base; must match on load
    u64 n_relocs;
    u64 n_fastmem;
    u64 old_bases[static_cast<size_t>(A64EmitX64::RelocKind::Count)];
    u64 const_pool_used;  // bytes of ConstantPool to restore after the code slab
    u64 n_links;          // LinkPersist records after the fastmem records
};

struct LinkPersist {
    u64 target;  // LocationDescriptor of the linked-to block
    u32 site_off;
    u32 kind;  // PatchInformation::Kind (JMP, JCC, and MOV_RCX since Speed 25), and the site's stub << 8 (EmitLink)
};

// fault/resume are code_begin-relative; callback is rebound on load via the live fallback table
// (prelude layout can differ across ASLR near/far call choices even when prelude_size matches).
struct FastmemPersist {
    s64 fault_off;
    s64 resume_off;
    u8 kind;       // 0=read 1=write 2=exclusive_write
    u8 ordered;    // 0/1
    u16 bitsize;   // 8/16/32/64/128
    u8 vaddr_idx;
    u8 value_idx;
    u8 pad[2]{};
};

}  // namespace

void A64EmitX64::EmitMovAbs64(const Xbyak::Reg64& reg, u64 value, RelocKind kind) {
    const u8* begin = static_cast<const u8*>(code.GetCodeBegin());
    const u8* at = code.getCurr<const u8*>();
    // mov r64, imm64 is 10 bytes: REX.W + B8+r + imm64. Imm starts at +2.
    // Skip recording while patching an existing site (Unpatch/Patch); the original emit already has an entry.
    if (!patching && begin && at >= begin) {
        const u32 imm_off = static_cast<u32>(at - begin) + 2;
        reloc_entries.push_back({imm_off, kind});
    }
    code.mov(reg, value);
}

std::vector<u64> A64EmitX64::DynamicDescriptors(u64 lo, u64 hi) {
    std::unique_lock lock{shared_mutex};
    std::vector<u64> v;
    for (const auto& [loc, bd] : block_descriptors) {  // static (image) blocks never go in here
        const u64 pc = A64::LocationDescriptor{loc}.PC();
        if (bd.persistable && pc >= lo && pc < hi) v.push_back(loc.Value());
    }
    return v;
}

std::vector<u64> A64EmitX64::UsedImageDescriptors(u64 lo, u64 hi) {
    std::unique_lock lock{shared_mutex};
    std::vector<u64> v;
    for (size_t w = 0; static_image.active && w < static_image.live.size(); w++) {
        for (u64 bits = static_image.live[w]; bits; bits &= bits - 1) {
            const size_t i = w * 64 + static_cast<size_t>(__builtin_ctzll(bits));
            if (i >= static_image.n_blocks || static_image.Dead(i)) continue;
            const u64 d = static_image.blocks[i].desc;
            const u64 pc = StaticImage::Pc(d);
            if (pc >= lo && pc < hi) v.push_back(d);
        }
    }
    return v;
}

void A64EmitX64::ForgetUsedImageBlocks() {
    std::unique_lock lock{shared_mutex};
    // (a block looked up on another thread meanwhile may not be reported next time)
    if (static_image.active && static_image.live.size()) {
        madvise(static_image.live.w, static_image.live.size() * sizeof(u64), MADV_DONTNEED);
    }
}

size_t A64EmitX64::SavePersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                                       u64 cache_lo, u64 cache_hi) {
    return SaveChunk(path, cache_uuid, build_id, cache_lo, cache_hi, kWholeSlab);
}

// x86Sim Speed 18: code_off == kWholeSlab saves the whole slab (A64JC06); otherwise only blocks from code_off on, as
// an A64CK01 chunk (header, then u64 code_off, then the same sections; the code section holds [code_off, code_size)).
size_t A64EmitX64::SaveChunk(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                             u64 cache_lo, u64 cache_hi, u64 code_off) {
    const bool chunk = code_off != kWholeSlab;
    const u64 base_off = chunk ? code_off : 0;
    // Speed 5: snapshot under the shared lock, write the file after it (periodic saves from a live process must
    // not stall guest threads for the file write nor unlink their code).
    std::unique_lock lock{shared_mutex};
    // Every link site goes to the file in its unlinked form. Linked jumps may target HostCall blocks (excluded from
    // the descriptor list but still present in the slab); those bake ASLR-sensitive absolute addresses and crash on
    // reload. With atomic patch sites (shared translations) the unlinked heads are written into the copy below and
    // the live code stays linked; otherwise every block is unlinked in place first (old behaviour).
    if (!atomic_patch_sites) {
        code.EnableWriting();
        for (const auto& [desc, _] : block_descriptors) {
            Unpatch(desc);
        }
        code.DisableWriting();
    }

    const u8* begin = static_cast<const u8*>(code.GetCodeBegin());
    const u8* end = code.MainCodeEnd();  // x86Sim: blocks in the overflow region are not saved
    if (!begin || end < begin) {
        return 0;
    }
    const u64 code_size = static_cast<u64>(end - begin);
    if (base_off >= code_size) {
        return 0;
    }

    const u64 begin_u = reinterpret_cast<u64>(begin);
    const u64 end_u = begin_u + code_size;
    const u64 alloc_u = reinterpret_cast<u64>(code.getCode());

    // Persist every non-HostCall block in the dyld-cache range, including those with fastmem
    // sites. HostCall blocks stay out of the descriptor list (absolute CallFunction embeds) but
    // their bytes remain in the slab — scrub those gaps to int3 below so a stray rel32 cannot
    // execute stale absolute Imm64s (warm MAPERR root cause).
    std::vector<PersistEntry> entries;
    entries.reserve(block_descriptors.size());
    // Speed 7: used static blocks are only in the live bitset
    std::vector<std::pair<IR::LocationDescriptor, BlockDescriptor>> all_blocks(block_descriptors.begin(), block_descriptors.end());
    for (size_t i = 0; static_image.active && i < static_image.n_blocks; i++) {
        if (static_image.Live(i) && !static_image.Dead(i)) {
            const auto& b = static_image.blocks[i];
            all_blocks.push_back({IR::LocationDescriptor{b.desc}, BlockDescriptor{static_image.code_begin + b.off, b.size, 1}});
        }
    }
    for (const auto& [loc, bd] : all_blocks) {
        if (!bd.persistable) {
            continue;
        }
        const PersistEntry e{loc.Value(), bd.entrypoint, bd.size};
        const A64::LocationDescriptor desc{IR::LocationDescriptor{e.location_descriptor}};
        const u64 pc = desc.PC();
        if (pc < cache_lo || pc >= cache_hi) {
            continue;
        }
        const u8* ep = static_cast<const u8*>(e.entrypoint);
        if (ep < begin || ep >= end) {
            continue;
        }
        const u64 eoff = reinterpret_cast<u64>(ep) - begin_u;
        if (eoff >= code_size || eoff < base_off) {
            continue;
        }
        entries.push_back(e);
    }
    // The blocks that run on into the next one, last first: without that one they are not saved either
    std::vector<StaticImage::Link> saved_falls = falls;
    if (static_image.active) {
        std::copy_if(static_image.links, static_image.links + static_image.n_links, std::back_inserter(saved_falls),
                     [](const auto& l) { return (l.kind & 0xFF) == PatchInformation::FALL; });
    }
    if (!saved_falls.empty()) {
        tsl::robin_set<u64, PcHash> saved;
        saved.reserve(entries.size());
        for (const auto& e : entries) {
            saved.insert(e.location_descriptor);
        }
        std::reverse(saved_falls.begin(), saved_falls.end());
        for (bool more = true; more;) {
            more = false;
            for (const auto& l : saved_falls) {
                more |= !saved.count(l.target) && saved.erase(l.From()) != 0;
            }
        }
        std::erase_if(saved_falls, [&](const auto& l) { return !saved.count(l.From()); });
        std::erase_if(entries, [&](const PersistEntry& e) { return !saved.count(e.location_descriptor); });
    }
    if (entries.empty()) {
        return 0;
    }
    std::vector<bool> in_persisted(code_size - base_off, false);
    for (const auto& e : entries) {
        const u64 eoff = reinterpret_cast<u64>(e.entrypoint) - begin_u;
        const u64 eend = std::min(eoff + static_cast<u64>(e.size), code_size);
        for (u64 i = eoff; i < eend; i++) {
            in_persisted[i - base_off] = true;
        }
    }

    // Drop reloc entries whose Imm64 sits outside the saved slab (prelude / truncated).
    std::vector<RelocEntry> relocs;
    relocs.reserve(reloc_entries.size());
    for (const auto& r : reloc_entries) {
        if (static_cast<u64>(r.offset) + 8 <= code_size && r.offset >= base_off) {
            relocs.push_back(r);
        }
    }

    // Fastmem fault sites that sit inside a persisted block. Rebind callbacks by fallback-table
    // key on load (not absolute prelude addr). Sites in HostCall gaps are dropped with the scrub.
    std::unordered_map<u64, FastmemPersist> cb_to_key;
    auto index_fb = [&](u8 kind, const auto& map) {
        map.ForEach([&](const auto& tup, void (*fn)()) {
            FastmemPersist k{};
            k.kind = kind;
            k.ordered = static_cast<u8>(std::get<0>(tup));
            k.bitsize = static_cast<u16>(std::get<1>(tup));
            k.vaddr_idx = static_cast<u8>(std::get<2>(tup));
            k.value_idx = static_cast<u8>(std::get<3>(tup));
            cb_to_key.emplace(reinterpret_cast<u64>(fn), k);
        });
    };
    index_fb(0, read_fallbacks);
    index_fb(1, write_fallbacks);
    index_fb(2, exclusive_write_fallbacks);
    std::vector<FastmemPersist> fm_entries;
    fm_entries.reserve(fastmem_patch_info.size());
    const auto save_fm = [&](u64 fault_rip, const FastmemPatchInfo& info) {
        if (fault_rip < begin_u || fault_rip >= end_u) {
            return;
        }
        const u64 fault_off = fault_rip - begin_u;
        if (fault_off < base_off || !in_persisted[fault_off - base_off]) {
            return;
        }
        if (info.resume_rip < begin_u || info.resume_rip > end_u + 64) {
            return;
        }
        const auto it = cb_to_key.find(info.callback);
        if (it == cb_to_key.end()) {
            return;  // unknown trampoline (e.g. exclusive-read path); skip site
        }
        FastmemPersist e = it->second;
        e.fault_off = static_cast<s64>(fault_off);
        e.resume_off = static_cast<s64>(info.resume_rip - begin_u);
        fm_entries.push_back(e);
    };
    fastmem_patch_info.ForEach(save_fm);
    fastmem_patch_info.ForEachStatic(save_fm);  // Speed 7: sites of the static image (in persisted = registered blocks)
    // Speed 7: link sites of the static image, with the dynamic ones
    const auto for_each_site = [&](auto&& f) {
        patch_information.ForEach(f);
        for (size_t i = 0; static_image.active && i < static_image.n_links; i++) {
            const auto& l = static_image.links[i];
            if ((l.kind & 0xFF) != PatchInformation::FALL) {
                f(l.target, static_cast<PatchInformation::Kind>(l.kind & 0xFF), static_cast<CodePtr>(static_image.code_begin + l.site_off), l.kind >> 8);
            }
        }
    };

    // Scrub HostCall / unlisted gaps so a mid-block rel32 into them cannot run ASLR-stale code.
    // Deferred abort stubs live inside block.size (Emit runs deferred_emits before sizing).
    std::vector<u8> slab(code_size - base_off, 0xCC);
    const auto keep = [&](u64 off, u64 size) {
        if (off >= base_off && off < code_size) {
            std::memcpy(slab.data() + (off - base_off), begin + off, static_cast<size_t>(std::min(size, code_size - off)));
        }
    };
    // The cold areas as they are: only saved blocks lead into them. Those of a loaded file are not known here: all of its code
    keep(0, loaded_code_size);
    for (const auto& [off, size] : cold_areas) {
        keep(off, size);
    }
    for (const auto& e : entries) {
        const u64 off = static_cast<u64>(static_cast<const u8*>(e.entrypoint) - begin);
        keep(off, e.size);
        if (off > base_off) {
            slab[off - base_off - 1] = kCallEntry;
        }
    }
    // Every link site in its unlinked form, the return sites too (x86Sim Speed 25): the target block
    // may not be persisted at all (the slab is int3 filler there). The loader links them. The handler is in the prelude,
    // at the same distance in every process.
    std::vector<LinkPersist> links;
    for (const auto& l : saved_falls) {
        links.push_back({l.target, l.site_off, l.kind});
    }
    for_each_site([&](u64 target, PatchInformation::Kind kind, CodePtr site, u32 stub) {
        const u64 sa = reinterpret_cast<u64>(site);
        if (sa < begin_u + base_off || sa + SiteSize(kind) > end_u || !in_persisted[sa - begin_u - base_off]) {
            return;
        }
        u8* const saved = slab.data() + (sa - begin_u - base_off);
        const u8* const next = static_cast<const u8*>(site) + SiteSize(kind);
        const auto put = [&](const void* to) {
            const s32 rel = static_cast<s32>(static_cast<const u8*>(to) - next);
            std::memcpy(saved + SiteSize(kind) - 4, &rel, 4);
        };
        if (kind == PatchInformation::MOV_RCX) {
            put(UnlinkedRsbTarget());
        } else if (atomic_patch_sites || kind == PatchInformation::CALL) {
            if (kind == PatchInformation::JMP) {
                saved[0] = 0xE9;
            }
            put(WayOut(static_cast<const u8*>(site), stub, IR::LocationDescriptor{target}));
        }
        links.push_back({target, static_cast<u32>(sa - begin_u), static_cast<u32>(kind) | stub << 8});
    });
    std::vector<u8> pool(static_cast<size_t>(code.GetConstantPoolUsedBytes()));
    if (!pool.empty() && pool.size() <= code.GetConstantPoolTotalBytes()) {
        std::memcpy(pool.data(), code.GetConstantPoolData(), pool.size());
    }

    // header bases (live addresses) are taken under the lock too
    PersistHeader hdr{};
    hdr.n_links = links.size();
    std::memcpy(hdr.magic, chunk ? kChunkMagic : kPersistMagic, 8);
    std::memcpy(hdr.uuid, cache_uuid, 16);
    hdr.build_id = build_id;
    hdr.code_size = code_size;
    hdr.n_blocks = entries.size();
    hdr.prelude_size = begin_u - alloc_u;
    hdr.n_relocs = relocs.size();
    hdr.n_fastmem = fm_entries.size();
    hdr.old_bases[static_cast<size_t>(RelocKind::CodeBegin)] = begin_u;
    hdr.old_bases[static_cast<size_t>(RelocKind::ReturnFromRun)] =
        reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress());
    hdr.old_bases[static_cast<size_t>(RelocKind::ForceReturn)] =
        reinterpret_cast<u64>(code.GetForceReturnFromRunCodeAddress());
    hdr.old_bases[static_cast<size_t>(RelocKind::TermFastDispatch)] =
        reinterpret_cast<u64>(terminal_handler_fast_dispatch_hint);
    hdr.old_bases[static_cast<size_t>(RelocKind::TermPopRSB)] =
        reinterpret_cast<u64>(terminal_handler_pop_rsb_hint);
    hdr.old_bases[static_cast<size_t>(RelocKind::FastDispatchTable)] =
        reinterpret_cast<u64>(fast_dispatch_table.data());
    hdr.old_bases[static_cast<size_t>(RelocKind::ObjcHitCounter)] =
        reinterpret_cast<u64>(conf.inline_objc_hit_counter);
    hdr.old_bases[static_cast<size_t>(RelocKind::ObjcMissCounter)] =
        reinterpret_cast<u64>(conf.inline_objc_miss_counter);
    hdr.old_bases[static_cast<size_t>(RelocKind::CallbackThis)] =
        reinterpret_cast<u64>(conf.callbacks);
    // Emitted blocks RIP-load FP/vector immediates from BlockOfCode's ConstantPool (prelude).
    // A warm process only populates pool slots touched by GenRunCode; Emit slots stay zero and
    // movi-derived stores (e.g. dyld hash-table mask=1) write 0 → classic warm MAPERR.
    hdr.const_pool_used = pool.size();
    lock.unlock();

    FILE* f = nullptr;
    {
        const int wfd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (wfd < 0) {
            return 0;
        }
        f = fdopen(wfd, "wb");
        if (!f) {
            close(wfd);
            unlink(path.c_str());
            return 0;
        }
    }
    auto fail_close = [&]() -> size_t {
        std::fclose(f);
        unlink(path.c_str());
        return 0;
    };
    if (std::fwrite(&hdr, sizeof hdr, 1, f) != 1 || (chunk && std::fwrite(&base_off, 8, 1, f) != 1)) {
        return fail_close();
    }
    for (const auto& e : entries) {
        const u64 off = static_cast<u64>(static_cast<const u8*>(e.entrypoint) - begin);
        // a file of blocks that count is for training only: RunsClass above the size (no loader takes such a block)
        const u64 sz = e.size | RunsClass(static_cast<const u8*>(e.entrypoint)) << 32;
        const u64 desc = e.location_descriptor;
        if (std::fwrite(&desc, 8, 1, f) != 1 || std::fwrite(&off, 8, 1, f) != 1 || std::fwrite(&sz, 8, 1, f) != 1) {
            return fail_close();
        }
    }
    for (const auto& r : relocs) {
        const u32 off = r.offset;
        const u8 kind = static_cast<u8>(r.kind);
        if (std::fwrite(&off, 4, 1, f) != 1 || std::fwrite(&kind, 1, 1, f) != 1 ||
            std::fwrite("\0\0\0", 1, 3, f) != 3) {
            return fail_close();
        }
    }
    for (const auto& fm : fm_entries) {
        if (std::fwrite(&fm, sizeof fm, 1, f) != 1) {
            return fail_close();
        }
    }
    if (!links.empty() && std::fwrite(links.data(), sizeof(LinkPersist), links.size(), f) != links.size()) {
        return fail_close();
    }
    if (std::fwrite(slab.data(), 1, slab.size(), f) != slab.size()) {
        return fail_close();
    }
    if (hdr.const_pool_used) {
        if (std::fwrite(pool.data(), 1, pool.size(), f) != pool.size()) {
            return fail_close();
        }
    }
    const bool flushed = std::fflush(f) == 0;
    const bool closed = std::fclose(f) == 0;
    if (!flushed || !closed) {
        unlink(path.c_str());
        return 0;
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        size_t gap = 0;
        for (bool p : in_persisted) {
            if (!p) gap++;
        }
        std::fprintf(stderr,
                     "a64jitcache: save blocks=%zu fm=%zu relocs=%zu scrubbed_gap=%zu/%llu const_pool=%llu\n",
                     entries.size(), fm_entries.size(), relocs.size(), gap,
                     static_cast<unsigned long long>(code_size),
                     static_cast<unsigned long long>(hdr.const_pool_used));
    }
    return static_cast<size_t>(sizeof(PersistHeader) + entries.size() * 24 + relocs.size() * 8 +
                               fm_entries.size() * sizeof(FastmemPersist) + links.size() * sizeof(LinkPersist) + slab.size() +
                               hdr.const_pool_used);
}

std::vector<u64> A64EmitX64::ReadPersistentDescriptors(const std::string& path, const u8 cache_uuid[16], u64 build_id) {
    std::vector<u64> out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return out;
    }
    PersistHeader hdr{};
    // Hot sets outlive the format: A64JC05 files have the same layout up to n_links (8 bytes shorter header).
    const bool ok = std::fread(&hdr, sizeof hdr, 1, f) == 1;
    const bool v5 = ok && std::memcmp(hdr.magic, "A64JC05", 8) == 0;
    if (v5) {
        std::fseek(f, static_cast<long>(sizeof hdr - sizeof hdr.n_links), SEEK_SET);
    }
    if (ok && (v5 || std::memcmp(hdr.magic, kPersistMagic, 8) == 0) &&
        (build_id == 0 || hdr.build_id == build_id) && std::memcmp(hdr.uuid, cache_uuid, 16) == 0) {
        out.reserve(hdr.n_blocks);
        for (u64 i = 0; i < hdr.n_blocks; i++) {
            u64 e[3];
            if (std::fread(e, 8, 3, f) != 3) {
                out.clear();
                break;
            }
            out.push_back(e[0]);
        }
    }
    std::fclose(f);
    return out;
}

void A64EmitX64::BeginChunk(u64 code_off) {
    std::unique_lock lock{shared_mutex};
    ClearCache();
    code.SetCodePtr(static_cast<const u8*>(code.GetCodeBegin()) + code_off);
}

void A64EmitX64::SetConstantPoolRegion(const std::vector<u8>& pool, size_t region_off) {
    std::unique_lock lock{shared_mutex};
    code.EnableWriting();
    const size_t n = std::min(pool.size(), code.GetConstantPoolTotalBytes()) & ~size_t{15};
    if (n) {
        // keep the slots this process's prelude already filled (GenRunCode): the union only adds to them
        std::vector<u8> merged(pool.begin(), pool.begin() + n);
        const u8* live = code.GetConstantPoolData();
        const size_t live_n = std::min(code.GetConstantPoolUsedBytes(), n);
        for (size_t i = 0; i < live_n; i += 16) {
            static const u8 zero[16]{};
            if (std::memcmp(live + i, zero, 16) != 0) {
                std::memcpy(merged.data() + i, live + i, 16);
            }
        }
        code.RestoreConstantPool(merged.data(), n);
    }
    code.SetConstantPoolInsertionOffset(region_off);
    code.DisableWriting();
}

namespace {
struct FileView {
    PersistHeader hdr{};
    u64 code_off = 0;  // chunk files
    bool chunk = false;
    long data_off = 0;  // after the header (and code_off)
    u64 SlabLen() const { return hdr.code_size - code_off; }
    long PoolOff() const {
        return data_off + static_cast<long>(hdr.n_blocks * 24 + hdr.n_relocs * 8 + hdr.n_fastmem * sizeof(FastmemPersist) +
                                            hdr.n_links * sizeof(LinkPersist) + SlabLen());
    }
};
bool ReadView(FILE* f, FileView& v) {
    if (std::fread(&v.hdr, sizeof v.hdr, 1, f) != 1) {
        return false;
    }
    v.chunk = std::memcmp(v.hdr.magic, kChunkMagic, 8) == 0;
    if (!v.chunk && std::memcmp(v.hdr.magic, kPersistMagic, 8) != 0) {
        return false;
    }
    if (v.chunk && (std::fread(&v.code_off, 8, 1, f) != 1 || v.code_off > v.hdr.code_size)) {
        return false;
    }
    v.data_off = std::ftell(f);
    return true;
}
}  // namespace

std::vector<u8> A64EmitX64::ReadPersistentPool(const std::string& path) {
    std::vector<u8> out;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return out;
    }
    FileView v;
    if (ReadView(f, v) && v.hdr.const_pool_used && std::fseek(f, v.PoolOff(), SEEK_SET) == 0) {
        out.resize(v.hdr.const_pool_used);
        if (std::fread(out.data(), 1, out.size(), f) != out.size()) {
            out.clear();
        }
    }
    std::fclose(f);
    return out;
}

namespace {
// x86Sim Speed 9: the prelude (dispatcher, terminal handlers, ~7,700 fastmem fallback thunks: ~3.8 MB, ~1.8 MB of it
// written) is byte-identical in every process with the same layout, yet each kept a private copy (~46 MB over one sim's
// ~26 image processes). Content-addressed <aot>.prelude.<hash>: the first process publishes its bytes, the others map
// the file MAP_PRIVATE over their identical copy (a page written later becomes private again). Layout differences (the
// FastDispatch mask of apps vs daemons, a table that missed its fixed address) just give another file or no sharing.
// X86SIM_A64_PRELUDE_SHARE=0 turns it off.
// [zero_lo, zero_hi): whole pages known to be untouched (the free end of the constant pool): not read, a hole in the file.
void SharePrelude(const std::string& aot_path, u64 lo, u64 hi, u64 zero_lo, u64 zero_hi) {
    if (hi <= lo || (std::getenv("X86SIM_A64_PRELUDE_SHARE") && std::atoi(std::getenv("X86SIM_A64_PRELUDE_SHARE")) == 0)) {
        return;
    }
    if (zero_lo < lo || zero_hi > hi || zero_lo > zero_hi) {
        zero_lo = zero_hi = hi;
    }
    const u64 len = hi - lo;
    const std::array<std::pair<u64, u64>, 2> parts{{{0, zero_lo - lo}, {zero_hi - lo, len}}};  // offsets
    const u8* const p = reinterpret_cast<const u8*>(lo);
    u64 h = (0xcbf29ce484222325ull ^ (zero_hi - zero_lo)) * 0x100000001b3ull;
    for (const auto& [from, to] : parts) {
        for (u64 i = from; i + 8 <= to; i += 8) {
            u64 w;
            std::memcpy(&w, p + i, 8);
            h = (h ^ w) * 0x100000001b3ull;
        }
    }
    char hex[40];
    std::snprintf(hex, sizeof hex, ".prelude.%016llx", static_cast<unsigned long long>(h));
    const std::string file = aot_path + hex;
    int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        const std::string tmp = UniqueTmpPath(file);
        const int w = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (w < 0) {
            return;
        }
        bool ok = ftruncate(w, static_cast<off_t>(len)) == 0;
        for (const auto& [from, to] : parts) {
            for (u64 done = from; ok && done < to;) {
                const ssize_t n = pwrite(w, p + done, to - done, static_cast<off_t>(done));
                ok = n > 0;
                done += static_cast<u64>(std::max<ssize_t>(n, 0));
            }
        }
        close(w);
        if (!ok || (link(tmp.c_str(), file.c_str()) != 0 && errno != EEXIST)) {
            unlink(tmp.c_str());
            return;
        }
        unlink(tmp.c_str());
        fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return;
        }
    }
    struct stat st {};
    bool same = fstat(fd, &st) == 0 && static_cast<u64>(st.st_size) == len;
    if (same) {
        void* chk = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
        same = chk != MAP_FAILED;
        for (const auto& [from, to] : parts) {
            same = same && std::memcmp(static_cast<const u8*>(chk) + from, p + from, to - from) == 0;
        }
        if (chk != MAP_FAILED) {
            munmap(chk, len);
        }
    }
    if (same) {
        mmap(reinterpret_cast<void*>(lo), len, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_FIXED, fd, 0);
    }
    close(fd);
}

// Speed 28: the shared relocated image (.map) on huge pages. A copy on tmpfs (X86SIM_A64_AOT_HUGE_DIR, default
// /tmp/x86sim-a64-img: RAM; the container's /dev/shm is noexec) is filled through a MADV_HUGEPAGE mapping, so its
// page-cache folios are 2 MB (the mounts are huge=advise); every process maps it MAP_PRIVATE with MADV_HUGEPAGE and
// read faults map whole PMDs (the code region base is 2 MB aligned, so addresses and file offsets agree mod 2 MB).
// One copy per layout name; others in the directory are dropped when a new one is built (mapped ones stay alive
// until their processes exit). X86SIM_A64_AOT_HUGE=0: map the .map file itself as before.
// Speed 34: fills hp (huge-page tmpfs copy of the .map, after pad bytes: HugeImageFd) from mfd; false when it failed or got small pages.
bool BuildHugeCopy(const std::string& map_path, int mfd, const std::string& hp, u64 pad, u64 len) {
    const std::string tmp = UniqueTmpPath(hp);
    // O_EXCL + 64-bit random suffix: safe across overlapping PID namespaces (#447)
    const int w = open(tmp.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (w < 0) {
        return false;
    }
    bool ok = ftruncate(w, static_cast<off_t>(len)) == 0;
    void* m = ok ? mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, w, 0) : MAP_FAILED;
    ok = m != MAP_FAILED;
    if (ok) {
        madvise(m, len, MADV_HUGEPAGE);
        u64 done = pad;
        while (done < len) {
            const ssize_t n = pread(mfd, static_cast<u8*>(m) + done, std::min<u64>(len - done, 64ull << 20), static_cast<off_t>(done - pad));
            if (n <= 0) {
                break;
            }
            done += static_cast<u64>(n);
        }
        ok = done == len;
#ifdef MADV_COLLAPSE
        // best effort: folios the fault path left small, one 2 MB range at a time (a range the kernel finds no page for
        // ends the whole call)
        for (u64 o = 0; ok && o + (u64(2) << 20) <= len; o += u64(2) << 20) {
            madvise(static_cast<u8*>(m) + o, u64(2) << 20, MADV_COLLAPSE);
        }
#endif
        // keep the copy only when most of it is huge folios (PMD-mapped through this mapping); a 4 KB copy would just
        // double the image's RAM
        u64 pmd_kb = 0;
        if (ok) {
            if (FILE* sm = std::fopen("/proc/self/smaps", "r")) {
                char line[512];
                bool in = false;
                while (std::fgets(line, sizeof line, sm)) {
                    unsigned long a, b;
                    if (std::sscanf(line, "%lx-%lx ", &a, &b) == 2) {
                        in = a == reinterpret_cast<u64>(m);
                    } else if (in && std::sscanf(line, "ShmemPmdMapped: %lu", &a) == 1) {
                        pmd_kb = a;
                    }
                }
                std::fclose(sm);
            }
            if (pmd_kb * 1024 * 2 < len) {
                std::fprintf(stderr, "a64jitcache: huge image copy got %llu of %llu MB on 2 MB pages; mapping %s\n",
                             static_cast<unsigned long long>(pmd_kb >> 10), static_cast<unsigned long long>(len >> 20), map_path.c_str());
                ok = false;
                if (const int mk = open((hp + ".small").c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644); mk >= 0) {
                    close(mk);
                }
            }
        }
        munmap(m, len);
    }
    close(w);
    if (!ok || (link(tmp.c_str(), hp.c_str()) != 0 && errno != EEXIST)) {
        unlink(tmp.c_str());
        return false;
    }
    unlink(tmp.c_str());
    return true;
}


// Speed 35: starts a64hugecopy MAP HP unless a fresh HP.building marker says one runs. A raw clone without CLONE_VM
// and with no exit signal: the guest gets no SIGCHLD and its wait4(-1) never sees the child (only __WCLONE does);
// a64hugecopy forks the copy away at once, so the wait here is short.
void SpawnHugeCopy(const std::string& map_path, const std::string& hp, u64 pad) {
    struct stat ks {};
    if (stat((hp + ".building").c_str(), &ks) == 0 && time(nullptr) - ks.st_mtime < 300) {
        return;
    }
    Dl_info di{};
    if (!dladdr(reinterpret_cast<void*>(&SpawnHugeCopy), &di) || !di.dli_fname) {
        return;
    }
    std::string helper = di.dli_fname;
    helper = helper.substr(0, helper.rfind('/') + 1) + "a64hugecopy";
    if (access(helper.c_str(), X_OK) != 0) {
        return;
    }
    const std::string pad_s = std::to_string(pad);
    const char* argv[] = {helper.c_str(), map_path.c_str(), hp.c_str(), pad_s.c_str(), nullptr};
    const char* envp[] = {nullptr};
    const long pid = syscall(SYS_clone, CLONE_VFORK, 0, 0, 0, 0);
    if (pid == 0) {
        syscall(SYS_close_range, 3, ~0u, 0);
        syscall(SYS_execve, argv[0], argv, envp);
        syscall(SYS_exit, 127);
    }
    if (pid > 0) {
        int st = 0;
        while (waitpid(static_cast<pid_t>(pid), &st, __WCLONE) < 0 && errno == EINTR) {
        }
    }
}

// Perf 12: pad = (image address - file offset) mod 2 MB. The copy holds that many bytes before the .map's, so the copy's
// offsets line up with addresses modulo 2 MB and the kernel can map it with 2 MB pages (with offset 0x1000 at a page
// that is not 2 MB-aligned it never could: the 2026-11-03 A/B ran entirely on 4 KB mappings of the copy).
int HugeImageFd(const std::string& map_path, int mfd, u64 pad) {
    // Off by default (2026-11-03 defaults A/B, 3 fresh boots each): no measurable speed win over the file mapping
    // (Settings cold 4.34-4.51 vs 4.26-4.32 s, boot and taps equal), and the tmpfs copy pins the whole image in RAM
    // (1216 MB) where the page cache holds only touched, reclaimable pages. X86SIM_A64_AOT_HUGE=1 turns it on.
    if (const char* e = std::getenv("X86SIM_A64_AOT_HUGE"); !(e && std::atoi(e) == 1)) {
        return -1;
    }
    struct stat ms {};
    if (mfd < 0 || fstat(mfd, &ms) != 0 || ms.st_size <= 0) {
        return -1;
    }
    const u64 len = static_cast<u64>(ms.st_size) + pad;
    const char* d = std::getenv("X86SIM_A64_AOT_HUGE_DIR");
    const std::string dir = d ? d : "/tmp/x86sim-a64-img";
    mkdir(dir.c_str(), 0755);
    const std::string base = map_path.substr(map_path.rfind('/') + 1);
    const std::string hp = dir + "/" + base;
    int fd = open(hp.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st {};
    if (fd >= 0 && fstat(fd, &st) == 0 && static_cast<u64>(st.st_size) == len) {
        return fd;
    }
    if (fd >= 0) {
        close(fd);
    }
    // this boot's earlier attempt got mostly small pages (fragmented host memory): no copy, map the .map itself
    if (access((hp + ".small").c_str(), F_OK) == 0) {
        return -1;
    }
    // Speed 35: the copy no longer runs in a guest. The first process that finds no copy (and no fresh build marker)
    // starts linux/arm64jit's a64hugecopy next to libarm64jit.so (its own Linux process, detached) and maps the .map
    // itself, like every process until the copy is linked in. Speed 34's foreground copy (2-5 s in the first open after
    // an image change, under the layout lock) is opt-in: X86SIM_A64_AOT_HUGE_FG=1. ikernel's: every guest process
    // inherits the mapping of the first one, which so has to be the copy's.
    static const bool fg = [] { const char* e = std::getenv("X86SIM_A64_AOT_HUGE_FG"); return e && std::atoi(e) == 1; }();
    if (!fg) {
        SpawnHugeCopy(map_path, hp, pad);
        return -1;
    }
    if (DIR* dp = opendir(dir.c_str())) {
        while (dirent* de = readdir(dp)) {
            const std::string n = de->d_name;
            if (n != "." && n != ".." && n.compare(0, base.size(), base) != 0 && n.find(".map") != std::string::npos) {
                unlinkat(dirfd(dp), n.c_str(), 0);
            }
        }
        closedir(dp);
    }
    if (!BuildHugeCopy(map_path, mfd, hp, pad, len)) {
        return -1;
    }
    return open(hp.c_str(), O_RDONLY | O_CLOEXEC);
}

// Maps [lo, hi) of the image from the huge copy when there is one (else from mfd) at file offset off.
// x86Sim RAM 13: the shared image's file mappings stay out of core dumps (X86SIM_A64_IMAGE_DUMP=1 keeps them): a
// dump reads every mapped page, so each crashing image process faulted the whole 1.3 GB image into the page cache
// (WebKit's helpers abort on Safari's teardown: one dump pass showed 870 MB of image pages). The code is in the file.
static void ImageDontDump(void* m, size_t len) {
    static const bool keep = [] { const char* e = std::getenv("X86SIM_A64_IMAGE_DUMP"); return e && std::atoi(e) == 1; }();
    if (m != MAP_FAILED && !keep) {
        madvise(m, len, MADV_DONTDUMP);
    }
}

void* MapImageRange(const std::string& map_path, int mfd, u64 lo, u64 hi, off_t off) {
    const u64 pad = (lo - static_cast<u64>(off)) & ((u64(1) << 21) - 1);
    const int hfd = HugeImageFd(map_path, mfd, pad);
    void* m = mmap(reinterpret_cast<void*>(lo), hi - lo, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_FIXED,
                   hfd >= 0 ? hfd : mfd, hfd >= 0 ? off + static_cast<off_t>(pad) : off);
    ImageDontDump(m, hi - lo);
    if (hfd >= 0) {
        if (m != MAP_FAILED) {
            madvise(m, hi - lo, MADV_HUGEPAGE);
        }
        close(hfd);
    }
    return m;
}
}  // namespace

size_t A64EmitX64::LoadPersistentCache(const std::string& path, const u8 cache_uuid[16], u64 build_id,
                                       u64 cache_lo, u64 cache_hi, bool shared_image) {
    const auto share_prelude = [&](u64 end) {
        const u64 pool = reinterpret_cast<u64>(code.GetConstantPoolData());
        SharePrelude(path, reinterpret_cast<u64>(code.getCode()), end, (pool + code.GetConstantPoolUsedBytes() + 4095) & ~u64(4095),
                     (pool + code.GetConstantPoolTotalBytes()) & ~u64(4095));
    };
    int lock_fd = -1;
    SCOPE_EXIT {
        if (lock_fd >= 0) {
            close(lock_fd);  // releases the flock
        }
    };
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return 0;
    }
    const auto refuse = [&](const char* why) -> size_t {
        if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
            std::fprintf(stderr, "a64jitcache: %s refused: %s\n", path.c_str(), why);
        }
        std::fclose(f);
        return 0;
    };
    PersistHeader hdr{};
    if (std::fread(&hdr, sizeof hdr, 1, f) != 1) {
        return refuse("no header");
    }
    if (std::memcmp(hdr.magic, kPersistMagic, 8) != 0 || hdr.build_id != build_id ||
        std::memcmp(hdr.uuid, cache_uuid, 16) != 0) {
        return refuse("another format, build or shared cache");
    }
    u8* begin = const_cast<u8*>(static_cast<const u8*>(code.GetCodeBegin()));
    const u64 prelude_size = reinterpret_cast<u64>(begin) - reinterpret_cast<u64>(code.getCode());
    if (hdr.prelude_size != prelude_size) {
        std::fprintf(stderr,
                     "a64jitcache: prelude_size mismatch saved=%llu live=%llu (near/far call layout?)\n",
                     static_cast<unsigned long long>(hdr.prelude_size),
                     static_cast<unsigned long long>(prelude_size));
        std::fclose(f);
        return 0;
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr,
                     "a64jitcache: load begin old=%#llx new=%#llx ret old=%#llx new=%#llx prelude=%llu relocs=%llu fastmem=%llu\n",
                     static_cast<unsigned long long>(hdr.old_bases[static_cast<size_t>(RelocKind::CodeBegin)]),
                     static_cast<unsigned long long>(reinterpret_cast<u64>(begin)),
                     static_cast<unsigned long long>(hdr.old_bases[static_cast<size_t>(RelocKind::ReturnFromRun)]),
                     static_cast<unsigned long long>(reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress())),
                     static_cast<unsigned long long>(prelude_size),
                     static_cast<unsigned long long>(hdr.n_relocs),
                     static_cast<unsigned long long>(hdr.n_fastmem));
    }
    if (hdr.code_size == 0 || hdr.code_size > code.SpaceRemaining()) {
        return refuse("no code, or more than the code cache holds");
    }

    const long data_off = std::ftell(f);

    u64 new_bases[static_cast<size_t>(RelocKind::Count)]{};
    new_bases[static_cast<size_t>(RelocKind::CodeBegin)] = reinterpret_cast<u64>(begin);
    new_bases[static_cast<size_t>(RelocKind::ReturnFromRun)] =
        reinterpret_cast<u64>(code.GetReturnFromRunCodeAddress());
    new_bases[static_cast<size_t>(RelocKind::ForceReturn)] =
        reinterpret_cast<u64>(code.GetForceReturnFromRunCodeAddress());
    new_bases[static_cast<size_t>(RelocKind::TermFastDispatch)] =
        reinterpret_cast<u64>(terminal_handler_fast_dispatch_hint);
    new_bases[static_cast<size_t>(RelocKind::TermPopRSB)] =
        reinterpret_cast<u64>(terminal_handler_pop_rsb_hint);
    new_bases[static_cast<size_t>(RelocKind::FastDispatchTable)] =
        reinterpret_cast<u64>(fast_dispatch_table.data());
    new_bases[static_cast<size_t>(RelocKind::ObjcHitCounter)] =
        reinterpret_cast<u64>(conf.inline_objc_hit_counter);
    new_bases[static_cast<size_t>(RelocKind::ObjcMissCounter)] =
        reinterpret_cast<u64>(conf.inline_objc_miss_counter);
    new_bases[static_cast<size_t>(RelocKind::CallbackThis)] =
        reinterpret_cast<u64>(conf.callbacks);

    // Refuse kinds we cannot relocate (old base was set, new base is null, or vice versa for counters/callback).
    for (size_t k = 0; k < static_cast<size_t>(RelocKind::Count); k++) {
        const bool old_set = hdr.old_bases[k] != 0;
        const bool new_set = new_bases[k] != 0;
        if (old_set != new_set) {
            return refuse("a base address only one side has");
        }
    }

    // Stage 4 step 2: the code bytes after relocation, fastmem rebinding and linking depend only on this layout (the
    // bases below, the prelude's fallback thunks, the file). Processes with the same layout (ASLR off, fixed code cache
    // address) map one relocated copy MAP_PRIVATE: its pages stay shared until a process writes one (a later
    // link/unlink or invalidation copies just that page).
    const u64 page = 4096;
    const u64 begin_u64 = reinterpret_cast<u64>(begin);
    const u64 floor_u = begin_u64 & ~(page - 1);
    const u64 ceil_u = (begin_u64 + page - 1) & ~(page - 1);
    const u64 end_u64 = begin_u64 + hdr.code_size;
    const u64 end_ceil = (end_u64 + page - 1) & ~(page - 1);
    std::string map_path;
    bool mapped = false;
    const auto lock = [&] {
        if (lock_fd < 0 && !map_path.empty() && (lock_fd = open((map_path + ".lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644)) >= 0) {
            flock(lock_fd, LOCK_EX);
        }
    };
    if (shared_image && !std::getenv("X86SIM_A64_JITCACHE_NOLINK") && !std::getenv("X86SIM_A64_JITCACHE_SKIP_RANGE")) {
        u64 h = 0xcbf29ce484222325ull;
        const auto mix = [&h](u64 v) {
            for (int i = 0; i < 8; i++) {
                h = (h ^ ((v >> (8 * i)) & 0xff)) * 0x100000001b3ull;
            }
        };
        mix(std::bit_cast<u64>(kIndexMagic));
        struct stat st {};
        if (fstat(fileno(f), &st) == 0) {
            mix(static_cast<u64>(st.st_size));
            mix(static_cast<u64>(st.st_mtim.tv_sec) * 1000000000ull + static_cast<u64>(st.st_mtim.tv_nsec));
            mix(static_cast<u64>(st.st_ino));
        }
        for (u64 b : new_bases) {
            mix(b);
        }
        mix(prelude_size);
        mix(cache_lo);
        mix(cache_hi);
        for (const auto* m : {&read_fallbacks, &write_fallbacks, &exclusive_write_fallbacks}) {
            u64 x = 0;
            m->ForEach([&](const auto&, void (*fn)()) { x += reinterpret_cast<u64>(fn) * 0x9E3779B97F4A7C15ull; });
            mix(x);
        }
        char hex[24];
        std::snprintf(hex, sizeof hex, ".%016llx.map", static_cast<unsigned long long>(h));
        map_path = path + hex;
        // Speed 7: one process at a time builds and publishes the .map/.idx; the others wait here and map them
        // (with every daemon on the image, ~25 processes start together and each built a private copy).
        // x86Sim (#447): only a process that may write takes it. The .idx is published after the .map and neither changes
        // once published, so with the .idx there a process maps both without the lock (one process stalled under it, in
        // swap for minutes, held up every process starting with this layout, on every phone).
        if (access((map_path + ".idx").c_str(), F_OK) != 0) {
            lock();
        }
        const int mfd = open(map_path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat mst {};
        if (mfd >= 0 && fstat(mfd, &mst) == 0 && static_cast<u64>(mst.st_size) == end_u64 - floor_u) {
            const u64 head = std::min(ceil_u, end_u64) - begin_u64;
            bool ok = pread(mfd, begin, head, static_cast<off_t>(begin_u64 - floor_u)) == static_cast<ssize_t>(head);
            if (ok && end_ceil > ceil_u) {
                void* m = MapImageRange(map_path, mfd, ceil_u, end_ceil, static_cast<off_t>(ceil_u - floor_u));
                ok = m != MAP_FAILED;
            }
            mapped = ok;
        }
        if (mfd >= 0) {
            close(mfd);
        }
    }
    // Speed 7: static image metadata (see EmitX64::StaticImage); X86SIM_A64_AOT_LAZY=0 registers every block as before.
    const bool lazy = !map_path.empty() && !(std::getenv("X86SIM_A64_AOT_LAZY") && std::atoi(std::getenv("X86SIM_A64_AOT_LAZY")) == 0);
    // Speed 10: a published .map + complete .idx for this layout is all a process needs (sorted blocks, links and
    // fastmem sites; the layout hash in the name pins the fallbacks the index refers to). Every process on the image
    // used to parse ~1.2M entries, sort them and compare the result with the .idx (~300 ms each, 25+ per boot).
    // Training (AOT_BUILD / AOT_AUTOSAVE=1) keeps the full parse: a later save needs the reloc table.
    const bool training = std::getenv("X86SIM_A64_AOT_BUILD") ||
                          (std::getenv("X86SIM_A64_AOT_AUTOSAVE") && std::atoi(std::getenv("X86SIM_A64_AOT_AUTOSAVE")) == 1);
    if (mapped && lazy && !training && !(std::getenv("X86SIM_A64_AOT_FASTLOAD") && std::atoi(std::getenv("X86SIM_A64_AOT_FASTLOAD")) == 0)) {
        fastmem_patch_info.clear();
        if (MapStaticIndex(map_path + ".idx", begin)) {
            const u64 skip = hdr.n_blocks * 24 + hdr.n_relocs * 8 + hdr.n_fastmem * sizeof(FastmemPersist) +
                             hdr.n_links * sizeof(LinkPersist) + hdr.code_size;
            bool ok = std::fseek(f, data_off + static_cast<long>(skip), SEEK_SET) == 0;
            if (ok && hdr.const_pool_used) {
                std::vector<u8> pool_bytes(static_cast<size_t>(hdr.const_pool_used));
                ok = hdr.const_pool_used <= code.GetConstantPoolTotalBytes() &&
                     std::fread(pool_bytes.data(), 1, hdr.const_pool_used, f) == hdr.const_pool_used;
                if (ok) {
                    code.EnableWriting();
                    code.RestoreConstantPool(pool_bytes.data(), static_cast<size_t>(hdr.const_pool_used), false);
                    code.DisableWriting();
                }
            }
            if (ok) {
                code.SetCodePtr(begin + hdr.code_size);
                loaded_code_size = hdr.code_size;
                std::fclose(f);
                patch_information.clear();
                ClearFastDispatchTable();
                share_prelude(floor_u);
                return static_image.n_blocks;
            }
            static_image.Reset();
            static_by_code = nullptr;  // fall through to the full parse
            fastmem_patch_info.clear();
        }
        std::fseek(f, data_off, SEEK_SET);
    }
    lock();  // the full parse may publish the .map and .idx

    // one fread per section (it was three per block entry: ~4M calls per process)
    std::vector<std::tuple<u64, u64, u64>> entries;
    {
        std::vector<u64> raw(hdr.n_blocks * 3);
        if (std::fread(raw.data(), 8, raw.size(), f) != raw.size()) {
            std::fclose(f);
            return 0;
        }
        entries.resize(hdr.n_blocks);
        for (u64 i = 0; i < hdr.n_blocks; i++) {
            entries[i] = {raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]};
        }
    }

    std::vector<RelocEntry> relocs;
    {
        struct Raw {
            u32 off;
            u8 kind, pad[3];
        };
        static_assert(sizeof(Raw) == 8);
        std::vector<Raw> raw(hdr.n_relocs);
        if (std::fread(raw.data(), sizeof(Raw), raw.size(), f) != raw.size()) {
            std::fclose(f);
            return 0;
        }
        relocs.resize(hdr.n_relocs);
        for (u64 i = 0; i < hdr.n_relocs; i++) {
            if (raw[i].kind >= static_cast<u8>(RelocKind::Count) || static_cast<u64>(raw[i].off) + 8 > hdr.code_size) {
                std::fclose(f);
                return 0;
            }
            relocs[i] = {raw[i].off, static_cast<RelocKind>(raw[i].kind)};
        }
    }

    std::vector<FastmemPersist> fm_entries(hdr.n_fastmem);
    if (hdr.n_fastmem && std::fread(fm_entries.data(), sizeof(FastmemPersist), hdr.n_fastmem, f) != hdr.n_fastmem) {
        std::fclose(f);
        return 0;
    }

    std::vector<LinkPersist> links(hdr.n_links);
    if (hdr.n_links && std::fread(links.data(), sizeof(LinkPersist), hdr.n_links, f) != hdr.n_links) {
        std::fclose(f);
        return 0;
    }

    std::vector<FastmemTable::StaticEntry> static_fm;
    std::vector<u64> static_cbs;
    code.EnableWriting();
    if (mapped) {
        std::fseek(f, static_cast<long>(hdr.code_size), SEEK_CUR);
    } else if (std::fread(begin, 1, hdr.code_size, f) != hdr.code_size) {
        code.DisableWriting();
        std::fclose(f);
        return 0;
    }
    // Restore ConstantPool bytes that persisted blocks RIP-reference (see save comment).
    if (hdr.const_pool_used) {
        if (hdr.const_pool_used > code.GetConstantPoolTotalBytes()) {
            code.DisableWriting();
            std::fclose(f);
            return 0;
        }
        std::vector<u8> pool_bytes(static_cast<size_t>(hdr.const_pool_used));
        if (std::fread(pool_bytes.data(), 1, hdr.const_pool_used, f) != hdr.const_pool_used) {
            code.DisableWriting();
            std::fclose(f);
            return 0;
        }
        // Pool lives in the writable prelude (allocated before PreludeComplete); safe to fill now.
        code.RestoreConstantPool(pool_bytes.data(), static_cast<size_t>(hdr.const_pool_used));
        if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
            std::fprintf(stderr, "a64jitcache: restored const_pool %llu bytes\n",
                         static_cast<unsigned long long>(hdr.const_pool_used));
        }
    }
    // Apply emitter-recorded relocations against the new bases (already applied in a mapped copy).
    for (const auto& r : (mapped ? std::vector<RelocEntry>{} : relocs)) {
        const size_t ki = static_cast<size_t>(r.kind);
        const u64 old_base = hdr.old_bases[ki];
        const u64 new_base = new_bases[ki];
        if (old_base == 0 && new_base == 0) {
            continue;
        }
        u64* slot = reinterpret_cast<u64*>(begin + r.offset);
        const u64 old_val = *slot;
        *slot = old_val - old_base + new_base;
    }
    // Restore fastmem fault→fallback map; rebind callbacks to this process's prelude trampolines.
    // Also rewrite the deferred abort stub's `call rel32` (E8) so the TBI/high-bits slow path
    // hits the live trampoline even if prelude near/far layout drifted within the same size.
    const u64 new_begin = reinterpret_cast<u64>(begin);
    fastmem_patch_info.clear();
    size_t fm_bound = 0;
    size_t fm_call_patched = 0;
    size_t fm_outside = 0;  // sites not in the static table (the .idx alone is then incomplete)
    for (const auto& fm : fm_entries) {
        if (fm.fault_off < 0 || static_cast<u64>(fm.fault_off) >= hdr.code_size) {
            continue;
        }
        const u64 fault = static_cast<u64>(static_cast<s64>(new_begin) + fm.fault_off);
        const u64 resume = static_cast<u64>(static_cast<s64>(new_begin) + fm.resume_off);
        const auto key = std::make_tuple(fm.ordered != 0, static_cast<size_t>(fm.bitsize),
                                         static_cast<int>(fm.vaddr_idx), static_cast<int>(fm.value_idx));
        void (*fn)() = nullptr;
        if (fm.vaddr_idx < 16 && fm.value_idx < 16 && std::has_single_bit(fm.bitsize) && fm.bitsize >= 8 && fm.bitsize <= 128) {
            fn = fm.kind == 0 ? read_fallbacks[key] : fm.kind == 1 ? write_fallbacks[key] : fm.kind == 2 ? exclusive_write_fallbacks[key] : nullptr;
        }
        if (!fn) {
            continue;
        }
        const u64 delta = resume - fault;
        if (lazy && delta <= 0xFFFF && static_cast<u64>(fm.fault_off) <= 0xFFFFFFFFu) {
            const size_t ci = static_cast<size_t>(std::find(static_cbs.begin(), static_cbs.end(), reinterpret_cast<u64>(fn)) - static_cbs.begin());
            if (ci == static_cbs.size()) {
                static_cbs.push_back(reinterpret_cast<u64>(fn));
            }
            static_fm.push_back({static_cast<u32>(fm.fault_off), static_cast<u16>(delta), static_cast<u16>(ci)});
        } else {
            fastmem_patch_info.emplace(fault, FastmemPatchInfo{resume, reinterpret_cast<u64>(fn)});
            fm_outside++;
        }
        fm_bound++;
        // Abort stub shape: call wrapped_fn; <resume>. Patch E8 rel32 immediately before resume.
        // x86Sim RAM 3: only for a site with an out-of-line stub. An unchecked site (no stub) resumes right after its
        // own load/store, so the 5 bytes before resume are that instruction (a 0xE8 there is e.g. the disp8 of
        // [rax-0x18]): never patch inside it. A stub lies after the block body: resume - fault > 15 (the longest x86
        // instruction), and the old call target is a fallback in the prelude.
        const u64 prelude_begin = reinterpret_cast<u64>(code.getCode());
        // (Nor before a record of PlanLateStores.)
        if (fm.resume_off >= 5 && fm.resume_off - fm.fault_off > 15 && begin[static_cast<size_t>(fm.resume_off)] != kLateRecord) {
            u8* call_site = begin + static_cast<size_t>(fm.resume_off) - 5;
            s32 old_rel;
            std::memcpy(&old_rel, call_site + 1, sizeof(old_rel));
            // rel32 moves with the code: the prelude sits right before begin in both processes
            const u64 old_target = static_cast<u64>(static_cast<s64>(reinterpret_cast<u64>(call_site) + 5) + old_rel);
            const bool to_prelude = old_target >= prelude_begin && old_target < new_begin;
            if (call_site[0] == 0xE8 && to_prelude) {
                const u64 next = reinterpret_cast<u64>(call_site) + 5;
                const s32 rel = static_cast<s32>(static_cast<s64>(reinterpret_cast<u64>(fn) - next));
                if (std::memcmp(call_site + 1, &rel, sizeof(rel)) != 0) {  // no write (page copy) when unchanged
                    std::memcpy(call_site + 1, &rel, sizeof(rel));
                    fm_call_patched++;
                }
            }
        }
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr, "a64jitcache: rebound %zu/%zu fastmem sites (abort-call patched %zu)\n",
                     fm_bound, fm_entries.size(), fm_call_patched);
    }
    code.SetCodePtr(begin + hdr.code_size);
    loaded_code_size = hdr.code_size;
    code.DisableWriting();
    std::fclose(f);

    size_t loaded = 0;
    reloc_entries.assign(relocs.begin(), relocs.end());  // keep for a later re-save under the new bases
    // Optional diagnostic: X86SIM_A64_JITCACHE_SKIP_RANGE=lo-hi skips registering blocks in
    // [lo, hi) so they retranslate fresh (e.g. to bisect a bad translation).
    u64 skip_lo = 0, skip_hi = 0;
    if (const char* sk = std::getenv("X86SIM_A64_JITCACHE_SKIP_RANGE")) {
        std::sscanf(sk, "%llx-%llx", &skip_lo, &skip_hi);
    }
    // block_ranges is for IC invalidation only; cover a single guest insn (4 bytes). Using host
    // size as a guest PC span (the old bug) made ranges hundreds of bytes wide and could
    // invalidate / confuse overlapping blocks after IVAU.
    size_t linked = 0;
    if (lazy) {
        std::vector<StaticImage::Block> sb;
        sb.reserve(entries.size());
        for (const auto& [desc_v, off, sz] : entries) {
            const u64 pc = A64::LocationDescriptor{IR::LocationDescriptor{desc_v}}.PC();
            if (pc >= cache_lo && pc < cache_hi && off + sz <= hdr.code_size) {
                sb.push_back({desc_v, static_cast<u32>(off), static_cast<u32>(sz)});
            }
        }
        std::stable_sort(sb.begin(), sb.end(), StaticImage::BlockLess);
        sb.erase(std::unique(sb.begin(), sb.end(), [](const auto& a, const auto& b) { return a.desc == b.desc; }), sb.end());
        std::vector<StaticImage::Link> sl;
        sl.reserve(links.size());
        // x86Sim Perf 1c: PushRSB's `mov rcx, imm64` sites (MOV_RCX, 10 bytes) too. They were left out here (the
        // non-lazy path below keeps them), so no RSB push site of the image was ever linked, even to a block of the
        // image: every return in image code reached its return site through the dispatcher (cold Settings: tens of
        // millions of C++ lookups; since Perf 1b through the fast dispatch handler's table probe).
        for (const auto& l : links) {
            if (ValidLink(l.site_off, l.kind, hdr.code_size)) {
                sl.push_back({l.target, l.site_off, l.kind});
            }
        }
        std::stable_sort(sl.begin(), sl.end(), [](const auto& a, const auto& b) { return a.target < b.target; });
        std::sort(static_fm.begin(), static_fm.end(), [](const auto& a, const auto& b) { return a.off < b.off; });
        static_image.Reset();
        static_by_code = nullptr;
        static_image.code_begin = begin;
        static_image.own_blocks = std::move(sb);
        static_image.own_links = std::move(sl);
        static_image.blocks = static_image.own_blocks.data();
        static_image.n_blocks = static_image.own_blocks.size();
        static_image.links = static_image.own_links.data();
        static_image.n_links = static_image.own_links.size();
        if (!mapped) {
            // image-internal sites are linked in the code (a mapped copy has them already)
            const CodePtr save_code_ptr = code.getCurr();
            patching = true;
            code.EnableWriting();
            // Links are sorted by target, blocks by (PC, descriptor). For the unflagged targets
            // these orders agree, and an exact match is the first block at that PC. Walk them
            // together once. The high bits can reorder flagged targets, so look those up as before.
            size_t next = 0;
            for (size_t i = 0; i < static_image.n_links; i++) {
                const auto& l = static_image.links[i];
                size_t t;
                if (l.target == StaticImage::Pc(l.target)) {
                    while (next < static_image.n_blocks && StaticImage::Pc(static_image.blocks[next].desc) < l.target) {
                        ++next;
                    }
                    t = next;
                } else {
                    t = static_image.Index(l.target);
                }
                if (t < static_image.n_blocks && static_image.blocks[t].desc == l.target) {
                    PatchSite(static_cast<PatchInformation::Kind>(l.kind & 0xFF), begin + l.site_off, l.kind >> 8, IR::LocationDescriptor{l.target}, begin + static_image.blocks[t].off);
                    linked++;
                }
            }
            code.DisableWriting();
            patching = false;
            code.SetCodePtr(save_code_ptr);
        }
        patch_information.clear();
        loaded = static_image.n_blocks;
    }
    for (const auto& [desc_v, off, sz] : (lazy ? decltype(entries){} : entries)) {
        const A64::LocationDescriptor desc{IR::LocationDescriptor{desc_v}};
        const u64 pc = desc.PC();
        if (pc < cache_lo || pc >= cache_hi) {
            continue;
        }
        if (skip_hi && pc >= skip_lo && pc < skip_hi) {
            continue;
        }
        if (off + sz > hdr.code_size) {
            continue;
        }
        CodePtr ep = begin + off;
        BlockDescriptor bd{ep, static_cast<u32>(sz), 1};
        if (block_descriptors.insert({IR::LocationDescriptor{desc_v}, bd}).second) {
            lf_map.Set(desc_v, ep);
        }
        // the file keeps no guest length: the block is taken to reach kCachedBlockReach bytes (see there)
        const auto range = boost::icl::discrete_interval<u64>::closed(pc - std::min(pc, kCachedBlockLookBack), pc + kCachedBlockReach - 1);
        block_ranges.AddRange(range, desc);
        loaded++;
    }
    // Rebuild link sites (the slab holds every site in its unlinked form) and link callers to loaded blocks.
    if (!lazy) {
        patch_information.clear();
        falls.clear();
    }
    for (const auto& l : (lazy ? decltype(links){} : links)) {
        const auto kind = static_cast<PatchInformation::Kind>(l.kind & 0xFF);
        if (kind == PatchInformation::FALL) {
            falls.push_back({l.target, l.site_off, l.kind});
        }
        if (kind == PatchInformation::FALL || !ValidLink(l.site_off, l.kind, hdr.code_size)) {
            continue;
        }
        patch_information.Add(IR::LocationDescriptor{l.target}, kind, begin + l.site_off, l.kind >> 8);
    }
    if (!lazy && !std::getenv("X86SIM_A64_JITCACHE_NOLINK")) {
        code.EnableWriting();
        for (const auto& [desc, bd] : block_descriptors) {
            if (patch_information.count(desc)) {
                Patch(desc, bd.entrypoint);
                linked++;
            }
        }
        code.DisableWriting();
    }
    if (std::getenv("X86SIM_A64_JITCACHE_DEBUG")) {
        std::fprintf(stderr, "a64jitcache: %zu link sites, %zu target blocks linked, %s, fm calls patched %zu\n", links.size(),
                     linked, mapped ? "mapped" : "copied", fm_call_patched);
    }
    // First process with this layout: write the relocated, linked code for the next ones (ASLR off only; with ASLR
    // every process has its own layout), then map it over our private copy so this process shares it too.
    if (!mapped && !map_path.empty() && (personality(0xffffffff) & ADDR_NO_RANDOMIZE) && end_u64 > floor_u) {
        const std::string tmp = UniqueTmpPath(map_path);
        const int wfd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (wfd >= 0) {
            const u64 len = end_u64 - floor_u;
            u64 done = 0;
            // x86Sim Speed 19: all-zero 64 KB pieces (slot headroom, ~40% of the image) become holes: a sparse file
            // that reads back the same
            constexpr u64 kPiece = 64 * 1024;
            static const u8 kZero[kPiece] = {};
            bool tail_hole = false;
            while (done < len) {
                const u64 want = std::min(kPiece, len - done);
                const u8* src = reinterpret_cast<const u8*>(floor_u) + done;
                if (want == kPiece && std::memcmp(src, kZero, kPiece) == 0) {
                    if (lseek(wfd, static_cast<off_t>(kPiece), SEEK_CUR) < 0) {
                        break;
                    }
                    done += kPiece;
                    tail_hole = true;
                    continue;
                }
                const ssize_t n = write(wfd, src, want);
                if (n <= 0) {
                    break;
                }
                done += static_cast<u64>(n);
                tail_hole = false;
            }
            if (done == len && tail_hole && ftruncate(wfd, static_cast<off_t>(len)) != 0) {
                done = 0;
            }
            close(wfd);
            // link, not rename: when processes with this layout start together, the first file stays and every one
            // maps it (a rename would leave the earlier ones on a deleted copy). The contents are identical.
            const bool published = done == len && (link(tmp.c_str(), map_path.c_str()) == 0 || errno == EEXIST);
            unlink(tmp.c_str());
            if (published) {
                const int mfd = open(map_path.c_str(), O_RDONLY | O_CLOEXEC);
                struct stat mst {};
                bool same = mfd >= 0 && end_ceil > ceil_u && fstat(mfd, &mst) == 0 && static_cast<u64>(mst.st_size) == len;
                if (same) {
                    // another process's file: it must hold exactly our bytes (the layout hash should guarantee it)
                    void* chk = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, mfd, 0);
                    same = chk != MAP_FAILED && std::memcmp(static_cast<const u8*>(chk) + (begin_u64 - floor_u), begin, hdr.code_size) == 0;
                    if (chk != MAP_FAILED) {
                        munmap(chk, len);
                    }
                    if (!same) {
                        std::fprintf(stderr, "a64jitcache: %s differs from this process's relocated code; not mapped\n", map_path.c_str());
                    }
                }
                if (same) {
                    // identical bytes: swapping the private pages for the file's is invisible to the code
                    MapImageRange(map_path, mfd, ceil_u, end_ceil, static_cast<off_t>(ceil_u - floor_u));
                }
                if (mfd >= 0) {
                    close(mfd);
                }
            }
        }
    }
    if (lazy) {
        PublishStaticIndex(map_path + ".idx", std::move(static_fm), std::move(static_cbs), fm_outside == 0);
    }
    ClearFastDispatchTable();
    if (!map_path.empty()) {
        share_prelude(floor_u);
    }
    return loaded;
}

namespace {
struct IndexHeader {
    char magic[8];
    u64 n_blocks, n_links, n_fm, n_cbs;
    u64 complete;  // Speed 10: every fastmem site is in the static table (MapStaticIndex may skip the image parse)
    u64 n_pages, first_pc;  // StaticImage::pages (n_pages + 1 entries, none without pages)
    size_t PageEntries() const { return n_pages ? static_cast<size_t>(n_pages) + 1 : 0; }
};
}  // namespace

// Speed 7: the first process with a layout writes the static arrays to <map>.idx (published with link(), like the
// .map); every process maps the file shared and drops its private arrays when the contents match.
void A64EmitX64::PublishStaticIndex(const std::string& idx_path, std::vector<FastmemTable::StaticEntry> fm, std::vector<u64> cbs, bool complete) {
    static_image.dead.assign((static_image.n_blocks + 63) / 64, 0);
    static_image.live.assign((static_image.n_blocks + 63) / 64, 0);
    static_image.active = true;
    const u8* begin = static_image.code_begin;
    own_by_code = BlocksByCode();
    static_by_code = own_by_code.data();
    static_image.MakePages();
    const auto& pages = static_image.own_pages;
    IndexHeader h{};
    std::memcpy(h.magic, kIndexMagic, 8);
    h.n_blocks = static_image.n_blocks;
    h.n_links = static_image.n_links;
    h.n_fm = fm.size();
    h.n_cbs = cbs.size();
    h.complete = complete;
    h.n_pages = static_image.n_pages;
    h.first_pc = static_image.first_pc;
    const size_t o_cbs = sizeof h, o_blocks = o_cbs + cbs.size() * 8, o_links = o_blocks + h.n_blocks * sizeof(StaticImage::Block),
                 o_fm = o_links + h.n_links * sizeof(StaticImage::Link), o_by_code = o_fm + fm.size() * sizeof(FastmemTable::StaticEntry),
                 o_pages = o_by_code + h.n_blocks * sizeof(u32), len = o_pages + pages.size() * sizeof(u32);
    const auto same = [&](const u8* m) {
        return std::memcmp(m, &h, sizeof h) == 0 && std::memcmp(m + o_cbs, cbs.data(), cbs.size() * 8) == 0 &&
               std::memcmp(m + o_blocks, static_image.blocks, h.n_blocks * sizeof(StaticImage::Block)) == 0 &&
               std::memcmp(m + o_links, static_image.links, h.n_links * sizeof(StaticImage::Link)) == 0 &&
               std::memcmp(m + o_fm, fm.data(), fm.size() * sizeof(FastmemTable::StaticEntry)) == 0 &&
               std::memcmp(m + o_by_code, own_by_code.data(), h.n_blocks * sizeof(u32)) == 0 &&
               std::memcmp(m + o_pages, pages.data(), pages.size() * sizeof(u32)) == 0;
    };
    int fd = open(idx_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0 && (personality(0xffffffff) & ADDR_NO_RANDOMIZE)) {
        const std::string tmp = UniqueTmpPath(idx_path);
        const int wfd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (wfd >= 0) {
            if (FILE* w = fdopen(wfd, "wb")) {
                bool ok = std::fwrite(&h, sizeof h, 1, w) == 1;
                ok = ok && std::fwrite(cbs.data(), 8, cbs.size(), w) == cbs.size();
                ok = ok && std::fwrite(static_image.blocks, sizeof(StaticImage::Block), h.n_blocks, w) == h.n_blocks;
                ok = ok && std::fwrite(static_image.links, sizeof(StaticImage::Link), h.n_links, w) == h.n_links;
                ok = ok && std::fwrite(fm.data(), sizeof(FastmemTable::StaticEntry), fm.size(), w) == fm.size();
                ok = ok && std::fwrite(own_by_code.data(), sizeof(u32), h.n_blocks, w) == h.n_blocks;
                ok = ok && std::fwrite(pages.data(), sizeof(u32), pages.size(), w) == pages.size();
                const bool flushed = std::fflush(w) == 0;
                const bool closed = std::fclose(w) == 0;
                if (ok && flushed && closed) {
                    (void)link(tmp.c_str(), idx_path.c_str());
                }
            } else {
                close(wfd);
            }
            unlink(tmp.c_str());
        }
        fd = open(idx_path.c_str(), O_RDONLY | O_CLOEXEC);
    }
    struct stat st {};
    void* m = MAP_FAILED;
    if (fd >= 0 && fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) == len) {
        m = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
        ImageDontDump(m, len);
        if (m != MAP_FAILED && !same(static_cast<const u8*>(m))) {
            const u8* mm = static_cast<const u8*>(m);
            std::fprintf(stderr, "a64jitcache: %s differs from this process's index (hdr %d cbs %d blocks %d links %d fm %d); not mapped\n", idx_path.c_str(),
                         std::memcmp(mm, &h, sizeof h) != 0, std::memcmp(mm + o_cbs, cbs.data(), cbs.size() * 8) != 0,
                         std::memcmp(mm + o_blocks, static_image.blocks, h.n_blocks * sizeof(StaticImage::Block)) != 0,
                         std::memcmp(mm + o_links, static_image.links, h.n_links * sizeof(StaticImage::Link)) != 0,
                         std::memcmp(mm + o_fm, fm.data(), fm.size() * sizeof(FastmemTable::StaticEntry)) != 0);
            if (const char* d = std::getenv("X86SIM_A64_IDX_DUMP")) {
                if (FILE* w = std::fopen((std::string(d) + "/idx." + std::to_string(getpid())).c_str(), "wb")) {
                    std::fwrite(&h, sizeof h, 1, w);
                    std::fwrite(cbs.data(), 8, cbs.size(), w);
                    std::fwrite(static_image.blocks, sizeof(StaticImage::Block), h.n_blocks, w);
                    std::fwrite(static_image.links, sizeof(StaticImage::Link), h.n_links, w);
                    std::fwrite(fm.data(), sizeof(FastmemTable::StaticEntry), fm.size(), w);
                    std::fclose(w);
                }
            }
            munmap(m, len);
            m = MAP_FAILED;
        }
    }
    if (fd >= 0) {
        close(fd);
    }
    if (m != MAP_FAILED) {
        const u8* mb = static_cast<const u8*>(m);
        static_image.map = m;
        static_image.map_len = len;
        static_image.blocks = reinterpret_cast<const StaticImage::Block*>(mb + o_blocks);
        static_image.links = reinterpret_cast<const StaticImage::Link*>(mb + o_links);
        // (x = {} keeps the capacity)
        std::vector<StaticImage::Block>().swap(static_image.own_blocks);
        std::vector<StaticImage::Link>().swap(static_image.own_links);
        std::vector<FastmemTable::StaticEntry>().swap(static_fm_own);
        static_by_code = reinterpret_cast<const u32*>(mb + o_by_code);
        std::vector<u32>().swap(own_by_code);
        static_image.pages = h.n_pages ? reinterpret_cast<const u32*>(mb + o_pages) : nullptr;
        std::vector<u32>().swap(static_image.own_pages);
        fastmem_patch_info.SetStatic(reinterpret_cast<u64>(begin), reinterpret_cast<const FastmemTable::StaticEntry*>(mb + o_fm), fm.size(), reinterpret_cast<const u64*>(mb + o_cbs));
    } else {
        static_fm_own = std::move(fm);
        fastmem_patch_info.static_own = std::move(cbs);
        fastmem_patch_info.SetStatic(reinterpret_cast<u64>(begin), static_fm_own.data(), static_fm_own.size(), fastmem_patch_info.static_own.data());
    }
    malloc_trim(0);
}

// Speed 10: adopt a published, complete .idx without the image parse (see LoadPersistentCache). The file was written
// by a process with this layout (the name's hash), so its callbacks and offsets hold here.
bool A64EmitX64::MapStaticIndex(const std::string& idx_path, u8* begin) {
    const int fd = open(idx_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return false;
    }
    struct stat st {};
    IndexHeader h{};
    bool ok = fstat(fd, &st) == 0 && pread(fd, &h, sizeof h, 0) == static_cast<ssize_t>(sizeof h) &&
              std::memcmp(h.magic, kIndexMagic, 8) == 0 && h.complete == 1;
    const size_t o_cbs = sizeof h, o_blocks = o_cbs + h.n_cbs * 8, o_links = o_blocks + h.n_blocks * sizeof(StaticImage::Block),
                 o_fm = o_links + h.n_links * sizeof(StaticImage::Link), o_by_code = o_fm + h.n_fm * sizeof(FastmemTable::StaticEntry),
                 o_pages = o_by_code + h.n_blocks * sizeof(u32), len = o_pages + h.PageEntries() * sizeof(u32);
    ok = ok && static_cast<size_t>(st.st_size) == len;
    void* m = ok ? mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (m == MAP_FAILED) {
        return false;
    }
    ImageDontDump(m, len);
    const u8* mb = static_cast<const u8*>(m);
    static_image.Reset();
    static_by_code = reinterpret_cast<const u32*>(mb + o_by_code);
    static_image.code_begin = begin;
    static_image.map = m;
    static_image.map_len = len;
    static_image.blocks = reinterpret_cast<const StaticImage::Block*>(mb + o_blocks);
    static_image.n_blocks = h.n_blocks;
    static_image.links = reinterpret_cast<const StaticImage::Link*>(mb + o_links);
    static_image.n_links = h.n_links;
    static_image.pages = h.n_pages ? reinterpret_cast<const u32*>(mb + o_pages) : nullptr;
    static_image.n_pages = h.n_pages;
    static_image.first_pc = h.first_pc;
    static_image.dead.assign((h.n_blocks + 63) / 64, 0);
    static_image.live.assign((h.n_blocks + 63) / 64, 0);
    static_image.active = true;
    fastmem_patch_info.SetStatic(reinterpret_cast<u64>(begin), reinterpret_cast<const FastmemTable::StaticEntry*>(mb + o_fm), h.n_fm, reinterpret_cast<const u64*>(mb + o_cbs));
    return true;
}

std::string A64EmitX64::MemoryReport() const {
    const auto mb = [](double b) { return b / 1048576.0; };
    char buf[512];
    size_t used = 0;
    for (size_t w = 0; static_image.active && w < static_image.live.size(); w++) {
        used += static_cast<size_t>(__builtin_popcountll(static_image.live[w]));
    }
    std::snprintf(buf, sizeof buf,
                  "block_descriptors %.1f (%zu) patch_information %.1f (%zu) block_ranges %.1f fastmem %.1f (%zu) "
                  "relocs %.1f lf_map %.1f static %zu blocks (%zu used, %zu dead bits) %zu links %zu fm %s",
                  mb(block_descriptors.bucket_count() * (sizeof(IR::LocationDescriptor) + sizeof(BlockDescriptor) + 8)), block_descriptors.size(),
                  mb(patch_information.MemoryBytes()), patch_information.size(),
                  mb(block_ranges.MemoryBytes()),
                  mb(fastmem_patch_info.MemoryBytes()), fastmem_patch_info.size(),
                  mb(reloc_entries.capacity() * sizeof(RelocEntry)), mb(lf_map.MemoryBytes()),
                  static_image.n_blocks, used, static_image.dead.size() * 64, static_image.n_links,
                  fastmem_patch_info.static_size(), static_image.map ? "mapped" : (static_image.active ? "private" : "off"));
    // x86Sim RAM 3: fastmem faults (unchecked accesses with a tagged / out-of-range address, read-only pages)
    std::string r = buf;
    std::vector<std::pair<u64, u64>> top;
    for (const auto& [rip, n] : fault_sites) {
        top.emplace_back(n, rip);
    }
    std::sort(top.rbegin(), top.rend());
    r += fmt::format(" faults {} at {} sites, {} blocks checked", fastmem_faults, fault_sites.size(), checked_retranslations);
    for (size_t i = 0; i < top.size() && i < 4; i++) {
        u64 guest = 0;
        for (const auto& [loc, bd] : block_descriptors) {
            const u64 e = reinterpret_cast<u64>(bd.entrypoint);
            if (top[i].second >= e && top[i].second < e + bd.size) {
                guest = A64::LocationDescriptor{loc}.PC();
                break;
            }
        }
        r += fmt::format(" {:#x}x{} (block {:#x})", top[i].second, top[i].first, guest);
    }
    return r;
}

void A64EmitX64::ClearCache() {
    EmitX64::ClearCache();
    block_ranges.ClearCache();
    ClearFastDispatchTable();
    fastmem_patch_info.clear();
    fastmem_recompile_markers.clear();
    reloc_entries.clear();
    last_jump = {};
    cold_at = cold_end = nullptr;
    cold_from = nullptr;
    cold_areas.clear();
    loaded_code_size = 0;
    for (A64JitState* s : threads) {
        s->ResetRSB(ReturnMiss());
    }
}

void A64EmitX64::AddThread(A64JitState* s) {
    std::unique_lock lock{shared_mutex};
    threads.push_back(s);
}

void A64EmitX64::RemoveThread(A64JitState* s) {
    std::unique_lock lock{shared_mutex};
    threads.erase(std::remove(threads.begin(), threads.end(), s), threads.end());
}

size_t A64EmitX64::DropLiveTranslations(const std::vector<CodePtr>& pinned) {
    std::unique_lock lock{shared_mutex};
    if (block_descriptors.empty()) {
        return 0;
    }
    const u8* lo = nullptr;
    const u8* hi = nullptr;
    for (const auto& [desc, bd] : block_descriptors) {
        lf_map.Set(desc.Value(), nullptr);
        const u8* e = static_cast<const u8*>(bd.entrypoint);
        if (!lo || e < lo) {
            lo = e;
        }
        if (e + bd.size > hi) {
            hi = e + bd.size;
        }
    }
    if (static_image.active) {
        // A block that replaced a dead one of the image is linked from the image's code (PatchStaticSites): back to
        // the dispatcher, or those jumps go on into the pages released below.
        const CodePtr save_code_ptr = code.getCurr();
        code.EnableWriting();
        patching = true;
        for (const auto& [desc, bd] : block_descriptors) {
            if (static_image.Index(desc.Value()) < static_image.n_blocks) {
                PatchStaticSites(desc, nullptr);
            }
        }
        patching = false;
        code.SetCodePtr(save_code_ptr);
        code.DisableWriting();
    }
    decltype(block_descriptors){}.swap(block_descriptors);
    block_descriptors.max_load_factor(0.9f);
    patch_information.Release();
    block_ranges.ClearCache();
    fastmem_patch_info.ClearDynamic();
    decltype(fastmem_recompile_markers){}.swap(fastmem_recompile_markers);
    decltype(reloc_entries){}.swap(reloc_entries);
    ClearFastDispatchTable();
    for (A64JitState* s : threads) {
        s->ResetRSB(ReturnMiss());  // the pairs may hold addresses in the code that goes
    }
    // Their code: the whole pages within [lo, hi) of the main slab, but those of pinned code (the interpreter stub).
    // Live code is emitted after the static image, so lo is past it; new code goes on after the current end.
    const u8* slab_lo = static_cast<const u8*>(code.GetCodeBegin());
    const u8* slab_hi = code.MainCodeEnd();
    if (lo < slab_lo) {
        lo = slab_lo;
    }
    if (hi > slab_hi) {
        hi = slab_hi;
    }
    constexpr uintptr_t kPg = 4096;
    uintptr_t a = (reinterpret_cast<uintptr_t>(lo) + kPg - 1) & ~(kPg - 1);
    const uintptr_t b = reinterpret_cast<uintptr_t>(hi) & ~(kPg - 1);
    std::vector<uintptr_t> keep;
    for (CodePtr p : pinned) {
        const uintptr_t q = reinterpret_cast<uintptr_t>(p) & ~(kPg - 1);
        keep.push_back(q);
        keep.push_back(q + kPg);  // a stub that crosses a page
    }
    std::sort(keep.begin(), keep.end());
    size_t released = 0;
    for (const uintptr_t k : keep) {
        if (k < a || k >= b) {
            continue;
        }
        if (k > a) {
            madvise(reinterpret_cast<void*>(a), k - a, MADV_DONTNEED);
            released += k - a;
        }
        a = k + kPg;
    }
    if (a < b) {
        madvise(reinterpret_cast<void*>(a), b - a, MADV_DONTNEED);
        released += b - a;
    }
    return released;
}

bool A64EmitX64::InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges, bool function_entry) {
    auto locations = block_ranges.InvalidateRanges(ranges);
    if (static_image.active) {
        // static blocks keep no guest length either: any whose start is within kCachedBlockReach before the range or
        // kCachedBlockLookBack after it
        for (const auto& r : ranges) {
            const u64 first = boost::icl::first(r), last = boost::icl::last(r);
            if (last < first) {
                continue;
            }
            const u64 lo = function_entry ? first : first >= kCachedBlockReach - 1 ? first - (kCachedBlockReach - 1) : 0;
            const u64 hi = function_entry ? last : last + std::min(~last, kCachedBlockLookBack);
            const StaticImage::Block key{lo, 0, 0};
            for (const auto* b = std::lower_bound(static_image.blocks, static_image.blocks + static_image.n_blocks, key, StaticImage::BlockLess);
                 b != static_image.blocks + static_image.n_blocks && StaticImage::Pc(b->desc) <= hi; b++) {
                if (!static_image.Dead(static_cast<size_t>(b - static_image.blocks))) {
                    locations.insert(IR::LocationDescriptor{b->desc});
                }
            }
        }
    }
    // X86SIM_A64_INVAL_DEBUG=<path prefix> (debug): blocks found per range invalidation, to <prefix>.<pid>
    if (static const bool dbg = std::getenv("X86SIM_A64_INVAL_DEBUG") != nullptr; dbg) {
        size_t known = 0;
        for (const auto& l : locations) known += block_descriptors.count(l);
        static FILE* df = std::fopen((std::string(std::getenv("X86SIM_A64_INVAL_DEBUG")) + "." + std::to_string(getpid())).c_str(), "a");
        if (df) {
            std::fprintf(df, "a64 invalidate: %zu ranges [%#llx..] -> %zu locations, %zu registered\n", ranges.iterative_size(),
                         ranges.empty() ? 0ull : static_cast<unsigned long long>(boost::icl::first(*ranges.begin())), locations.size(), known);
            std::fflush(df);
        }
    }
    if (locations.empty()) {
        return false;
    }
    InvalidateBasicBlocks(locations);
    return true;
}

// Same slot as the emitted lookups (GenTerminalHandlers, EmitInlineFastDispatch)
A64EmitX64::FastDispatchEntry* A64EmitX64::FastDispatchSlot(u64 location_descriptor) const {
    return fast_dispatch_table.data() + ((FastDispatchHash(location_descriptor) & fast_dispatch_table_mask) >> 2);
}

bool A64EmitX64::GetBlockFillsFastDispatch() {
    // Speed 9: on by default (X86SIM_A64_GETBLOCK_FD=0 turns it off). Speed 7/8's cold-boot crashes with it were the
    // probe's torn 16-byte read (see FastDispatchLoad16). It changes the dispatcher's miss path (prelude size), so an
    // AOT image only loads in processes with the same setting.
    static const bool on = !(std::getenv("X86SIM_A64_GETBLOCK_FD") && std::atoi(std::getenv("X86SIM_A64_GETBLOCK_FD")) == 0);
    return on;
}

// x86Sim Speed 9: one 16-byte access each, in asm. clang compiled _mm_load_si128 + the two extracts into two 8-byte
// loads (key, then code): when another thread refilled the same slot in between, the probe matched location A's key
// and returned block B's code (X86SIM_A64_GETBLOCK_FD_VERIFY found swapped pairs; the guest jumped into the heap or
// got NULL back: the Speed 7/8 GetBlock probe crashes).
static inline __m128i FastDispatchLoad16(const void* p) {
    __m128i v;
    asm volatile("movdqa %1, %0" : "=x"(v) : "m"(*static_cast<const __m128i*>(p)));
    return v;
}

static inline void FastDispatchStore16(void* p, __m128i v) {
    asm volatile("movdqa %1, %0" : "=m"(*static_cast<__m128i*>(p)) : "x"(v) : "memory");
}

CodePtr A64EmitX64::FastDispatchProbe(u64 location_descriptor) const {
    const __m128i v = FastDispatchLoad16(FastDispatchSlot(location_descriptor));
    if (static_cast<u64>(_mm_cvtsi128_si64(v)) != location_descriptor) {
        return nullptr;
    }
    return reinterpret_cast<CodePtr>(_mm_cvtsi128_si64(_mm_unpackhi_epi64(v, v)));
}

void A64EmitX64::FastDispatchFill(u64 location_descriptor, CodePtr code_ptr) {
    FastDispatchStore16(FastDispatchSlot(location_descriptor),
                        _mm_set_epi64x(static_cast<s64>(reinterpret_cast<u64>(code_ptr)), static_cast<s64>(location_descriptor)));
}

void A64EmitX64::EmptyFastDispatchEntry(FastDispatchEntry* e) {
    FastDispatchStore16(e, _mm_set_epi64x(0, e == fast_dispatch_table.data() ? 4 : 0));  // PC 4 is entry 1's
}

void A64EmitX64::ClearFastDispatchTable() {
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        return;
    }
    // x86Sim: all-zero is empty, so a clear drops the pages instead of writing 4 MB per process; a concurrent reader
    // sees either the old entry or zeros (a miss). The first page is written: entry 0 is empty in another way.
    constexpr size_t kPage = 4096 / sizeof(FastDispatchEntry);
    for (size_t i = 0; i < kPage; i++) {
        EmptyFastDispatchEntry(&fast_dispatch_table.data()[i]);
    }
    madvise(fast_dispatch_table.data() + kPage, (fast_dispatch_table_size - kPage) * sizeof(FastDispatchEntry), MADV_DONTNEED);
}

void A64EmitX64::PlanStateOps(A64EmitContext& ctx) {
    using Op = IR::Opcode;
    std::array<IR::Inst*, 32> read{};  // per register (31: SP): its GetX, with no write to the register since
    for (auto& inst : ctx.block) {
        switch (inst.GetOpcode()) {
        case Op::A64GetX:
            read[A64::RegNumber(inst.GetArg(0).GetA64RegRef())] = &inst;
            continue;
        case Op::A64GetSP:
            read[31] = &inst;
            continue;
        case Op::A64SetW:
            read[A64::RegNumber(inst.GetArg(0).GetA64RegRef())] = nullptr;
            continue;
        case Op::A64CallSupervisor:
        case Op::A64ExceptionRaised:
            read.fill(nullptr);
            continue;
        case Op::A64SetX:
        case Op::A64SetSP:
            break;
        default:
            continue;
        }
        const bool sp = inst.GetOpcode() == Op::A64SetSP;
        const size_t reg = sp ? 31 : A64::RegNumber(inst.GetArg(0).GetA64RegRef());
        IR::Inst* const get = std::exchange(read[reg], nullptr);
        const IR::Value value = inst.GetArg(sp ? 0 : 1);
        if (!get || get->UseCount() != 1 || value.IsImmediate() || PinnedHost(static_cast<int>(reg))) {
            continue;
        }
        // SUBS x2, x2, y: the operation stays where it is (EmitSub), followed by its flags' SetNZCV and this write
        if (IR::Inst* const sub = value.GetInst(); sub->GetOpcode() == Op::Sub64 && sub->UseCount() == 2 && !sp) {
            auto next = std::next(IR::Block::iterator{*sub});
            if (next->GetOpcode() == Op::GetNZCVFromOp && next->GetArg(0).GetInst() == sub && (++next)->GetOpcode() == Op::A64SetNZCV && &*++next == &inst &&
                sub->GetArg(2).IsImmediate() && sub->GetArg(2).GetU1() && !sub->GetArg(0).IsImmediate() && sub->GetArg(0).GetInst() == get) {
                sub->SetArg(0, IR::Value{static_cast<u64>(reg)});
                ctx.block.Instructions().erase(*get);
                sub->SetBackendFlag(IR::Inst::kOnState);
                inst.SetBackendFlag(IR::Inst::kOnState);
            }
            continue;
        }
        if (value.GetInst()->UseCount() != 1) {
            continue;
        }
        IR::Inst* const op = value.GetInst();
        if (op->HasAssociatedPseudoOperation()) {
            continue;
        }
        const auto reads = [&](size_t arg) { return !op->GetArg(arg).IsImmediate() && op->GetArg(arg).GetInst() == get; };
        size_t operand = 0;
        switch (op->GetOpcode()) {
        case Op::Add64:
            if (!op->GetArg(2).IsImmediate() || op->GetArg(2).GetU1()) {
                continue;
            }
            [[fallthrough]];
        case Op::And64:
        case Op::Or64:
        case Op::Eor64:
            operand = reads(0) ? 0 : 1;
            break;
        case Op::Sub64:
            if (!op->GetArg(2).IsImmediate() || !op->GetArg(2).GetU1()) {
                continue;
            }
            break;
        case Op::LogicalShiftLeft64:
        case Op::LogicalShiftRight64:
        case Op::ArithmeticShiftRight64:
            if (!op->GetArg(1).IsImmediate() || op->GetArg(1).GetU8() > 63) {
                continue;
            }
            break;
        case Op::Not64:
            break;
        default:
            continue;
        }
        if (!reads(operand)) {
            continue;
        }
        // y goes to argument 1, in place of the register argument 0 is an immediate that nothing reads
        if (operand == 1) {
            const IR::Value other = op->GetArg(0);
            op->SetArg(1, other);
        }
        op->SetArg(0, IR::Value{u64{0}});
        ctx.block.Instructions().erase(*get);
        ctx.block.Instructions().erase(*op);
        inst.SetBackendFlag(IR::Inst::kOnState);
    }
}

void A64EmitX64::PlanIndexShifts(A64EmitContext& ctx) {
    for (auto& inst : ctx.block) {
        const bool is_64bit = inst.GetOpcode() == IR::Opcode::Add64;
        if ((!is_64bit && inst.GetOpcode() != IR::Opcode::Add32) || inst.HasAssociatedPseudoOperation() || inst.GetArg(0).IsImmediate() ||
            inst.GetArg(1).IsImmediate() || !inst.GetArg(2).IsImmediate() || inst.GetArg(2).GetU1()) {
            continue;
        }
        for (const size_t arg : {1, 0}) {
            IR::Inst* const shift = inst.GetArg(arg).GetInst();
            if (shift->GetOpcode() != (is_64bit ? IR::Opcode::LogicalShiftLeft64 : IR::Opcode::LogicalShiftLeft32) || shift->UseCount() != 1 ||
                shift->HasAssociatedPseudoOperation() || shift->GetArg(0).IsImmediate() || !shift->GetArg(1).IsImmediate() ||
                shift->GetArg(1).GetU8() > 3) {
                continue;
            }
            inst.SetIndexShift(shift->GetArg(1).GetU8());
            if (arg == 0) {
                inst.SetArg(0, inst.GetArg(1));
            }
            inst.SetArg(1, shift->GetArg(0));
            shift->ClearArgs();
            ctx.block.Instructions().erase(*shift);
            break;
        }
    }
}

void A64EmitX64::EmitStateOp(A64EmitContext& ctx, IR::Inst* op, const Xbyak::Address& addr) {
    using Op = IR::Opcode;
    auto args = ctx.reg_alloc.GetArgumentInfo(op);
    if (ctx.reg_alloc.preserve_flags) {
        ASSERT(StateOpKeepsFlags(op));
        const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
        code.mov(result, addr);
        if (args[1].FitsInImmediateS32()) {
            code.lea(result, ptr[result + args[1].GetImmediateS32()]);
        } else {
            code.lea(result, ptr[result + ctx.reg_alloc.UseGpr(args[1])]);
        }
        code.mov(addr, result);
        return;
    }
    const auto emit = [&](auto with_reg, auto with_imm) {
        if (args[1].FitsInImmediateS32()) {
            (code.*with_imm)(addr, static_cast<u32>(args[1].GetImmediateS32()));
        } else {
            (code.*with_reg)(addr, ctx.reg_alloc.UseGpr(args[1]));
        }
    };
    using Code = Xbyak::CodeGenerator;
    using Reg = void (Code::*)(const Xbyak::Operand&, const Xbyak::Operand&);
    using Imm = void (Code::*)(const Xbyak::Operand&, u32);
    switch (op->GetOpcode()) {
    case Op::Add64:
        emit(static_cast<Reg>(&Code::add), static_cast<Imm>(&Code::add));
        break;
    case Op::Sub64:
        emit(static_cast<Reg>(&Code::sub), static_cast<Imm>(&Code::sub));
        break;
    case Op::And64:
        emit(static_cast<Reg>(&Code::and_), static_cast<Imm>(&Code::and_));
        break;
    case Op::Or64:
        emit(static_cast<Reg>(&Code::or_), static_cast<Imm>(&Code::or_));
        break;
    case Op::Eor64:
        emit(static_cast<Reg>(&Code::xor_), static_cast<Imm>(&Code::xor_));
        break;
    case Op::LogicalShiftLeft64:
        code.shl(addr, args[1].GetImmediateU8());
        break;
    case Op::LogicalShiftRight64:
        code.shr(addr, args[1].GetImmediateU8());
        break;
    case Op::ArithmeticShiftRight64:
        code.sar(addr, args[1].GetImmediateU8());
        break;
    case Op::Not64:
        code.not_(addr);
        break;
    default:
        UNREACHABLE();
    }
}

// The operand whose register can become that of inst's result without a copy, when it is used for nothing else: an
// extension that has nothing to do, or the operand a two-operand x64 instruction overwrites
static const IR::Inst* SameRegister(const IR::Inst& inst) {
    using Op = IR::Opcode;
    const auto only_use = [&inst](size_t i) {
        const IR::Value arg = inst.GetArg(i);
        return !arg.IsImmediate() && arg.GetInst()->UseCount() == 1 ? arg.GetInst() : nullptr;
    };
    switch (inst.GetOpcode()) {
    case Op::ZeroExtendWordToLong:
    case Op::ZeroExtendByteToWord:
    case Op::ZeroExtendHalfToWord:
    case Op::ZeroExtendByteToLong:
    case Op::ZeroExtendHalfToLong:
        return EmitContext::IsZeroExtended32(inst.GetArg(0)) ? inst.GetArg(0).GetInst() : nullptr;
    case Op::SignExtendByteToWord:
    case Op::SignExtendHalfToWord:
    case Op::SignExtendByteToLong:
    case Op::SignExtendHalfToLong:
    case Op::SignExtendWordToLong:
        return !inst.GetArg(0).IsImmediate() && inst.GetArg(0).GetInst()->GetLoadAs() != IR::Inst::LoadAs::Zext ? inst.GetArg(0).GetInst() : nullptr;
    case Op::And32:
    case Op::And64:
    case Op::Or32:
    case Op::Or64:
    case Op::Eor32:
    case Op::Eor64:
    case Op::Mul32:
    case Op::Mul64:
        return only_use(0) ? only_use(0) : only_use(1);
    case Op::ConditionalSelect32:
    case Op::ConditionalSelect64:
        return only_use(2) ? only_use(2) : only_use(1);
    case Op::Sub32:
    case Op::Sub64:
    case Op::Not32:
    case Op::Not64:
    case Op::LogicalShiftLeft32:
    case Op::LogicalShiftLeft64:
    case Op::LogicalShiftRight32:
    case Op::LogicalShiftRight64:
    case Op::ArithmeticShiftRight32:
    case Op::ArithmeticShiftRight64:
        return only_use(0);
    default:
        return nullptr;
    }
}

void A64EmitX64::PlanValues(A64EmitContext& ctx) {
    using Op = IR::Opcode;
    // Backwards: per pinned guest register the value its next write stores, while nothing between looks at the register
    boost::container::static_vector<std::pair<int, const IR::Inst*>, 33> want;
    bool low_parts = false;
    const auto drop = [&want](int guest) {
        want.erase(std::remove_if(want.begin(), want.end(), [guest](const auto& w) { return w.first == guest; }), want.end());
    };
    for (auto iter = ctx.block.end(); iter != ctx.block.begin();) {
        const IR::Inst& inst = *--iter;
        const Op op = inst.GetOpcode();
        for (auto& [guest, value] : want) {
            if (value != &inst) {
                continue;
            }
            inst.SetPinHint(static_cast<std::uint8_t>(PinnedHost(guest)->getIdx()));
            value = SameRegister(inst);
        }
        const auto get = [&](int guest) { drop(guest); };
        const auto set = [&](int guest, const IR::Value& value) {
            drop(guest);
            if (!value.IsImmediate() && PinnedHost(guest)) {
                want.emplace_back(guest, value.GetInst());
            }
        };
        switch (op) {
        case Op::A64GetW:
        case Op::A64GetX:
            get(static_cast<int>(inst.GetArg(0).GetA64RegRef()));
            break;
        case Op::A64GetSP:
            get(31);
            break;
        case Op::A64SetW:
        case Op::A64SetX:
            set(static_cast<int>(inst.GetArg(0).GetA64RegRef()), inst.GetArg(1));
            break;
        case Op::A64SetSP:
            set(31, inst.GetArg(0));
            break;
        case Op::A64SideExitIf:
        case Op::A64SideExitIfBit:
        case Op::A64PopReturn:
        case Op::A64DataCacheOperationRaised:
        case Op::A64InstructionCacheOperationRaised:
            want.clear();
            break;
        case Op::LeastSignificantByte:
        case Op::LeastSignificantHalf:
        case Op::LeastSignificantWord:
            inst.SetBackendFlag(IR::Inst::kLowPartInPlace);
            low_parts = true;
            break;
        default:
            // whatever may look at the guest's registers (a fault too) finds them as they were before the write
            if (inst.IsMemoryReadOrWrite() || inst.IsBarrier() || inst.CausesCPUException()) {
                want.clear();
            }
            break;
        }
    }
    if (!low_parts) {
        return;
    }
    // A low part is read in place when every reader looks at that part only, and at most one of them has to zero-extend it
    for (const auto& inst : ctx.block) {
        const auto reads_low_part = [&inst](Op part) {
            switch (inst.GetOpcode()) {
            case Op::SignExtendByteToWord:
            case Op::SignExtendByteToLong:
            case Op::ZeroExtendByteToWord:
            case Op::ZeroExtendByteToLong:
            case Op::A64WriteMemory8:
                return part == Op::LeastSignificantByte;
            case Op::SignExtendHalfToWord:
            case Op::SignExtendHalfToLong:
            case Op::ZeroExtendHalfToWord:
            case Op::ZeroExtendHalfToLong:
            case Op::A64WriteMemory16:
                return part == Op::LeastSignificantHalf;
            case Op::SignExtendWordToLong:
            case Op::ZeroExtendWordToLong:
            case Op::A64WriteMemory32:
            case Op::A64SetW:
            case Op::Add32:
            case Op::Sub32:
            case Op::Mul32:
            case Op::And32:
            case Op::AndNot32:
            case Op::Or32:
            case Op::Eor32:
            case Op::Not32:
            case Op::IsZero32:
            case Op::LeastSignificantByte:
            case Op::LeastSignificantHalf:
            case Op::LogicalShiftLeft32:
            case Op::LogicalShiftRight32:
            case Op::ArithmeticShiftRight32:
            case Op::RotateRight32:
            case Op::LogicalShiftLeftMasked32:
            case Op::LogicalShiftRightMasked32:
            case Op::ArithmeticShiftRightMasked32:
            case Op::ConditionalSelect32:
                return part == Op::LeastSignificantWord;
            default:
                return false;
            }
        };
        for (size_t i = 0; i < inst.NumArgs(); i++) {
            const IR::Value arg = inst.GetArg(i);
            if (arg.IsImmediate() || !arg.GetInst()->HasBackendFlag(IR::Inst::kLowPartInPlace)) {
                continue;
            }
            const IR::Inst* part = arg.GetInst();
            const bool extends = inst.GetOpcode() == Op::ZeroExtendWordToLong || inst.GetOpcode() == Op::A64SetW;
            if (!reads_low_part(part->GetOpcode()) || (extends && part->HasBackendFlag(IR::Inst::kExtendedByUser))) {
                part->ClearBackendFlag(IR::Inst::kLowPartInPlace);
            } else if (extends) {
                part->SetBackendFlag(IR::Inst::kExtendedByUser);
            }
        }
    }
}

void A64EmitX64::EmitGetPinned(A64EmitContext& ctx, IR::Inst* inst, const Xbyak::Reg64& pinned, bool is_32bit) {
    // The value lives in the guest register's own host register until something writes that one (EmitSetPinned)
    if (is_32bit) {
        inst->SetBackendFlag(IR::Inst::kUpperBitsUnknown);
    }
    ctx.reg_alloc.DefinePinned(inst, pinned);
}

void A64EmitX64::EmitSetPinned(A64EmitContext& ctx, IR::Inst* inst, size_t arg, const Xbyak::Reg64& pinned, bool is_32bit) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto& value = args[arg];
    if (ctx.reg_alloc.IsIn(value, pinned)) {  // computed there (IR::Inst::GetPinHint)
        if (!is_32bit || EmitContext::IsZeroExtended32(inst->GetArg(arg))) {
            return;
        }
        if (ctx.reg_alloc.DiesNow(pinned)) {
            code.mov(pinned.cvt32(), pinned.cvt32());
            return;
        }
    }
    ctx.reg_alloc.EvictPinned(pinned);
    if (value.IsImmediate()) {
        ctx.reg_alloc.SetPinnedConstant(pinned, value.GetImmediateU64());
    } else if (value.IsInXmm() && !is_32bit) {
        code.movq(pinned, ctx.reg_alloc.UseXmm(value));
    } else if (is_32bit) {
        code.mov(pinned.cvt32(), ctx.reg_alloc.UseGpr(value).cvt32());
    } else {
        code.mov(pinned, ctx.reg_alloc.UseGpr(value));
    }
}

void A64EmitX64::LoadGuestX(const Xbyak::Reg64& dst, int guest) {
    if (const auto p = PinnedHost(guest)) {
        code.mov(dst, *p);
    } else {
        code.mov(dst, qword[r15 + PinnedGuestOffset(guest)]);
    }
}
void A64EmitX64::StoreGuestX(int guest, const Xbyak::Reg64& src) {
    if (const auto p = PinnedHost(guest)) {
        code.mov(*p, src);
    } else {
        code.mov(qword[r15 + PinnedGuestOffset(guest)], src);
    }
}

void A64EmitX64::GenTerminalHandlers() {
    // PC ends up in rdx, location_descriptor ends up in rbx
    const auto calculate_location_descriptor = [this] {
        // This calculation has to match up with A64::LocationDescriptor::UniqueHash
        // TODO: Optimization is available here based on known state of fpcr.
        code.mov(rdx, qword[r15 + JSO(pc)]);
        code.mov(rcx, A64::LocationDescriptor::pc_mask);
        code.and_(rcx, rdx);
        code.mov(ebx, dword[r15 + JSO(fpcr)]);
        code.and_(ebx, A64::LocationDescriptor::fpcr_mask);
        code.shl(rbx, A64::LocationDescriptor::fpcr_shift);
        code.or_(rbx, rcx);
    };

    Xbyak::Label fast_dispatch_cache_miss;

    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.align();
        terminal_handler_fast_dispatch_hint = code.getCurr<const void*>();
        calculate_location_descriptor();
        // Prelude (before GetCodeBegin): not in the persistent slab; no reloc entry needed.
        code.mov(rcx, reinterpret_cast<u64>(fast_dispatch_table.data()));  // rax, rbx, rcx, rdx: never pinned
        code.mov(rdx, rbx);  // FastDispatchHash
        code.shr(rdx, 54);
        code.xor_(edx, ebx);
        code.and_(edx, static_cast<u32>(fast_dispatch_table_mask));
        code.lea(rdx, ptr[rcx + rdx * 4]);
        if (conf.shared_translations) {
            // Entries are read and written as one aligned 16-byte access (atomic on AVX-capable x86): another
            // thread may be replacing the entry. xmm0/xmm1 are dead between blocks.
            Xbyak::Label shared_miss;
            code.movdqa(xmm0, xword[rdx]);
            code.movq(rax, xmm0);
            code.cmp(rbx, rax);
            code.jne(shared_miss, code.T_NEAR);
            code.pextrq(rax, xmm0, 1);
            code.jmp(rax);
            code.L(shared_miss);
            if (!GetBlockFillsFastDispatch()) {
                code.push(rdx);  // Perf 14: rdx (the entry) is caller-saved; rbp is a pinned guest register
                code.sub(rsp, 8);
            }
            code.LookupBlock();
            if (!GetBlockFillsFastDispatch()) {
                code.add(rsp, 8);
                code.pop(rdx);
            }
            // Speed 8: GetBlock fills the entry, with the shared mutex held; a store here after LookupBlock could put
            // back a block that another thread invalidated meanwhile.
            if (!GetBlockFillsFastDispatch()) {
                code.movq(xmm0, rbx);
                code.movq(xmm1, rax);
                code.punpcklqdq(xmm0, xmm1);
                code.movdqa(xword[rdx], xmm0);
            }
            code.jmp(rax);
        }
        code.cmp(rbx, qword[rdx + offsetof(FastDispatchEntry, location_descriptor)]);
        code.jne(fast_dispatch_cache_miss, code.T_NEAR);
        code.jmp(ptr[rdx + offsetof(FastDispatchEntry, code_ptr)]);
        code.L(fast_dispatch_cache_miss);
        code.mov(qword[rdx + offsetof(FastDispatchEntry, location_descriptor)], rbx);
        code.push(rdx);
        code.sub(rsp, 8);
        code.LookupBlock();
        code.add(rsp, 8);
        code.pop(rdx);
        code.mov(ptr[rdx + offsetof(FastDispatchEntry, code_ptr)], rax);
        code.jmp(rax);
        PerfMapRegister(terminal_handler_fast_dispatch_hint, code.getCurr(), "a64_terminal_handler_fast_dispatch_hint");

    }

    // x86Sim Load 1: the end of the ways out of shared link sites (EmitLink): these store rax as the guest PC and go on to
    // the fast dispatch probe or out of the run loop.
    code.align();
    terminal_handler_store_pc_return = code.getCurr<const void*>();
    code.mov(qword[r15 + JSO(pc)], rax);
    code.jmp(code.GetReturnFromRunCodeAddress());
    terminal_handler_store_pc_halt = code.getCurr<const void*>();
    code.mov(qword[r15 + JSO(pc)], rax);
    code.jmp(code.GetForceReturnFromRunCodeAddress());
    Xbyak::Label store_pc_dispatch, returned;
    terminal_handler_call_dispatch = code.getCurr<const void*>();
    code.pop(rcx);
    code.jmp(store_pc_dispatch);
    terminal_handler_return_miss = code.getCurr<const void*>();
    code.lea(rax, ptr[rip + returned]);
    code.push(rax);
    code.ret();
    code.L(returned);
    terminal_handler_pop_rsb_hint = code.getCurr<const void*>();
    LoadGuestX(rax, 30);
    code.L(store_pc_dispatch);
    terminal_handler_store_pc_dispatch = code.getCurr<const void*>();
    code.mov(qword[r15 + JSO(pc)], rax);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch) && terminal_handler_fast_dispatch_hint) {
        code.jmp(terminal_handler_fast_dispatch_hint);
    } else {
        code.jmp(code.GetReturnFromRunCodeAddress());
    }

    if (conf.shared_translations && conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        terminal_handler_rsb_stale = code.getCurr<const void*>();
        Xbyak::Label next;
        code.mov(qword[r15 + JSO(rsb_gen)], rcx);
        code.mov(rax, reinterpret_cast<u64>(terminal_handler_pop_rsb_hint));
        code.mov(ecx, static_cast<u32>(A64JitState::RSBSize * 8));
        code.L(next);
        code.mov(qword[r15 + rcx + JSO(rsb_codeptrs) - 8], rax);
        code.sub(ecx, 16);
        code.jnz(next);
        code.jmp(terminal_handler_fast_dispatch_hint ? terminal_handler_fast_dispatch_hint : code.GetReturnFromRunCodeAddress());
    }
}

void A64EmitX64::EmitPushRSB(EmitContext&, IR::Inst*) {
    // A32's return stack; A64 calls are A64PushReturn
}

bool A64EmitX64::UsesReturnTable(IR::LocationDescriptor location, bool is_single_step) const {
    return conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) && conf.HasOptimization(OptimizationFlag::BlockLinking) &&
           InlineFastDispatch() && !is_single_step && !conf.enable_cycle_counting &&
           !conf.very_verbose_debugging_output && (A64::LocationDescriptor{location}.FPCR().Value() & A64::LocationDescriptor::fpcr_mask) == 0;
}

void A64EmitX64::EmitA64PushReturn(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (!UsesReturnTable(ctx.block.Location(), ctx.IsSingleStep())) {
        return;
    }
    return_location = IR::LocationDescriptor{args[0].GetImmediateU64()};
    ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
    const Xbyak::Reg64 pair = ctx.reg_alloc.UseScratchGpr(args[1]);
    const Xbyak::Reg64 pc = lr_is_pc && PinnedHost(30) ? *PinnedHost(30) : ctx.reg_alloc.ScratchGpr();
    if (lr_is_pc && !PinnedHost(30)) {
        code.mov(pc, A64::LocationDescriptor{return_location}.PC());
        StoreGuestX(30, pc);
    } else if (!lr_is_pc) {
        code.mov(pc, A64::LocationDescriptor{return_location}.PC());
    }
    code.and_(pair.cvt32(), A64JitState::RSBMask);
    code.mov(qword[r15 + pair + JSO(rsb_codeptrs)], pc);
    return_site.clear();
    code.lea(rcx, ptr[rip + return_site]);
    code.mov(qword[r15 + pair + JSO(rsb_codeptrs) + 8], rcx);
    in_call = true;
}

// Not at the start of a cache line: a call would fetch the line before it for the one byte.
void A64EmitX64::EmitCallEntry(size_t align) {
    uintptr_t at;
    do {
        code.int3();
        at = reinterpret_cast<uintptr_t>(code.getCurr());
    } while (at % align != 0 || at % 64 == 0);
    *(code.getCurr<u8*>() - 1) = kCallEntry;
}

// The link to the block after the call, right behind the `call`. The guest PC of a return that gets here is X30, so it is
// the dispatch to X30 while that block is not linked.
void A64EmitX64::EmitReturnSite() {
    in_call = false;
    code.L(return_site);
    const auto block = GetBasicBlock(return_location);
    patch_information.Add(return_location, PatchInformation::MOV_RCX, code.getCurr());
    EmitPatchMovRcx(block ? block->entrypoint : nullptr);
    link_end = code.getCurr<const u8*>();
}

void A64EmitX64::EmitCallLink(const IR::LocationDescriptor& target, bool check_halt) {
    const u64 pc = A64::LocationDescriptor{target}.PC();
    const u8* halted = nullptr;
    if (check_halt) {
        code.cmp(dword[r15 + JSO(halt_reason)], 0);
        if (ColdRoom(15)) {
            code.jne(EmitCold(1, [&] {
                code.mov(rax, pc);
                code.jmp(terminal_handler_store_pc_halt);
            }));
        } else {
            halted = code.getCurr<const u8*>();
            code.db(0x0F);
            code.db(0x85);
            code.dd(0);
        }
    }
    // the rel32 of the call and the one of the jmp behind it (AlignPatch)
    const size_t at = reinterpret_cast<uintptr_t>(code.getCurr()) & 15;
    for (size_t n = at >= 7 && at <= 9 ? 10 - at : at >= 12 && at <= 14 ? 15 - at : 0; n; n--) {
        code.db(0x2E);
    }
    EmitLink(kCall, target, terminal_handler_call_dispatch);
    if (halted) {
        late_ways_out.push_back({halted, pc, terminal_handler_store_pc_halt});  // behind the call's (WayOut)
    }
    EmitReturnSite();
}

// `push; ret` in place of a jump: the host predicts it with the return stack that the guest's call filled (see kCallEntry)
void A64EmitX64::EmitReturn(const Xbyak::Reg64& pc, const Xbyak::Reg64& sp) {
    code.and_(sp.cvt32(), A64JitState::RSBMask);
    code.cmp(pc, qword[r15 + sp + JSO(rsb_codeptrs)]);
    code.jne(terminal_handler_return_miss);  // stores the PC (X30) itself
    code.push(qword[r15 + sp + JSO(rsb_codeptrs) + 8]);
    code.ret();
}

void A64EmitX64::EmitA64PopReturn(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg64 pc = ctx.reg_alloc.UseGpr(args[0]);
    if (!UsesReturnTable(ctx.block.Location(), ctx.IsSingleStep())) {
        code.mov(qword[r15 + JSO(pc)], pc);
        return;
    }
    EmitReturn(pc, ctx.reg_alloc.UseScratchGpr(args[1]));
}

void A64EmitX64::EmitA64SetCheckBit(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (check_bit_flag_only) {  // x86Sim: the CheckBit terminal right after branches on the host flag
        ctx.reg_alloc.UseGpr(args[0]);  // already in a register: nothing emitted
        return;
    }
    const Xbyak::Reg8 to_store = ctx.reg_alloc.UseGpr(args[0]).cvt8();
    code.mov(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], to_store);
}

// x86Sim: tiered translation (UserConfig::interpret_threshold): the code GetBlock hands out for a block that runs in the
// interpreter. Entered like a block (from the dispatcher, whose stack layout it keeps), it stores the pinned guest
// registers and NZCV (Perf 14) to the JIT state, calls fn (the interpreter, on the JIT state), loads them back and
// returns to the dispatcher, which looks up the PC the interpreter stopped at. It is in no block map: nothing links to it.
CodePtr A64EmitX64::EmitInterpStub(const void* fn) {
    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };
    EmitCallEntry(16);
    const CodePtr entry = code.getCurr<CodePtr>();
    EmitPinnedStore();
    code.mov(rax, reinterpret_cast<u64>(fn));
    code.call(rax);
    EmitPinnedLoad();
    code.jmp(code.GetReturnFromRunCodeAddress(), code.T_NEAR);
    return entry;
}

// x86Sim: side exits (TranslationOptions::max_side_exits). The taken path is the target's link, as a LinkBlock
// terminal emits it (patchable, with the halt check of a backward link); it may clobber anything, since the block is
// left there. The path not taken jumps over it and keeps every register: RAX, EmitCond's and the link's scratch, is
// reserved first so no live value is in it.
void A64EmitX64::EmitSideExitLink(A64EmitContext& ctx, IR::LocationDescriptor target) {
    host_flags_hold_nzcv = false;
    host_zf_is_check_bit = false;
    host_cf_is_check_bit = false;
    EmitTerminal(IR::Term::LinkBlock{target}, ctx.Location().SetSingleStepping(false), false);
}

void A64EmitX64::EmitA64SideExitIf(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const IR::Cond cond = args[0].GetImmediateCond();
    const IR::LocationDescriptor target{args[1].GetImmediateU64()};
    ASSERT(cond != IR::Cond::AL && cond != IR::Cond::NV);
    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);  // a mov at most: the host flags (host_flags_hold_nzcv) survive
    // EQ/NE, CS/CC, ... GT/LE: the inverse condition is the pair's other half
    Xbyak::Label stay = EmitCond(static_cast<IR::Cond>(static_cast<int>(cond) ^ 1));
    EmitSideExitLink(ctx, target);
    code.L(stay);
}

void A64EmitX64::EmitA64SideExitIfBit(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool when = args[1].GetImmediateU1();
    const IR::LocationDescriptor target{args[2].GetImmediateU64()};
    ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
    const Xbyak::Reg8 bit = ctx.reg_alloc.UseGpr(args[0]).cvt8();  // (movs at most: the flags survive)
    Xbyak::Label stay;
    // ZF = the bit when it comes from the IsZero right before (its test), else ZF = !bit
    const bool zf_set_when_bit = side_exit_zf_is_bit;
    if (!zf_set_when_bit) {
        code.test(bit, bit);
    }
    if (when == zf_set_when_bit) {
        code.jnz(stay, code.T_NEAR);  // bit == when <=> ZF == 1 here: stay when ZF == 0
    } else {
        code.jz(stay, code.T_NEAR);
    }
    EmitSideExitLink(ctx, target);
    code.L(stay);
}

void A64EmitX64::EmitA64GetCFlag(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    const u8 cc = TestStoredNzcv(IR::Cond::CS, result);
    code.set_cc(cc, result.cvt8());
    code.movzx(result, result.cvt8());
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.ScratchGpr().cvt32();
    const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();
    const auto load = [&] {
        if (nzcv_pinned) {
            code.mov(nzcv_raw, *nzcv_pinned);
        } else {
            code.mov(nzcv_raw, dword[r15 + JSO(cpsr_nzcv)]);
        }
    };

    // from the sub form (NZCV::FromSubForm): V = L ^ N, C = !B
    EmitStoredL(tmp);
    load();
    code.shr(nzcv_raw, NZCV::x64_n_flag_bit);
    code.xor_(tmp, nzcv_raw);
    code.and_(tmp, 1u << NZCV::x64_v_flag_bit);
    load();
    code.and_(nzcv_raw, NZCV::x64_mask & ~(1u << NZCV::x64_v_flag_bit));
    code.xor_(nzcv_raw, NZCV::sub_b_mask);
    code.or_(nzcv_raw, tmp);

    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        code.mov(tmp, NZCV::x64_mask);
        code.pext(nzcv_raw, nzcv_raw, tmp);
        code.shl(nzcv_raw, 28);
    } else {
        code.and_(nzcv_raw, NZCV::x64_mask);
        code.imul(nzcv_raw, nzcv_raw, NZCV::from_x64_multiplier);
        code.and_(nzcv_raw, NZCV::arm_mask);
    }

    ctx.reg_alloc.DefineValue(inst, nzcv_raw);
}

void A64EmitX64::EmitA64SetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();

    code.shr(nzcv_raw, 28);
    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv_raw, nzcv_raw, tmp);
    } else {
        code.imul(nzcv_raw, nzcv_raw, NZCV::to_x64_multiplier);
        code.and_(nzcv_raw, NZCV::x64_mask);
    }
    const Xbyak::Reg32 n = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(n, nzcv_raw);  // to the sub form (NZCV::ToSubForm): L = N ^ V, B = !C
    code.shr(n, NZCV::x64_n_flag_bit);
    code.xor_(nzcv_raw, n);
    code.xor_(nzcv_raw, NZCV::sub_b_mask);
    if (nzcv_pinned) {
        code.mov(*nzcv_pinned, nzcv_raw);
    } else {
        code.mov(dword[r15 + JSO(cpsr_nzcv)], nzcv_raw);
    }
    stored_l = StoredL::InBit0;
}

// x86Sim: the host flags (sub form) to the NZCV word; changes rax, not the flags
void A64EmitX64::EmitStoreHostFlags(bool borrow_implied, bool no_overflow) {
    code.lahf();
    if (!no_overflow) {
        code.setl(al);
    }
    const u32 add = (borrow_implied ? NZCV::sub_b_mask : 0) | (no_overflow ? NZCV::sub_s_mask : 0);  // both are 0 in ah
    if (nzcv_pinned && add) {
        code.lea(*nzcv_pinned, ptr[rax + add]);
    } else if (nzcv_pinned) {
        code.mov(*nzcv_pinned, eax);
    } else {
        if (add) {
            code.lea(eax, ptr[rax + add]);
        }
        code.mov(dword[r15 + JSO(cpsr_nzcv)], eax);
    }
}

// x86Sim: ... or how to get them, in place of them (NZCV::EvaluateRecipe); changes nothing else
void A64EmitX64::EmitStoreNzcvRecipe(const IR::NzcvRecipe& recipe) {
    if (nzcv_pinned) {
        code.mov(*nzcv_pinned, NZCV::EncodeRecipe(recipe));
    } else {
        code.mov(dword[r15 + JSO(cpsr_nzcv)], NZCV::EncodeRecipe(recipe));
    }
}

void A64EmitX64::EmitA64SetNZCV(A64EmitContext& ctx, IR::Inst* inst) {
    if (ctx.nzcv_in_host_flags) {  // x86Sim: nothing defined the value: the host flags are it, and they stay
        if (nzcv_store == NzcvStore::Now) {
            ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
            EmitStoreHostFlags(ctx.nzcv_borrow_implied, ctx.nzcv_no_overflow);
            stored_l = ctx.nzcv_no_overflow ? StoredL::IsN : StoredL::InBit0;
        } else if (nzcv_store == NzcvStore::RecipeNow) {
            EmitStoreNzcvRecipe(ctx.block.GetNzcvRecipe(*inst));
        }
        exit_borrow_implied = ctx.nzcv_borrow_implied;
        exit_no_overflow = ctx.nzcv_no_overflow;
        exit_recipe = ctx.block.GetNzcvRecipe(*inst);
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 to_store = ctx.reg_alloc.UseGpr(args[0]).cvt32();
    if (nzcv_pinned) {
        code.mov(*nzcv_pinned, to_store);
    } else {
        code.mov(dword[r15 + JSO(cpsr_nzcv)], to_store);
    }
    stored_l = StoredL::InBit0;
}

void A64EmitX64::EmitA64SetNZCVIf(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const IR::Cond cond = args[0].GetImmediateCond();
    const Xbyak::Reg32 then_ = ctx.reg_alloc.UseGpr(args[1]).cvt32();
    const Xbyak::Reg32 tmp = nzcv_pinned && !TestNeedsTmp(cond) ? eax : ctx.reg_alloc.ScratchGpr().cvt32();
    const Xbyak::Reg32 word = nzcv_pinned ? *nzcv_pinned : tmp;
    const u8 cc = host_flags_hold_nzcv ? HostCond(cond) : TestStoredNzcv(cond, tmp);
    code.mov(word, NZCV::ToSubForm(args[2].GetImmediateU32()));
    code.cmov_cc(cc, word, then_);
    if (!nzcv_pinned) {
        code.mov(dword[r15 + JSO(cpsr_nzcv)], word);
    }
    stored_l = StoredL::InBit0;
}

void A64EmitX64::EmitA64GetW(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        EmitGetPinned(ctx, inst, *p, true);
        return;
    }

    if (const auto same = ctx.reg_alloc.FindInState(static_cast<int>(reg), true)) {
        ctx.reg_alloc.DefineValue(inst, *same);
        return;
    }
    const Xbyak::Reg32 result = ctx.reg_alloc.ResultGpr(inst).cvt32();
    code.mov(result, dword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(inst, result);
    ctx.reg_alloc.SetInState(result, static_cast<int>(reg), true);
}

void A64EmitX64::EmitA64GetX(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        EmitGetPinned(ctx, inst, *p, false);
        return;
    }

    if (const auto same = ctx.reg_alloc.FindInState(static_cast<int>(reg), false)) {
        ctx.reg_alloc.DefineValue(inst, *same);
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ResultGpr(inst);
    code.mov(result, qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(inst, result);
    ctx.reg_alloc.SetInState(result, static_cast<int>(reg));
}

void A64EmitX64::EmitA64GetS(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movd(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetD(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movq(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetQ(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movaps(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetSP(A64EmitContext& ctx, IR::Inst* inst) {
    if (const auto p = PinnedHost(31)) {
        EmitGetPinned(ctx, inst, *p, false);
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ResultGpr(inst);
    code.mov(result, qword[r15 + JSO(sp)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, dword[r15 + JSO(fpcr)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

static u32 GetFPSRImpl(A64JitState* jit_state) {
    return jit_state->GetFpsr();
}

void A64EmitX64::EmitA64GetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(inst);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.stmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
    code.CallFunction(GetFPSRImpl);
}

void A64EmitX64::EmitA64SetW(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        EmitSetPinned(ctx, inst, 1, *p, true);
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (StoresLate(ctx, inst, args[1], static_cast<int>(reg))) {
        return;
    }
    const auto addr = qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (EmitContext::IsZeroExtended32(inst->GetArg(1)) && args[1].IsInGpr()) {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[1]);  // x86Sim: zero-extended already
        code.mov(addr, to_store);
        ctx.reg_alloc.SetInState(to_store, static_cast<int>(reg));
    } else {
        // TODO: zext tracking, xmm variant
        const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(args[1]);
        const Xbyak::Reg64 to_store = ctx.reg_alloc.ScratchGpr();
        code.mov(to_store.cvt32(), value.cvt32());
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64SetX(A64EmitContext& ctx, IR::Inst* inst) {
    if (lr_is_pc && !PinnedHost(30)) {
        return;  // the push stores it
    }
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    if (const auto p = PinnedHost(static_cast<int>(reg))) {
        EmitSetPinned(ctx, inst, 1, *p, false);
        return;
    }
    const auto addr = qword[r15 + JSO(reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (inst->HasBackendFlag(IR::Inst::kOnState)) {
        if (IR::Inst* const operation = inst->GetArg(1).GetInst(); !operation->HasBackendFlag(IR::Inst::kOnState)) {  // (else done: EmitSub)
            EmitStateOp(ctx, operation, addr);
        }
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (StoresLate(ctx, inst, args[1], static_cast<int>(reg))) {
        return;
    }
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (args[1].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[1]);
        code.mov(addr, to_store);
        ctx.reg_alloc.SetInState(to_store, static_cast<int>(reg));
    }
}

void A64EmitX64::EmitA64SetS(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();
    // TODO: Optimize
    code.pxor(tmp, tmp);
    code.movss(tmp, to_store);
    code.movaps(addr, tmp);
}

void A64EmitX64::EmitA64SetD(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    if (EmitContext::IsZeroUpper(inst->GetArg(1))) {
        code.movaps(addr, ctx.reg_alloc.UseXmm(args[1]));
        return;
    }
    const auto [to_store, value] = ctx.reg_alloc.UseXmmForResult(args[1]);
    code.movq(to_store, value);
    code.movaps(addr, to_store);
}

void A64EmitX64::EmitA64SetQ(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 + JSO(vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
    code.movaps(addr, to_store);
}

void A64EmitX64::EmitA64SetSP(A64EmitContext& ctx, IR::Inst* inst) {
    if (const auto p = PinnedHost(31)) {
        EmitSetPinned(ctx, inst, 0, *p, false);
        return;
    }
    const auto addr = qword[r15 + JSO(sp)];
    if (inst->HasBackendFlag(IR::Inst::kOnState)) {
        EmitStateOp(ctx, inst->GetArg(0).GetInst(), addr);
        return;
    }
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[0]);
        code.mov(addr, to_store);
    }
}

static void SetFPCRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpcr(value);
}

void A64EmitX64::EmitA64SetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.CallFunction(SetFPCRImpl);
    code.ldmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
}

static void SetFPSRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpsr(value);
}

void A64EmitX64::EmitA64SetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, code.ptr[code.r15 - A64JitState::kR15Bias]);  // x86Sim Perf 20: the JitState
    code.CallFunction(SetFPSRImpl);
    code.ldmxcsr(code.dword[code.r15 + JSO(guest_MXCSR)]);
}

// x86Sim: an import stub's guard (A64StubLinkPass): is the target it loaded the linked one? The CheckBit terminal after it
// branches on ZF; its other way takes the PC from the register compared.
void A64EmitX64::EmitA64StubGuard(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg64 pc = ctx.reg_alloc.UseGpr(args[0]);
    const Xbyak::Reg64 expected = ctx.reg_alloc.UseGpr(args[1]);
    code.cmp(pc, expected);
    stub_pc = pc.getIdx();
}

void A64EmitX64::EmitA64SetPC(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    if (pc_in_rax) {
        ctx.reg_alloc.Use(args[0], HostLoc::RAX);
        return;
    }
    const auto addr = qword[r15 + JSO(pc)];
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[0]);
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64CallSupervisor(A64EmitContext& ctx, IR::Inst* inst) {
    const bool had_host_call = ctx.has_host_call;
    ctx.has_host_call = true;
    ctx.reg_alloc.LeavePinned();  // stored and loaded here: the call may change guest registers
    EmitPinnedStore();
    ctx.reg_alloc.HostCall(nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const u32 imm = args[0].GetImmediateU32();
    // x86Sim Perf 8: a virtual call (see UserConfig::persist_svc_lo) keeps the block persistable
    if (const u64 pc = ctx.Location().PC(); conf.persist_svc_hi && pc >= conf.persist_svc_lo && pc < conf.persist_svc_hi) {
        struct MemberFunctionPointer {
            u64 ptr;  // 1 + vtable offset for a virtual function
            u64 adj;
        };
        const auto mfp = mcl::bit_cast<MemberFunctionPointer>(&A64::UserCallbacks::CallSVC);
        if ((mfp.ptr & 1) && mfp.adj == 0) {
            EmitMovAbs64(code.ABI_PARAM1, reinterpret_cast<u64>(conf.callbacks), RelocKind::CallbackThis);
            code.mov(code.ABI_PARAM2.cvt32(), imm);
            code.mov(rax, qword[code.ABI_PARAM1]);
            code.call(qword[rax + static_cast<u32>(mfp.ptr - 1)]);
            EmitPinnedLoad();
            code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
            ctx.has_host_call = had_host_call;
            return;
        }
    }
    Devirtualize<&A64::UserCallbacks::CallSVC>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], imm);
    });
    EmitPinnedLoad();
    // The kernel would have to execute ERET to get here, which would clear exclusive state.
    code.mov(code.byte[r15 + JSO(exclusive_state)], u8(0));
    // x86Sim: no PC=X30 rewrite here. The old one fired after every svc, including svcs not followed by a ret
    // (it skipped their code); that broke boot. Optional skip-ret lives in GuestThread::CallSVC.
}

void A64EmitX64::EmitA64ExceptionRaised(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.LeavePinned();  // (as for CallSupervisor; so are the next ones)
    EmitPinnedStore();
    ctx.reg_alloc.HostCall(nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate() && args[1].IsImmediate());
    const u64 pc = args[0].GetImmediateU64();
    const u64 exception = args[1].GetImmediateU64();
    Devirtualize<&A64::UserCallbacks::ExceptionRaised>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], pc);
        code.mov(param[1], exception);
    });
    EmitPinnedLoad();
}

void A64EmitX64::EmitA64DataCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.LeavePinned();
    EmitPinnedStore();
    ctx.reg_alloc.HostCall(nullptr, {}, args[1], args[2]);
    Devirtualize<&A64::UserCallbacks::DataCacheOperationRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad();
}

void A64EmitX64::EmitA64InstructionCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.LeavePinned();
    EmitPinnedStore();
    ctx.reg_alloc.HostCall(nullptr, {}, args[0], args[1]);
    Devirtualize<&A64::UserCallbacks::InstructionCacheOperationRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad();
}

void A64EmitX64::EmitA64DataSynchronizationBarrier(A64EmitContext&, IR::Inst*) {
    code.mfence();
    code.lfence();
}

void A64EmitX64::EmitA64DataMemoryBarrier(A64EmitContext& ctx, IR::Inst* inst) {
    // x86Sim: a full inner/non-shareable barrier (DMB ISH / NSH, the one Apple's code uses) only has to order stores
    // before later loads between CPUs: a locked RMW of the stack does that and costs about half an mfence (Linux's
    // smp_mb). Outer-shareable and system barriers (OSH / SY, also for device and write-combining memory) keep mfence.
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const u8 crm = args[0].GetImmediateU8();
    const u8 domain = crm >> 2;
    if (domain == 1 || domain == 2) {
        code.lock();
        code.or_(code.dword[rsp], 0);
    } else {
        code.mfence();
    }
}

void A64EmitX64::EmitA64InstructionSynchronizationBarrier(A64EmitContext& ctx, IR::Inst*) {
    if (!conf.hook_isb) {
        return;
    }

    ctx.has_host_call = true;
    ctx.reg_alloc.LeavePinned();
    EmitPinnedStore();
    ctx.reg_alloc.HostCall(nullptr);
    Devirtualize<&A64::UserCallbacks::InstructionSynchronizationBarrierRaised>(conf.callbacks).EmitCall(code);
    EmitPinnedLoad();
}

void A64EmitX64::EmitA64GenericAuthenticationCode(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(inst, args[0], args[1]);
    code.mov(code.ABI_PARAM3, reinterpret_cast<u64>(&*conf.ptrauth_generic_key));
    code.CallFunction(Common::Crypto::Qarma5GenericCode);
}

void A64EmitX64::EmitA64GetCNTFRQ(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.cntfrq_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetCNTPCT(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.has_host_call = true;
    ctx.reg_alloc.HostCall(inst);
    if (!conf.wall_clock_cntpct) {
        code.UpdateTicks();
    }
    Devirtualize<&A64::UserCallbacks::GetCNTPCT>(conf.callbacks).EmitCall(code);
}

void A64EmitX64::EmitA64GetCTR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.ctr_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetDCZID(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.dczid_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.shared_translations) {
        const Xbyak::Reg64 pointer = ctx.reg_alloc.ScratchGpr();
        code.mov(pointer, qword[r15 + JSO(tpidr_el0_ptr)]);
        const Xbyak::Reg64 value = ctx.reg_alloc.ResultGpr(inst);
        code.mov(value, qword[pointer]);
        ctx.reg_alloc.DefineValue(inst, value);
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (conf.tpidr_el0) {
        code.mov(result, u64(conf.tpidr_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetTPIDRRO(A64EmitContext& ctx, IR::Inst* inst) {
    if (conf.shared_translations) {
        const Xbyak::Reg64 value = ctx.reg_alloc.ResultGpr(inst);
        code.mov(value, qword[r15 + JSO(tpidrro_el0)]);
        ctx.reg_alloc.DefineValue(inst, value);
        return;
    }
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (conf.tpidrro_el0) {
        code.mov(result, u64(conf.tpidrro_el0));
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64SetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(args[0]);
    const Xbyak::Reg64 addr = ctx.reg_alloc.ScratchGpr();
    if (conf.shared_translations) {
        code.mov(addr, qword[r15 + JSO(tpidr_el0_ptr)]);
        code.mov(qword[addr], value);
    } else if (conf.tpidr_el0) {
        code.mov(addr, u64(conf.tpidr_el0));
        code.mov(qword[addr], value);
    }
}

std::string A64EmitX64::LocationDescriptorToFriendlyName(const IR::LocationDescriptor& ir_descriptor) const {
    const A64::LocationDescriptor descriptor{ir_descriptor};
    return fmt::format("a64_{:016X}_fpcr{:08X}",
                       descriptor.PC(),
                       descriptor.FPCR().Value());
}

void A64EmitX64::EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor, bool) {
    code.SwitchMxcsrOnExit();
    EmitPinnedStore();
    Devirtualize<&A64::UserCallbacks::InterpreterFallback>(conf.callbacks).EmitCall(code, [&](RegList param) {
        code.mov(param[0], A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], param[0]);
        code.mov(param[1].cvt32(), terminal.num_instructions);
    });
    EmitPinnedLoad();  // the interpreter wrote the JitState
    code.ReturnFromRunCode(true);  // TODO: Check cycles
}

void A64EmitX64::EmitTerminalImpl(IR::Term::ReturnToDispatch, IR::LocationDescriptor, bool) {
    code.ReturnFromRunCode();
}

void A64EmitX64::EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (in_call) {  // (halt checks: see below)
        EmitCallLink(terminal.next, conf.halt_check_all_links || A64::LocationDescriptor{terminal.next}.PC() <= A64::LocationDescriptor{initial_location}.PC());
        return;
    }
    // x86Sim Perf 9: a forward link (target above this block's start) skips the halt check. Any cycle of direct
    // links has a link whose target is at or below its block's start, and that one still checks, so a thread in a
    // loop still sees HaltExecution (indirect branches never checked). X86SIM_A64_HALT_ALL=1 via conf: every link.
    if (!conf.enable_cycle_counting && !conf.halt_check_all_links && !is_single_step &&
        conf.HasOptimization(OptimizationFlag::BlockLinking) &&
        A64::LocationDescriptor{terminal.next}.PC() > A64::LocationDescriptor{initial_location}.PC()) {
        EmitTerminalImpl(IR::Term::LinkBlockFast{terminal.next}, initial_location, is_single_step);
        return;
    }
    if (!conf.HasOptimization(OptimizationFlag::BlockLinking) || is_single_step) {
        code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ReturnFromRunCode();
        return;
    }

    if (conf.shared_translations) {
        const u64 pc = A64::LocationDescriptor{terminal.next}.PC();
        const auto halt = [&] {
            code.mov(rax, pc);
            code.jmp(terminal_handler_store_pc_halt);
        };
        if (conf.enable_cycle_counting) {
            code.cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);
            EmitLink(0xF, terminal.next, terminal_handler_store_pc_return);  // g
        } else {
            code.cmp(dword[r15 + JSO(halt_reason)], 0);
            if (Follows(terminal) && ColdRoom(15)) {
                code.jne(EmitCold(1, halt));
                EmitLink(kJmp, terminal.next, terminal_handler_store_pc_dispatch);
                return;
            }
            // x86Sim RAM 14: an unlinked site goes on through the fast dispatch probe (in the JIT, no Run() round trip):
            // image sites are not linked to live-translated code (that wrote into the shared image pages: ~1 GB of
            // private copies per iPhone), so this is their common path.
            EmitLink(0x4, terminal.next, terminal_handler_store_pc_dispatch);  // z
        }
        if (ColdRoom(15)) {
            code.jmp(EmitCold(1, halt), code.T_NEAR);
        } else {
            late_ways_out.push_back({code.getCurr<const u8*>(), pc, terminal_handler_store_pc_halt});
            code.db(0xE9);
            code.dd(0);
        }
        link_end = code.getCurr<const u8*>();
        return;
    }

    if (conf.enable_cycle_counting) {
        code.cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);

        patch_information.Add(terminal.next, PatchInformation::JG, code.getCurr());
        if (const auto next_bb = GetBasicBlock(terminal.next)) {
            EmitPatchJg(terminal.next, next_bb->entrypoint);
        } else {
            EmitPatchJg(terminal.next);
        }
    } else {
        code.cmp(dword[r15 + JSO(halt_reason)], 0);

        patch_information.Add(terminal.next, PatchInformation::JZ, code.getCurr());
        if (const auto next_bb = GetBasicBlock(terminal.next)) {
            EmitPatchJz(terminal.next, next_bb->entrypoint);
        } else {
            EmitPatchJz(terminal.next);
        }
    }

    code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
    code.mov(qword[r15 + JSO(pc)], rax);
    code.ForceReturnFromRunCode();
}

void A64EmitX64::EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor, bool is_single_step) {
    if (!conf.HasOptimization(OptimizationFlag::BlockLinking) || is_single_step) {
        code.mov(rax, A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.ReturnFromRunCode();
        return;
    }

    if (conf.shared_translations) {
        EmitLink(kJmp, terminal.next, terminal_handler_store_pc_dispatch);
        return;
    }
    patch_information.Add(terminal.next, PatchInformation::JMP, code.getCurr());
    if (auto next_bb = GetBasicBlock(terminal.next)) {
        EmitPatchJmp(terminal.next, next_bb->entrypoint);
    } else {
        EmitPatchJmp(terminal.next);
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::PopRSBHint, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (UsesReturnTable(initial_location, is_single_step)) {
        return;  // the A64PopReturn before it left the block
    }
    EmitTerminalImpl(IR::Term::FastDispatchHint{}, initial_location, is_single_step);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::FastDispatchHint, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch) || is_single_step) {
        code.ReturnFromRunCode();
        return;
    }
    if (InlineFastDispatch()) {
        EmitInlineFastDispatch(initial_location, std::exchange(pc_in_rax, false));
        return;
    }

    code.jmp(terminal_handler_fast_dispatch_hint);
}

// x86Sim Typing 1: the fast dispatch probe of an indirect branch (br / blr, objc_msgSend's IMP) inline, as Perf 7 did
// for returns: every site has its own `jmp rax`, which the host's indirect predictor keys on (one shared jump for all of
// them in the handler), and a block that does not write FPCR knows its exit's FPCR bits. The hit path only: a miss (or
// the other thread's torn entry) goes to the shared handler, which probes again and looks the block up. Same hash, table
// and entry format as GenTerminalHandlers; the table address is relocated (FastDispatchTable), its mask is per process
// (A64JitState::fd_mask). The guest PC is in rax (in_rax: only there; a miss stores it) or in [r15 + pc].
bool A64EmitX64::InlineFastDispatch() const {
    return conf.shared_translations && conf.HasOptimization(OptimizationFlag::FastDispatch) && code.HasHostFeature(HostFeature::SSE41);
}

void A64EmitX64::EmitInlineFastDispatch(IR::LocationDescriptor location, bool in_rax) {
    static_assert(A64::LocationDescriptor::pc_mask == 0x00FF'FFFF'FFFF'FFFFull);
    if (block_sets_fpcr) {  // msr fpcr ends its block
        code.jmp(terminal_handler_fast_dispatch_hint);
        return;
    }
    if (!in_rax) {
        code.mov(rax, qword[r15 + JSO(pc)]);
    }
    const u64 hi = static_cast<u64>(A64::LocationDescriptor{location}.FPCR().Value() & A64::LocationDescriptor::fpcr_mask)
                   << A64::LocationDescriptor::fpcr_shift;
    const Xbyak::Reg64 key = hi ? rbx : rax;  // FPCR 0: the PC itself; a tagged one misses (the handler drops the tag)
    if (hi) {
        code.mov(rbx, rax);
        code.shl(rbx, 8);
        code.shr(rbx, 8);
        code.mov(rcx, hi);
        code.or_(rbx, rcx);
    }
    code.mov(edx, eax);
    if (hi) {
        code.xor_(edx, static_cast<u32>(FastDispatchHash(hi)));
    }
    code.and_(edx, dword[r15 + JSO(fd_mask)]);
    EmitMovAbs64(rcx, reinterpret_cast<u64>(fast_dispatch_table.data()), RelocKind::FastDispatchTable);
    code.movdqa(xmm0, xword[rcx + rdx * 4]);
    code.movq(rcx, xmm0);
    code.cmp(rcx, key);
    if (in_call) {
        const auto miss = [&] { code.call(terminal_handler_call_dispatch); };
        const bool cold = ColdRoom(5);
        Xbyak::Label not_there;
        if (cold) {
            code.jne(EmitCold(1, miss));
        } else {
            code.jne(not_there);
        }
        code.pextrq(rcx, xmm0, 1);
        code.dec(rcx);  // to its kCallEntry
        AlignPatch(3, 4);
        code.call(rcx);
        EmitReturnSite();
        if (!cold) {
            code.L(not_there);
            miss();
        }
        return;
    }
    code.jne(terminal_handler_store_pc_dispatch);
    code.pextrq(rcx, xmm0, 1);
    code.jmp(rcx);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    switch (terminal.if_) {
    case IR::Cond::AL:
    case IR::Cond::NV:
        EmitTerminal(terminal.then_, initial_location, is_single_step);
        break;
    default: {
        ASSERT(code.GetJitStateInfo().nzcv_sub_form);
        const u8 cc = host_flags_hold_nzcv ? HostCond(terminal.if_) : TestStoredNzcv(terminal.if_, eax);
        EmitCondBranch(cc, terminal.then_, terminal.else_, initial_location, is_single_step, nzcv_store == NzcvStore::AtExit);
        break;
    }
    }
}

// x86Sim: the ways out of a block on a guest conditional branch (cc: the x64 condition of then_). One of them, if it can
// be, is linked by the conditional jump itself, the other by the jmp after it: the one whose block comes right behind
// (`following`: that jmp is a nop then), else the branch's: the way to the next instruction is the one taken 3 of 4 times.
// The way of the conditional jump must be a forward link (a backward one checks halt_reason first) with no flags to store on
// the way (store_nzcv: NzcvStore::AtExit).
void A64EmitX64::EmitCondBranch(u8 cc, const IR::Terminal& then_, const IR::Terminal& else_, IR::LocationDescriptor initial_location, bool is_single_step, bool store_nzcv) {
    using IR::NzcvNeed;
    const auto need = [&](const IR::Terminal& t) { return store_nzcv ? NeedOfNzcv(t) : NzcvNeed::Nothing; };
    const auto way_out = [&](const IR::Terminal& t, NzcvNeed n) {
        if (n == NzcvNeed::Word) {
            EmitStoreHostFlags(exit_borrow_implied, exit_no_overflow);
        } else if (n == NzcvNeed::Recipe) {
            EmitStoreNzcvRecipe(exit_recipe);
        }
        EmitTerminal(t, initial_location, is_single_step);
    };
    const auto* const then_link = boost::get<IR::Term::LinkBlock>(&then_);
    const auto* const else_link = boost::get<IR::Term::LinkBlock>(&else_);
    if (then_link && else_link && conf.shared_translations && conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step &&
        !conf.enable_cycle_counting && !conf.halt_check_all_links) {
        const auto pc = [](const IR::Term::LinkBlock* l) { return A64::LocationDescriptor{l->next}.PC(); };
        const auto forward = [&](const IR::Term::LinkBlock* l) { return pc(l) > A64::LocationDescriptor{initial_location}.PC(); };
        const bool then_is_next = pc(then_link) == next_pc;
        const IR::Terminal &next = then_is_next ? then_ : else_, &branch = then_is_next ? else_ : then_;
        const auto *const next_link = then_is_next ? then_link : else_link, *const branch_link = then_is_next ? else_link : then_link;
        // a recipe is one move that leaves the flags alone: worth doing for both ways, for the shorter way to `next`
        const bool recipe_first = need(next) == NzcvNeed::Recipe && need(branch) == NzcvNeed::Nothing && forward(next_link) && forward(branch_link);
        const bool can_next = forward(next_link) && (need(next) == NzcvNeed::Nothing || recipe_first);
        const bool can_branch = forward(branch_link) && need(branch) == NzcvNeed::Nothing;
        if (pc(then_link) != pc(else_link) && (can_next || can_branch)) {
            const bool link_next = can_next && !(can_branch && Follows(next));
            const auto* const direct = link_next ? next_link : branch_link;
            const IR::Terminal& other = link_next ? branch : next;
            if (link_next && recipe_first) {
                EmitStoreNzcvRecipe(exit_recipe);
            }
            EmitLink(direct == then_link ? cc : cc ^ 1, direct->next, terminal_handler_store_pc_dispatch);
            way_out(other, need(other));
            return;
        }
    }
    const bool then_last = !Follows(else_);
    const IR::Terminal &first = then_last ? else_ : then_, &last = then_last ? then_ : else_;
    Xbyak::Label pass;
    code.j_cc(then_last ? cc : cc ^ 1, pass);
    way_out(first, need(first));
    code.L(pass);
    way_out(last, need(last));
}

bool A64EmitX64::Follows(const IR::Terminal& way) const {
    const auto* const link = boost::get<IR::Term::LinkBlock>(&way);
    if (!link || !following) {
        return false;
    }
    if (following == A64::Jit::kNextPc) {
        return A64::LocationDescriptor{link->next}.PC() == next_pc && !block_descriptors.count(link->next);
    }
    return link->next.Value() == following;
}

void A64EmitX64::EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    Xbyak::Label fail;
    if (stub_pc >= 0) {
        const Xbyak::Reg64 pc{std::exchange(stub_pc, -1)};
        const bool call = in_call;
        const auto miss = [&] {
            code.mov(rax, pc);
            if (call) {
                code.call(terminal_handler_call_dispatch);
            } else {
                code.jmp(is_single_step ? terminal_handler_store_pc_return : terminal_handler_store_pc_dispatch);
            }
        };
        if (ColdRoom(8)) {
            code.jne(EmitCold(1, miss));
            EmitTerminal(terminal.then_, initial_location, is_single_step);
            return;
        }
        code.jne(fail, code.T_NEAR);
        EmitTerminal(terminal.then_, initial_location, is_single_step);
        code.L(fail);
        miss();
        return;
    }
    u8 cc = 0x5;  // nz
    if (host_zf_is_check_bit) {  // x86Sim Perf 22: ZF is the bit
        cc = 0x4;
    } else if (host_cf_is_check_bit) {  // x86Sim: CF is the bit (TestBit's bt)
        cc = 0x2;
    } else {
        code.cmp(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], u8(0));
    }
    host_flags_hold_nzcv = false;
    host_zf_is_check_bit = false;
    host_cf_is_check_bit = false;
    EmitCondBranch(cc, terminal.then_, terminal.else_, initial_location, is_single_step, false);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    host_flags_hold_nzcv = false;  // the cmp below
    code.cmp(dword[r15 + JSO(halt_reason)], 0);
    code.jne(code.GetForceReturnFromRunCodeAddress());
    if (terminal_handler_rsb_stale && !is_single_step) {
        // x86Sim: after an svc: see A64JitState::invalidate_gen_ptr
        code.mov(rcx, qword[r15 + JSO(invalidate_gen_ptr)]);
        code.mov(rcx, qword[rcx]);
        code.cmp(rcx, qword[r15 + JSO(rsb_gen)]);
        code.jne(terminal_handler_rsb_stale);
    }
    EmitTerminal(terminal.else_, initial_location, is_single_step);
}

// x86Sim: link sites are patched while other threads run them. The bytes that change lie in one aligned 16-byte block, which
// is written at once (cmpxchg16b) and fetched at once, so a thread executes the old ones or the new ones. They were
// 8-byte aligned: a nop in the way of most block exits.
// The instruction gets prefixes that do nothing in front, not a nop.
void A64EmitX64::AlignPatch(size_t offset, size_t size) {
    if (const size_t at = (reinterpret_cast<uintptr_t>(code.getCurr()) + offset) & 15; at + size > 16) {
        for (size_t n = 16 - at; n; n--) {
            code.db(0x2E);
        }
    }
}

// The writer holds the shared mutex. No store when unchanged (x86Sim RAM 14): a mapped AOT image page stays shared when it
// is linked again as it was.
void A64EmitX64::PatchCode(const void* at, const void* bytes, size_t size) {
    if (std::memcmp(at, bytes, size) == 0) {
        return;
    }
    const size_t offset = reinterpret_cast<uintptr_t>(at) & 15;
    ASSERT(offset + size <= 16);
    u64* const block = reinterpret_cast<u64*>(reinterpret_cast<uintptr_t>(at) - offset);
    u64 seen[2]{block[0], block[1]};
    bool done = false;
    while (!done) {
        u64 next[2]{seen[0], seen[1]};
        std::memcpy(reinterpret_cast<u8*>(next) + offset, bytes, size);
        asm volatile("lock cmpxchg16b %[block]"
                     : "=@ccz"(done), [block] "+m"(*reinterpret_cast<u64(*)[2]>(block)), "+a"(seen[0]), "+d"(seen[1])
                     : "b"(next[0]), "c"(next[1])
                     : "memory");
    }
}

void A64EmitX64::ReserveCold() {
    const u8* const at = code.getCurr<const u8*>();
    if (cold_at && at >= cold_at && static_cast<size_t>(at - cold_at) < kColdReach && cold_at + kColdMin <= cold_end) {
        return;
    }
    if (!cold_from || at < cold_from) {
        cold_from = at;
    }
    // about a fourth of the code: small at first, for the small chunks of an image
    const size_t size = std::clamp<size_t>(static_cast<size_t>(at - cold_from) / 4 & ~size_t(63), kColdAreaMin, kColdAreaMax);
    code.align(64);
    cold_at = code.getCurr<u8*>();
    cold_end = cold_at + size;
    code.SetCodePtr(cold_end);
    if (cold_at >= static_cast<const u8*>(code.GetCodeBegin())) {  // (the overflow region is not saved)
        cold_areas.emplace_back(static_cast<u32>(cold_at - static_cast<const u8*>(code.GetCodeBegin())), static_cast<u32>(size));
    }
}

void A64EmitX64::EmitLink(int cc, const IR::LocationDescriptor& target, const void* unlinked) {
    const auto kind = cc == kJmp ? PatchInformation::JMP : cc == kCall ? PatchInformation::CALL : PatchInformation::JCC;
    const u8* const begin = code.getCurr<const u8*>();
    AlignPatch(SiteSize(kind) - (cc == kJmp ? 5 : 4), cc == kJmp ? 5 : 4);
    const u8* const site = code.getCurr<const u8*>();
    const u64 pc = A64::LocationDescriptor{target}.PC();
    const u8* const unit = reinterpret_cast<const u8*>(reinterpret_cast<uintptr_t>(site) & ~uintptr_t(15));
    u32 stub = 0;
    if (ColdRoom(16) && static_cast<size_t>(unit - cold_at) / 16 < PatchTable::kMaxStub) {
        const u8* const at = EmitCold(16, [&] {
            code.db(0x48);
            code.db(0xB8);
            code.dq(pc);
            code.jmp(unlinked, code.T_NEAR);
        });
        stub = static_cast<u32>((unit - at) / 16);
    } else {
        late_ways_out.push_back({site, pc, unlinked});
    }
    if (cc == kJmp) {
        code.db(0xE9);
    } else if (cc == kCall) {
        code.db(0xE8);
    } else {
        code.db(0x0F);
        code.db(0x80 | cc);
    }
    code.dd(stub ? static_cast<u32>(WayOut(site, stub, target) - (site + SiteSize(kind))) : 0);
    link_end = code.getCurr<const u8*>();
    patch_information.Add(target, kind, site, stub);
    last_jump = cc == kJmp ? Jump{begin, static_cast<u32>(link_end - begin), patch_information.Added(), emitting, target.Value()} : Jump{};
    if (const auto linked = GetBasicBlock(target)) {
        PatchLink(kind, site, stub, target, linked->entrypoint);
    }
}

A64EmitX64::Jump A64EmitX64::TakeJump(u64 location) {
    const Jump jump = std::exchange(last_jump, Jump{});
    // (a block that sets FPCR ends in no link: `from` and `target` agree in the bits above the PC, which Link::From needs)
    if (!aot_successors || !cold_on || !jump.begin || jump.target != location || code.getCurr<const u8*>() != link_end ||
        A64::LocationDescriptor{IR::LocationDescriptor{jump.from}}.SetPC(0) != A64::LocationDescriptor{IR::LocationDescriptor{location}}.SetPC(0)) {
        return {};
    }
    const auto from = block_descriptors.find(IR::LocationDescriptor{jump.from});
    return from != block_descriptors.end() && from->second.persistable ? jump : Jump{};
}

// The block that took the jump's place has a host call: it is not saved, the one before it needs its jump. (A builder does not
// run what it translates.)
void A64EmitX64::KeepJump(const Jump& jump, const std::array<u8, 16>& bytes) {
    std::memcpy(const_cast<u8*>(jump.begin), bytes.data(), jump.size);
    const u64 at = static_cast<u64>(jump.begin - static_cast<const u8*>(code.GetCodeBegin()));
    std::erase_if(reloc_entries, [&](const RelocEntry& r) { return r.offset >= at && r.offset < at + jump.size; });
}

// Behind the block: a site not linked yet still has rel32 0
void A64EmitX64::EmitLateWaysOut() {
    for (const LateWayOut& w : late_ways_out) {
        u8* const rel = const_cast<u8*>(w.site) + (*w.site == 0x0F ? 2 : 1);
        const s32 at = static_cast<s32>(code.getCurr<const u8*>() - (rel + 4));
        code.db(0x48);
        code.db(0xB8);
        code.dq(w.pc);
        code.jmp(w.unlinked, code.T_NEAR);
        if (u32 now; std::memcpy(&now, rel, 4), now == 0) {
            std::memcpy(rel, &at, 4);
        }
    }
    late_ways_out.clear();
}

const u8* A64EmitX64::WayOut(const u8* site, u32 stub, const IR::LocationDescriptor& target_desc) {
    if (stub) {
        return reinterpret_cast<const u8*>(reinterpret_cast<uintptr_t>(site) & ~uintptr_t(15)) - size_t(stub) * 16;
    }
    // behind the block: the first `mov rax, pc` of its target (a halted thread's comes after it)
    std::array<u8, 10> way_out{0x48, 0xB8};
    const u64 pc = A64::LocationDescriptor{target_desc}.PC();
    std::memcpy(way_out.data() + 2, &pc, 8);
    constexpr size_t kReach = 1 << 20;
    const u8* const at = std::search(site, site + kReach, way_out.begin(), way_out.end());
    ASSERT(at != site + kReach);
    return at;
}

void A64EmitX64::PatchLink(PatchInformation::Kind kind, CodePtr location, u32 stub, const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    const u8* const site = static_cast<const u8*>(location);
    const u8* const next = site + SiteSize(kind);
    const u8* to = static_cast<const u8*>(target_code_ptr);
    const bool link = to && BlockOfCode::InRel32Reach(site, to);  // (main region <-> overflow region: stays unlinked)
    if (!link) {
        to = WayOut(site, stub, target_desc);
    } else if (kind == PatchInformation::CALL) {
        to--;  // its kCallEntry
    }
    const s32 rel = static_cast<s32>(to - next);
    if (kind != PatchInformation::JMP) {
        PatchCode(next - 4, &rel, 4);
        return;
    }
    std::array<u8, 5> bytes{0x66, 0x0F, 0x1F, 0x44, 0x00};  // a nop with the target's kCallEntry as its displacement
    if (!link || to != next + 1) {
        bytes[0] = 0xE9;
        std::memcpy(bytes.data() + 1, &rel, 4);
    }
    PatchCode(site, bytes.data(), 5);
}

void A64EmitX64::EmitPatchJg(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jg(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jg(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJz(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jz(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jz(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 23);
}

void A64EmitX64::EmitPatchJmp(const IR::LocationDescriptor& target_desc, CodePtr target_code_ptr) {
    if (target_code_ptr && !BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr)) {
        target_code_ptr = nullptr;  // x86Sim: beyond rel32 (overflow region)
    }
    const CodePtr patch_location = code.getCurr();
    if (target_code_ptr) {
        code.jmp(target_code_ptr);
    } else {
        code.mov(rax, A64::LocationDescriptor{target_desc}.PC());
        code.mov(qword[r15 + JSO(pc)], rax);
        code.jmp(code.GetReturnFromRunCodeAddress());
    }
    code.EnsurePatchLocationSize(patch_location, 22);
}

// x86Sim: a return site, `jmp rel32` (EmitReturnSite)
void A64EmitX64::EmitPatchMovRcx(CodePtr target_code_ptr) {
    EmitPatchRel32(0xE9, target_code_ptr && BlockOfCode::InRel32Reach(code.getCurr(), target_code_ptr) ? target_code_ptr : UnlinkedRsbTarget());
}

void A64EmitX64::EmitPatchRel32(u8 opcode, CodePtr target) {
    const u8* const site = code.getCurr<const u8*>();
    const s32 rel = static_cast<s32>(static_cast<const u8*>(target) - (site + kReturnSiteSize));
    if (patching) {
        PatchCode(site + 1, &rel, 4);
        return;
    }
    code.db(opcode);
    code.dd(static_cast<u32>(rel));
}

void A64EmitX64::Unpatch(const IR::LocationDescriptor& location) {
    EmitX64::Unpatch(location);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        EmptyFastDispatchEntry(FastDispatchSlot(location.Value()));
    }
}

}  // namespace Dynarmic::Backend::X64
