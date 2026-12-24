/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <boost/variant/get.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/a64_ir_emitter.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Optimization {

// x86Sim: cross-library import stubs (adrp x16, got@PAGE; ldr x16, [x16, got@PAGEOFF]; br x16) end in an indirect
// jump, so every call through one is a FastDispatch lookup. After constant propagation the target is a 64-bit load
// from a constant address. When the embedder can read that slot now (UserCallbacks::MemoryReadConstant64: the
// shared cache's bound GOTs), the block keeps the load and the jump to it, and links directly to the value it read,
// guarded: StubGuard(loaded, expected) in place of the SetPC, CheckBit{LinkBlock{expected}, FastDispatchHint}. A slot
// that changes later (interposing, rebinding) is dispatched to what was loaded; nothing is assumed.
void A64StubLinkPass(IR::Block& block, A64::UserCallbacks* cb) {
    if (!boost::get<IR::Term::FastDispatchHint>(&block.TerminalRef()))
        return;

    if (block.empty())
        return;
    IR::Inst* const set_pc = &block.back();
    if (set_pc->GetOpcode() != IR::Opcode::A64SetPC || set_pc->GetArg(0).IsImmediate())
        return;
    // SetPC's argument is X(Rn) read back through Identity (IdentityRemovalPass runs after this pass)
    IR::Inst* load = set_pc->GetArg(0).GetInst();
    while (load->GetOpcode() == IR::Opcode::Identity && !load->GetArg(0).IsImmediate())
        load = load->GetArg(0).GetInst();
    if (load->GetOpcode() != IR::Opcode::A64ReadMemory64 || !load->GetArg(1).IsImmediate())
        return;

    const auto target = cb->MemoryReadConstant64(load->GetArg(1).GetU64());
    if (!target || (*target & 3) != 0)
        return;

    // The ADRP's page in x16 is replaced by the loaded value, and only the load comes between: it cannot fault (the slot
    // was just read, in memory every process has mapped), so no one can see the page there.
    IR::Inst* page = nullptr;
    bool only_load = true;
    for (auto& inst : block) {
        only_load = only_load && (!inst.MayHaveSideEffects() || inst.WritesToCoreRegister() || &inst == load);
        if (inst.GetOpcode() != IR::Opcode::A64SetX) {
            continue;
        }
        if (page && only_load && page->GetArg(0).GetA64RegRef() == inst.GetArg(0).GetA64RegRef()) {
            page->Invalidate();
        }
        page = inst.GetArg(1).IsImmediate() ? &inst : nullptr;
    }

    A64::IREmitter ir{block};
    ir.SetInsertionPointAfter(set_pc);
    ir.StubGuard(IR::U64{IR::Value{load}}, *target);
    set_pc->Invalidate();
    block.Instructions().erase(IR::Block::iterator{set_pc});

    const auto here = A64::LocationDescriptor{block.Location()};
    block.ReplaceTerminal(IR::Term::CheckBit{IR::Term::LinkBlock{here.SetPC(*target)}, IR::Term::FastDispatchHint{}});
}

}  // namespace Dynarmic::Optimization
