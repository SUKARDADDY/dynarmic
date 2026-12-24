/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <algorithm>
#include <array>
#include <optional>

#include <boost/variant/get.hpp>
#include <mcl/bit/bit_field.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Optimization {

namespace {

using IR::NzcvNeed;
using IR::NzcvRecipe;

u32 Bits(u32 v, unsigned hi, unsigned lo) {
    return mcl::bit::get_bits<u32>(lo, hi, v);
}

// What an instruction of the code after a block does, as far as NZCV is concerned
struct Effect {
    enum Kind {
        Keeps,    ///< only the registers in `written` change; cannot fault or raise an exception
        Sets,     ///< ... and all of NZCV is written, none of it read
        Access,   ///< a guest memory access (it may fault), then the registers in `written` change
        Unknown,  ///< anything else: reads NZCV, traps, is not a valid encoding, or was not looked at
    } kind;
    u32 written = 0;  ///< general purpose registers, one bit each (bit 31: SP or none)
};

Effect LoadStoreEffect(u32 insn) {
    const u32 size = Bits(insn, 31, 30), opc = Bits(insn, 23, 22), rt = Bits(insn, 4, 0), rn = Bits(insn, 9, 5);
    const bool vec = Bits(insn, 26, 26);
    const u32 base = 1u << rn;
    if ((insn & 0x3FFF7C00) == 0x085F7C00 || (insn & 0x3FFFFC00) == 0x08DFFC00) {  // LDXR, LDAXR, LDAR
        return {Effect::Access, 1u << rt};
    }
    if ((insn & 0x3A000000) == 0x28000000) {  // LDP, STP, LDNP, STNP, LDPSW
        const bool load = opc & 1, writeback = Bits(insn, 23, 23);
        const bool pre_or_post = Bits(insn, 24, 23) == 1 || Bits(insn, 24, 23) == 3;
        const u32 rt2 = Bits(insn, 14, 10);
        if (size == 3 || (size == 1 && !vec && (!load || Bits(insn, 24, 23) == 0)) || (load && rt == rt2) ||
            (pre_or_post && !vec && rn != 31 && (rn == rt || rn == rt2))) {
            return {Effect::Unknown};
        }
        return {Effect::Access, (load && !vec ? 1u << rt | 1u << rt2 : 0) | (writeback ? base : 0)};
    }
    // LDR, STR and their byte, half, signed and vector forms (not PRFM)
    const bool valid = vec ? opc < 2 || size == 0 : size < 2 || (size == 2 && opc < 3) || opc < 2;
    const u32 loaded = !vec && opc != 0 ? 1u << rt : 0;
    if (!valid) {
        return {Effect::Unknown};
    }
    if ((insn & 0x3B000000) == 0x39000000 || (insn & 0x3B200C00) == 0x38000000) {  // unsigned offset, unscaled
        return {Effect::Access, loaded};
    }
    if ((insn & 0x3B200400) == 0x38000400) {  // post- and pre-index
        return !vec && rn == rt && rn != 31 ? Effect{Effect::Unknown} : Effect{Effect::Access, loaded | base};
    }
    if ((insn & 0x3B200C00) == 0x38200800 && Bits(insn, 14, 14)) {  // register offset
        return {Effect::Access, loaded};
    }
    return {Effect::Unknown};
}

Effect EffectOf(u32 insn) {
    const bool sf = insn >> 31;
    const u32 opc = Bits(insn, 30, 29);
    const u32 rd = 1u << Bits(insn, 4, 0);
    const Effect unknown{Effect::Unknown};
    const auto effect = [rd](bool sets) { return Effect{sets ? Effect::Sets : Effect::Keeps, rd}; };
    if ((insn & 0x0A000000) == 0x08000000) {
        return LoadStoreEffect(insn);
    }
    if (insn == 0xD503201F) {  // NOP
        return {Effect::Keeps};
    }
    switch (insn & 0x1F800000) {
    case 0x10000000:
    case 0x10800000:  // ADR, ADRP
        return effect(false);
    case 0x11000000:  // ADD / SUB (immediate)
        return effect(opc & 1);
    case 0x12000000: {  // AND / ORR / EOR / ANDS (immediate): the masks DecodeBitMasks accepts
        const u32 n = Bits(insn, 22, 22), imms = Bits(insn, 15, 10);
        const u32 len_bits = n << 6 | (~imms & 0x3F);
        if ((n && !sf) || len_bits < 2) {
            return unknown;
        }
        const u32 levels = (1u << (31 - static_cast<u32>(__builtin_clz(len_bits)))) - 1;
        return (imms & levels) == levels ? unknown : effect(opc == 3);
    }
    case 0x12800000:  // MOVN / MOVZ / MOVK
        return opc == 1 || (!sf && Bits(insn, 22, 22)) ? unknown : effect(false);
    case 0x13000000:  // SBFM / BFM / UBFM
        return opc == 3 || Bits(insn, 22, 22) != u32(sf) || (!sf && (insn & 0x00208000)) ? unknown : effect(false);
    default:
        break;
    }
    if ((insn & 0x1F000000) == 0x0A000000) {  // AND ... BICS (shifted register)
        return !sf && Bits(insn, 15, 15) ? unknown : effect(opc == 3);
    }
    if ((insn & 0x1F200000) == 0x0B000000) {  // ADD / SUB (shifted register)
        return Bits(insn, 23, 22) == 3 || (!sf && Bits(insn, 15, 15)) ? unknown : effect(opc & 1);
    }
    if ((insn & 0x1FE00000) == 0x0B200000) {  // ADD / SUB (extended register)
        return Bits(insn, 12, 10) > 4 ? unknown : effect(opc & 1);
    }
    if ((insn & 0x7FE0F000) == 0x1AC02000 || (insn & 0x7FE0F800) == 0x1AC00800) {  // LSLV ... RORV, UDIV, SDIV
        return effect(false);
    }
    if ((insn & 0x7FFFF000) == 0x5AC00000 && (sf || Bits(insn, 11, 10) != 3)) {  // RBIT, REV16, REV
        return effect(false);
    }
    if ((insn & 0x7FFFF800) == 0x5AC01000) {  // CLZ, CLS
        return effect(false);
    }
    if ((insn & 0x7FE00000) == 0x1B000000 || (insn & 0xFF600000) == 0x9B200000 || (insn & 0xFF60FC00) == 0x9B407C00) {
        return effect(false);  // MADD, MSUB; SMADDL ... UMSUBL; SMULH, UMULH
    }
    return unknown;
}

s64 SignedOffset(u32 insn, unsigned hi, unsigned lo) {
    const unsigned width = hi - lo + 1;
    return (static_cast<s64>(static_cast<u64>(Bits(insn, hi, lo)) << (64 - width)) >> (64 - width)) * 4;
}

struct Lookahead {
    A64::UserCallbacks* cb;
    u64 start;    ///< the block's start
    u64 stop_pc;  ///< its block is not translated from its code
    u64 read_begin = ~u64(0), read_end = 0;
    int budget = 0;

    /// What the code at pc needs of the NZCV it is entered with. keep: the guest registers the recipe reads (0: there is
    /// no recipe); accessed: a memory access was passed already, with those registers as they were.
    NzcvNeed Need(u64 pc, u32 keep, bool accessed = false, int branches = 2) {
        for (;; pc += 4) {
            if (budget-- <= 0 || pc + kNzcvLookaheadReach <= start || pc >= start + kNzcvLookaheadReach || pc == stop_pc) {
                return NzcvNeed::Word;
            }
            const auto insn = cb->MemoryReadCode(pc);
            if (!insn) {
                return NzcvNeed::Word;
            }
            read_begin = std::min(read_begin, pc);
            read_end = std::max(read_end, pc + 4);
            if ((*insn & 0xFC000000) == 0x14000000) {  // B
                return branches > 0 ? Need(pc + SignedOffset(*insn, 25, 0), keep, accessed, branches - 1) : NzcvNeed::Word;
            }
            if ((*insn & 0x7C000000) == 0x34000000) {  // CBZ, CBNZ, TBZ, TBNZ
                const s64 offset = Bits(*insn, 25, 25) ? SignedOffset(*insn, 18, 5) : SignedOffset(*insn, 23, 5);
                const NzcvNeed next = branches > 0 ? Need(pc + 4, keep, accessed, branches - 1) : NzcvNeed::Word;
                return next == NzcvNeed::Word ? next : std::min(next, Need(pc + offset, keep, accessed, branches - 1));
            }
            const Effect e = EffectOf(*insn);
            switch (e.kind) {
            case Effect::Keeps:
                break;
            case Effect::Sets:
                return accessed ? NzcvNeed::Recipe : NzcvNeed::Nothing;
            case Effect::Access:
                if (!keep) {
                    return NzcvNeed::Word;
                }
                accessed = true;
                break;
            case Effect::Unknown:
                return NzcvNeed::Word;
            }
            if (e.written & keep) {
                keep = 0;  // the registers are gone: a later access could not get the flags from them
            }
        }
    }
};

// The guest registers that hold a value, by the block's IR
class RegisterValues {
public:
    void Update(const IR::Inst& inst) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::A64GetX:
            x[Reg(inst)] = IR::Value{const_cast<IR::Inst*>(&inst)};
            break;
        case IR::Opcode::A64GetW:
            w[Reg(inst)] = IR::Value{const_cast<IR::Inst*>(&inst)};
            break;
        case IR::Opcode::A64SetX:
            x[Reg(inst)] = inst.GetArg(1);
            w[Reg(inst)] = {};
            break;
        case IR::Opcode::A64SetW:
            w[Reg(inst)] = inst.GetArg(1);
            x[Reg(inst)] = {};
            break;
        default:
            break;
        }
    }
    /// One bit per register that holds v (in its low 32 bits, for a U32)
    u32 Holding(const IR::Value& v) const {
        if (v.IsEmpty() || v.IsImmediate()) {
            return 0;
        }
        const IR::Inst* const inst = v.GetInst();
        const auto is = [](const IR::Value& a, const IR::Inst* b) { return !a.IsEmpty() && !a.IsImmediate() && a.GetInst() == b; };
        const bool word_of = inst->GetOpcode() == IR::Opcode::LeastSignificantWord && !inst->GetArg(0).IsImmediate();
        u32 mask = 0;
        for (size_t i = 0; i < x.size(); i++) {
            if (is(x[i], inst) || is(w[i], inst) || (word_of && is(x[i], inst->GetArg(0).GetInst()))) {
                mask |= 1u << i;
            }
        }
        return mask;
    }

private:
    static size_t Reg(const IR::Inst& inst) { return A64::RegNumber(inst.GetArg(0).GetA64RegRef()); }
    std::array<IR::Value, 31> x{}, w{};
};

// The recipes for the NZCV of `op`, and the registers that can serve them at every point where the flags can be seen
struct Recipes {
    const IR::Inst* op = nullptr;
    u32 result = ~0u, a = ~0u, b = ~0u;

    /// For an A64SetNZCV (op stays null when there is no recipe for its kind of value)
    explicit Recipes(const IR::Inst& set) {
        if (set.GetArg(0).IsImmediate()) {
            return;
        }
        const IR::Inst* const nzcv = set.GetArg(0).GetInst();
        if (nzcv->GetOpcode() != IR::Opcode::GetNZCVFromOp || nzcv->GetArg(0).IsImmediate()) {
            return;
        }
        switch (nzcv->GetArg(0).GetInst()->GetOpcode()) {
        case IR::Opcode::Sub32:
        case IR::Opcode::Sub64:
        case IR::Opcode::Add32:
        case IR::Opcode::Add64:
        case IR::Opcode::And32:
        case IR::Opcode::And64:
            op = nzcv->GetArg(0).GetInst();
            break;
        default:
            break;
        }
    }

    void SeenWith(const RegisterValues& regs) {
        if (!op) {
            return;
        }
        result &= regs.Holding(IR::Value{const_cast<IR::Inst*>(op)});
        a &= regs.Holding(op->GetArg(0));
        b &= regs.Holding(op->GetArg(1));
    }

    NzcvRecipe Best() const {
        if (!op) {
            return {};
        }
        const IR::Opcode o = op->GetOpcode();
        const bool is_64 = o == IR::Opcode::Sub64 || o == IR::Opcode::Add64 || o == IR::Opcode::And64;
        const bool is_and = o == IR::Opcode::And32 || o == IR::Opcode::And64;
        const bool is_sub = o == IR::Opcode::Sub32 || o == IR::Opcode::Sub64;
        const auto first = [](u32 mask) { return static_cast<u32>(__builtin_ctz(mask)); };
        const auto imm = [](const IR::Value& v) { return v.IsImmediate() && v.GetImmediateAsU64() <= NzcvRecipe::max_immediate; };
        if (!is_and && !(op->GetArg(2).IsImmediate() && op->GetArg(2).GetU1() == is_sub)) {
            return {};
        }
        const auto kind = is_and ? NzcvRecipe::And : is_sub ? NzcvRecipe::Sub : NzcvRecipe::Add;
        if (is_and && result) {
            return {kind, is_64, false, first(result), first(result)};
        }
        if (a && imm(op->GetArg(1))) {
            return {kind, is_64, true, first(a), static_cast<u32>(op->GetArg(1).GetImmediateAsU64())};
        }
        if (a && b) {
            return {kind, is_64, false, first(a), first(b)};
        }
        if (is_sub && result && imm(op->GetArg(1))) {
            return {NzcvRecipe::SubFromResult, is_64, true, first(result), static_cast<u32>(op->GetArg(1).GetImmediateAsU64())};
        }
        return {};
    }
};

}  // Anonymous namespace

// x86Sim: most compares are the last thing before a branch, and often the code branched to compares again soon: no
// instruction reads the first one's NZCV after the branch, and the backend does not have to store it (a lahf, a setcc
// and a move). This looks at the code of the successors, near the block's start only, on which the block's translation
// depends from then on (IR::Block::LookaheadBegin / End). What is left to look after is a guest memory access before the
// next compare: when it faults, the guest's signal handler gets the flags. They are found then from a recipe: the
// compare is done again on the guest registers that still hold its operands, and the block only has to say which.
void A64NzcvExitPass(IR::Block& block, A64::UserCallbacks* cb, u64 stop_pc) {
    const A64::LocationDescriptor start{block.Location()};
    if (start.SingleStepping()) {
        return;
    }
    // Each NZCV write with a memory access before the next one, and the block's last
    const IR::Inst* set = nullptr;
    std::optional<Recipes> recipes;
    RegisterValues regs;
    bool accessed = false;
    for (const auto& inst : block) {
        if (inst.WritesToCPSR()) {
            if (recipes && accessed) {
                if (const NzcvRecipe recipe = recipes->Best()) {
                    block.AddNzcvRecipe(*set, recipe);
                }
            }
            set = &inst;
            recipes.reset();
            if (inst.GetOpcode() == IR::Opcode::A64SetNZCV) {
                recipes.emplace(inst);
            }
            accessed = false;
        } else if (recipes && inst.IsMemoryReadOrWrite()) {
            recipes->SeenWith(regs);
            accessed = true;
        }
        regs.Update(inst);
    }
    if (!recipes) {
        return;  // NZCV not set, or not by a plain write
    }
    recipes->SeenWith(regs);
    const NzcvRecipe recipe = recipes->Best();
    if (accessed && !recipe) {
        return;
    }
    if (recipe) {
        block.AddNzcvRecipe(*set, recipe);
    }

    Lookahead look{cb, start.PC(), stop_pc};
    const auto mark = [&](IR::Terminal& t) {
        if (auto* link = boost::get<IR::Term::LinkBlock>(&t)) {
            look.budget = 24;
            link->nzcv_need = look.Need(A64::LocationDescriptor{link->next}.PC(), recipe.RegisterMask(), accessed);
        }
    };
    IR::Terminal terminal = block.GetTerminal();
    if (auto* branch = boost::get<IR::Term::If>(&terminal)) {
        mark(branch->then_);
        mark(branch->else_);
    } else if (auto* check = boost::get<IR::Term::CheckBit>(&terminal)) {
        mark(check->then_);
        mark(check->else_);
    } else {
        mark(terminal);
    }
    block.ReplaceTerminal(std::move(terminal));
    block.SetLookahead(look.read_begin, look.read_end);
}

}  // namespace Dynarmic::Optimization
