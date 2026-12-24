/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/iterator/reverse.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

// x86Sim: 64-bit views of vector registers. The frontend reads and writes them with VectorZeroUpper (GetD), and with a
// trip through a general-purpose register (VectorGetElement64 + ZeroExtendLongToQuad: a scalar, a "2" instruction's upper
// half). Most users look at the lower half only, so nothing has to be cleared for them, and what has to be moved moves
// inside the vector registers.
namespace Dynarmic::Optimization {

using Op = IR::Opcode;

namespace {

// Whether the lower half of inst's result depends only on the lower halves of its operands, and the upper on the upper
bool IsLanewise(Op op) {
    switch (op) {
#define SIZES(name)       \
    case Op::name##8:     \
    case Op::name##16:    \
    case Op::name##32:    \
    case Op::name##64
        SIZES(VectorAbs):
        SIZES(VectorAdd):
        SIZES(VectorSub):
        SIZES(VectorEqual):
        SIZES(VectorGreaterS):
        SIZES(VectorMultiply):
        SIZES(VectorLogicalShiftLeft):
        SIZES(VectorLogicalShiftRight):
        SIZES(VectorArithmeticShiftRight):
        SIZES(VectorMaxS):
        SIZES(VectorMaxU):
        SIZES(VectorMinS):
        SIZES(VectorMinU):
#undef SIZES
    case Op::VectorAnd:
    case Op::VectorAndNot:
    case Op::VectorEor:
    case Op::VectorNot:
    case Op::VectorOr:
    case Op::VectorPopulationCount:
        return true;
    default:
        return false;
    }
}

bool ReadsUpperHalf(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case Op::A64SetD:
    case Op::VectorZeroUpper:
    case Op::VectorSignExtend8:
    case Op::VectorSignExtend16:
    case Op::VectorSignExtend32:
    case Op::VectorSignExtend64:
    case Op::VectorZeroExtend8:
    case Op::VectorZeroExtend16:
    case Op::VectorZeroExtend32:
    case Op::VectorZeroExtend64:
    case Op::VectorBroadcastLower8:
    case Op::VectorBroadcastLower16:
    case Op::VectorBroadcastLower32:
    case Op::VectorBroadcast8:
    case Op::VectorBroadcast16:
    case Op::VectorBroadcast32:
    case Op::VectorBroadcast64:
    case Op::VectorInterleaveLower8:
    case Op::VectorInterleaveLower16:
    case Op::VectorInterleaveLower32:
    case Op::VectorInterleaveLower64:
        return false;
    case Op::VectorGetElement8:
    case Op::VectorBroadcastElementLower8:
    case Op::VectorBroadcastElement8:
        return inst.GetArg(1).GetU8() >= 8;
    case Op::VectorGetElement16:
    case Op::VectorBroadcastElementLower16:
    case Op::VectorBroadcastElement16:
        return inst.GetArg(1).GetU8() >= 4;
    case Op::VectorGetElement32:
    case Op::VectorBroadcastElementLower32:
    case Op::VectorBroadcastElement32:
        return inst.GetArg(1).GetU8() >= 2;
    case Op::VectorGetElement64:
    case Op::VectorBroadcastElement64:
        return inst.GetArg(1).GetU8() >= 1;
    default:
        return !IsLanewise(inst.GetOpcode()) || inst.HasBackendFlag(IR::Inst::kUpperHalfRead);
    }
}

// Whether a scalar operand is read in a vector register (EmitX64 of floating-point operations, and a register write that
// takes either)
bool ReadsInXmm(const IR::Inst& inst) {
    switch (inst.GetOpcode()) {
    case Op::FPAbs32:
    case Op::FPAbs64:
    case Op::FPAdd32:
    case Op::FPAdd64:
    case Op::FPCompare32:
    case Op::FPCompare64:
    case Op::FPDiv32:
    case Op::FPDiv64:
    case Op::FPMax32:
    case Op::FPMax64:
    case Op::FPMaxNumeric32:
    case Op::FPMaxNumeric64:
    case Op::FPMin32:
    case Op::FPMin64:
    case Op::FPMinNumeric32:
    case Op::FPMinNumeric64:
    case Op::FPMul32:
    case Op::FPMul64:
    case Op::FPMulAdd32:
    case Op::FPMulAdd64:
    case Op::FPMulSub32:
    case Op::FPMulSub64:
    case Op::FPNeg32:
    case Op::FPNeg64:
    case Op::FPSqrt32:
    case Op::FPSqrt64:
    case Op::FPSub32:
    case Op::FPSub64:
    case Op::FPSingleToDouble:
    case Op::FPDoubleToSingle:
    case Op::FPDoubleToFixedS32:
    case Op::FPDoubleToFixedS64:
    case Op::FPSingleToFixedS32:
    case Op::FPSingleToFixedS64:
    case Op::ZeroExtendLongToQuad:
    case Op::A64SetX:
    case Op::A64WriteMemory32:
    case Op::A64WriteMemory64:
        return true;
    default:
        return false;
    }
}

IR::Inst* InstOf(const IR::Value& v) {
    return v.IsImmediate() ? nullptr : v.GetInstRecursive();
}

}  // namespace

void A64VectorHalvesPass(IR::Block& block) {
    bool any = false;
    for (auto& inst : block) {
        const Op op = inst.GetOpcode();
        if (op == Op::ZeroExtendLongToQuad) {  // of an element of a vector
            IR::Inst* const element = InstOf(inst.GetArg(0));
            if (element && element->GetOpcode() == Op::VectorGetElement64) {
                const bool upper = element->GetArg(1).GetU8() != 0;
                const IR::Value vector = element->GetArg(0);
                const auto result = block.PrependNewInst(IR::Block::iterator{inst}, upper ? Op::VectorUpperToLower : Op::VectorZeroUpper, {vector});
                inst.ReplaceUsesWith(IR::Value{&*result});
            }
        } else if (op == Op::VectorSetElement64 && inst.GetArg(1).GetU8() == 1) {
            IR::Inst* const element = InstOf(inst.GetArg(2));
            if (element && element->GetOpcode() == Op::VectorGetElement64 && element->GetArg(1).GetU8() == 0) {
                const auto result = block.PrependNewInst(IR::Block::iterator{inst}, Op::VectorInterleaveLower64, {inst.GetArg(0), element->GetArg(0)});
                inst.ReplaceUsesWith(IR::Value{&*result});
            }
        }
        any |= op == Op::VectorZeroUpper || op == Op::VectorGetElement64 || op == Op::VectorGetElement32;
    }
    if (!any) {
        return;
    }
    for (auto& inst : mcl::iterator::reverse(block)) {
        if (!inst.HasUses() && !inst.MayHaveSideEffects()) {
            inst.Invalidate();
            continue;
        }
        if (inst.GetOpcode() == Op::Identity) {
            continue;  // (its users' operand is what it stands for)
        }
        const bool upper = ReadsUpperHalf(inst), xmm = ReadsInXmm(inst);
        if (upper || !xmm) {
            for (size_t i = 0; i < inst.NumArgs(); i++) {
                if (const IR::Inst* const arg = InstOf(inst.GetArg(i))) {
                    if (upper) {
                        arg->SetBackendFlag(IR::Inst::kUpperHalfRead);
                    }
                    if (!xmm) {
                        arg->SetBackendFlag(IR::Inst::kReadInGpr);
                    }
                }
            }
        }
        if (inst.GetOpcode() == Op::VectorZeroUpper && !inst.HasBackendFlag(IR::Inst::kUpperHalfRead)) {
            const IR::Value vector = inst.GetArg(0);
            inst.ReplaceUsesWith(vector);
        }
    }
}

}  // namespace Dynarmic::Optimization
