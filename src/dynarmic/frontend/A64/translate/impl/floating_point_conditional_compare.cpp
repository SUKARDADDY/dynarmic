/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/impl/impl.h"

namespace Dynarmic::A64 {
namespace {
bool FPCompare(TranslatorVisitor& v, Imm<2> type, Vec Vm, Cond cond, Vec Vn, Imm<4> nzcv, bool exc_on_qnan) {
    const auto datasize = FPGetDataSize(type);
    if (!datasize) {
        return v.UnallocatedEncoding();
    }
    const u32 flags = nzcv.ZeroExtend<u32>() << 28;

    // x86Sim: FEAT_FP16 compares in binary32 (exact)
    const IR::U32U64 operand1 = *datasize == 16 ? IR::U32U64(FP16ToSingle(v, Vn)) : IR::U32U64(v.V_scalar(*datasize, Vn));
    const IR::U32U64 operand2 = *datasize == 16 ? IR::U32U64(FP16ToSingle(v, Vm)) : IR::U32U64(v.V_scalar(*datasize, Vm));

    const IR::NZCV then_flags = v.ir.FPCompare(operand1, operand2, exc_on_qnan);
    v.ir.SetNZCVIf(cond, then_flags, flags);
    return true;
}
}  // Anonymous namespace

bool TranslatorVisitor::FCCMP_float(Imm<2> type, Vec Vm, Cond cond, Vec Vn, Imm<4> nzcv) {
    return FPCompare(*this, type, Vm, cond, Vn, nzcv, false);
}

bool TranslatorVisitor::FCCMPE_float(Imm<2> type, Vec Vm, Cond cond, Vec Vn, Imm<4> nzcv) {
    return FPCompare(*this, type, Vm, cond, Vn, nzcv, true);
}

}  // namespace Dynarmic::A64
