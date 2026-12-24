/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>

namespace Dynarmic::Backend::X64 {

struct JitStateInfo {
    template<typename JitStateType>
    JitStateInfo(const JitStateType&, size_t bias = 0)  // x86Sim Perf 20: offsets from r15 = state + bias
            : r15_bias(bias)
            , nzcv_sub_form(JitStateType::kNzcvSubForm)
            , offsetof_guest_MXCSR(offsetof(JitStateType, guest_MXCSR) - bias)
            , offsetof_asimd_MXCSR(offsetof(JitStateType, asimd_MXCSR) - bias)
            , offsetof_rsb_ptr(offsetof(JitStateType, rsb_ptr) - bias)
            , rsb_ptr_mask(RingMask<JitStateType>())
            , offsetof_rsb_location_descriptors(RingDescriptors<JitStateType>() - bias)
            , offsetof_rsb_codeptrs(offsetof(JitStateType, rsb_codeptrs) - bias)
            , offsetof_cpsr_nzcv(offsetof(JitStateType, cpsr_nzcv) - bias)
            , offsetof_fpsr_exc(offsetof(JitStateType, fpsr_exc) - bias)
            , offsetof_fpsr_qc(offsetof(JitStateType, fpsr_qc) - bias)
            , offsetof_halt_reason(offsetof(JitStateType, halt_reason) - bias) {}

    // x86Sim: only A32 has the return stack ring (A64: A64JitState::rsb_codeptrs)
    template<typename T>
    static constexpr size_t RingMask() {
        if constexpr (requires { T::RSBPtrMask; }) return T::RSBPtrMask;
        else return 0;
    }
    template<typename T>
    static constexpr size_t RingDescriptors() {
        if constexpr (requires { &T::rsb_location_descriptors; }) return offsetof(T, rsb_location_descriptors);
        else return 0;
    }

    const size_t r15_bias;
    const bool nzcv_sub_form;  // x86Sim: cpsr_nzcv and NZCV values are in the sub form (nzcv_util.h)
    const size_t offsetof_guest_MXCSR;
    const size_t offsetof_asimd_MXCSR;
    const size_t offsetof_rsb_ptr;
    const size_t rsb_ptr_mask;
    const size_t offsetof_rsb_location_descriptors;
    const size_t offsetof_rsb_codeptrs;
    const size_t offsetof_cpsr_nzcv;
    const size_t offsetof_fpsr_exc;
    const size_t offsetof_fpsr_qc;
    const size_t offsetof_halt_reason;
};

}  // namespace Dynarmic::Backend::X64
