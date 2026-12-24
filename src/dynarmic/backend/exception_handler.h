/* This file is part of the dynarmic project.
 * Copyright (c) 2020 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <functional>
#include <memory>
#include <optional>

#include <mcl/macro/architecture.hpp>
#include <mcl/stdint.hpp>

#if defined(MCL_ARCHITECTURE_X86_64)
namespace Dynarmic::Backend::X64 {
class BlockOfCode;
}  // namespace Dynarmic::Backend::X64
#elif defined(MCL_ARCHITECTURE_ARM64)
namespace oaknut {
class CodeBlock;
}  // namespace oaknut
#elif defined(MCL_ARCHITECTURE_RISCV)
namespace Dynarmic::Backend::RV64 {
class CodeBlock;
}  // namespace Dynarmic::Backend::RV64
#else
#    error "Invalid architecture"
#endif

namespace Dynarmic::Backend {

#if defined(MCL_ARCHITECTURE_X86_64)
struct FakeCall {
    u64 call_rip;
    u64 ret_rip;
    // x86Sim: a folded [base + index * scale + disp] access, whose fallback reads the address from addr_reg (Xbyak
    // indices; -1: none): that register gets the address for the call, its value is pushed below ret_rip and the call
    // returns to restore_rip, which pops it and returns to ret_rip. No other register changes.
    int addr_reg = -1;
    int base = -1;
    int index = -1;
    int scale = 0;
    s64 disp = 0;
    u64 restore_rip = 0;
    // x86Sim: what is left to do after the fallback: it (or the above) returns to finish_rip, which returns to ret_rip.
    // saved_reg: a register the call uses for a value, whose own value is pushed below ret_rip and popped by finish_rip.
    // Before the call it gets the low 64 bits of xmm register saved_from_xmm (-1: nothing). Without one, finish_rip has
    // to return with ret 8
    u64 finish_rip = 0;
    int saved_reg = -1;
    int saved_from_xmm = -1;
    // x86Sim: guest registers to store first: {guest, host register} bytes, guest register 0 being at r15 + state_reg0
    const u8* state_stores = nullptr;
    size_t state_store_count = 0;
    s64 state_reg0 = 0;
};
#elif defined(MCL_ARCHITECTURE_ARM64)
struct FakeCall {
    u64 call_pc;
};
#elif defined(MCL_ARCHITECTURE_RISCV)
struct FakeCall {
};
#else
#    error "Invalid architecture"
#endif

class ExceptionHandler final {
public:
    ExceptionHandler();
    ~ExceptionHandler();

#if defined(MCL_ARCHITECTURE_X86_64)
    void Register(X64::BlockOfCode& code);
#elif defined(MCL_ARCHITECTURE_ARM64)
    void Register(oaknut::CodeBlock& mem, std::size_t mem_size);
#elif defined(MCL_ARCHITECTURE_RISCV)
    void Register(RV64::CodeBlock& mem, std::size_t mem_size);
#else
#    error "Invalid architecture"
#endif

    bool SupportsFastmem() const noexcept;
    void SetFastmemCallback(std::function<FakeCall(u64)> cb);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/// x86Sim: true if host_pc lies in a registered JIT code block (POSIX only; async-signal-safe).
bool IsJitCodeAddress(u64 host_pc);

}  // namespace Dynarmic::Backend
