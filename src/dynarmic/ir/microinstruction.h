/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/container/intrusive_list.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/ir/value.h"

namespace Dynarmic::IR {

enum class Opcode;
enum class Type;

constexpr size_t max_arg_count = 4;

/**
 * A representation of a microinstruction. A single ARM/Thumb instruction may be
 * converted into zero or more microinstructions.
 */
class Inst final : public mcl::intrusive_list_node<Inst> {
public:
    explicit Inst(Opcode op)
            : op(op) {}

    /// Determines whether or not this instruction performs an arithmetic shift.
    bool IsArithmeticShift() const;
    /// Determines whether or not this instruction performs a logical shift.
    bool IsLogicalShift() const;
    /// Determines whether or not this instruction performs a circular shift.
    bool IsCircularShift() const;
    /// Determines whether or not this instruction performs any kind of shift.
    bool IsShift() const;

    /// Determines whether or not this instruction is a form of barrier.
    bool IsBarrier() const;

    /// Determines whether or not this instruction performs a shared memory read.
    bool IsSharedMemoryRead() const;
    /// Determines whether or not this instruction performs a shared memory write.
    bool IsSharedMemoryWrite() const;
    /// Determines whether or not this instruction performs a shared memory read or write.
    bool IsSharedMemoryReadOrWrite() const;
    /// Determines whether or not this instruction performs an atomic memory read.
    bool IsExclusiveMemoryRead() const;
    /// Determines whether or not this instruction performs an atomic memory write.
    bool IsExclusiveMemoryWrite() const;

    /// Determines whether or not this instruction performs any kind of memory read.
    bool IsMemoryRead() const;
    /// Determines whether or not this instruction performs any kind of memory write.
    bool IsMemoryWrite() const;
    /// Determines whether or not this instruction performs any kind of memory access.
    bool IsMemoryReadOrWrite() const;

    /// Determines whether or not this instruction reads from the CPSR.
    bool ReadsFromCPSR() const;
    /// Determines whether or not this instruction writes to the CPSR.
    bool WritesToCPSR() const;

    /// Determines whether or not this instruction writes to a system register.
    bool WritesToSystemRegister() const;

    /// Determines whether or not this instruction reads from a core register.
    bool ReadsFromCoreRegister() const;
    /// Determines whether or not this instruction writes to a core register.
    bool WritesToCoreRegister() const;

    /// Determines whether or not this instruction reads from the FPCR.
    bool ReadsFromFPCR() const;
    /// Determines whether or not this instruction writes to the FPCR.
    bool WritesToFPCR() const;

    /// Determines whether or not this instruction reads from the FPSR.
    bool ReadsFromFPSR() const;
    /// Determines whether or not this instruction writes to the FPSR.
    bool WritesToFPSR() const;

    /// Determines whether or not this instruction reads from the FPSR cumulative exception bits.
    bool ReadsFromFPSRCumulativeExceptionBits() const;
    /// Determines whether or not this instruction writes to the FPSR cumulative exception bits.
    bool WritesToFPSRCumulativeExceptionBits() const;
    /// Determines whether or not this instruction both reads from and writes to the FPSR cumulative exception bits.
    bool ReadsFromAndWritesToFPSRCumulativeExceptionBits() const;

    /// Determines whether or not this instruction reads from the FPSR cumulative saturation bit.
    bool ReadsFromFPSRCumulativeSaturationBit() const;
    /// Determines whether or not this instruction writes to the FPSR cumulative saturation bit.
    bool WritesToFPSRCumulativeSaturationBit() const;

    /// Determines whether or not this instruction alters memory-exclusivity.
    bool AltersExclusiveState() const;

    /// Determines whether or not this instruction accesses a coprocessor.
    bool IsCoprocessorInstruction() const;

    /// Determines whether or not this instruction causes a CPU exception.
    bool CausesCPUException() const;

    /// Determines whether or not this instruction is a SetCheckBit operation.
    bool IsSetCheckBitOperation() const;

    /// Determines whether or not this instruction may have side-effects.
    bool MayHaveSideEffects() const;

    /// Determines whether or not this instruction is a pseduo-instruction.
    /// Pseudo-instructions depend on their parent instructions for their semantics.
    bool IsAPseudoOperation() const;

    /// Determines whether or not this instruction supports the GetNZCVFromOp pseudo-operation.
    bool MayGetNZCVFromOp() const;

    /// Determines if all arguments of this instruction are immediates.
    bool AreAllArgsImmediates() const;

    size_t UseCount() const { return use_count; }
    bool HasUses() const { return use_count > 0; }

    /// Determines if there is a pseudo-operation associated with this instruction.
    bool HasAssociatedPseudoOperation() const;
    /// Gets a pseudo-operation associated with this instruction.
    Inst* GetAssociatedPseudoOperation(Opcode opcode);

    /// Get the microop this microinstruction represents.
    Opcode GetOpcode() const { return op; }
    /// Get the type this instruction returns.
    Type GetType() const;
    /// Get the number of arguments this instruction has.
    size_t NumArgs() const;

    Value GetArg(size_t index) const;
    void SetArg(size_t index, Value value);

    void Invalidate();
    void ClearArgs();

    void ReplaceUsesWith(Value replacement);

    // IR name (i.e. instruction number in block). This is set in the naming pass. Treat 0 as an invalid name.
    // This is used for debugging and fastmem instruction identification.
    void SetName(unsigned value) { name = value; }
    unsigned GetName() const { return name; }

    // x86Sim: where the x64 register allocator last found this value (an index into its locations, 0xff: none). Only a
    // hint: RegAlloc::ValueLocation checks that the location holds the value before it trusts it.
    std::uint8_t GetLocationHint() const { return location_hint; }
    void SetLocationHint(std::uint8_t hint) const { location_hint = hint; }
    // x86Sim: what the x64 backend decided about this value before it emits the block (A64EmitX64::PlanValues)
    enum BackendFlag : std::uint8_t {
        kUpperBitsUnknown = 1,  // a U32 value that shares a register whose bits 32-63 are not zero
        kLowPartInPlace = 2,    // LeastSignificantByte / Half / Word: its users read the low part of the source's register
        kExtendedByUser = 4,    // ... and one of them zero-extends it
        kOnState = 8,           // A64SetX / SetSP: its value is an operation on the register, done in the guest state. Sub64:
                                // it is that operation (SUBS), argument 0 is the number of the register
        kUpperHalfRead = 16,    // a vector: somebody looks at bits 64-127 (A64VectorHalvesPass, which also sets the next)
        kReadInGpr = 32,        // a scalar: somebody reads it in a general-purpose register
        kStoreLate = 64,        // A64SetX / SetW: replaced later in the block, only a fault before that sees it (PlanLateStores)
    };
    bool HasBackendFlag(BackendFlag f) const { return backend_flags & f; }
    void SetBackendFlag(BackendFlag f) const { backend_flags |= f; }
    void ClearBackendFlag(BackendFlag f) const { backend_flags &= static_cast<std::uint8_t>(~f); }
    // the host register (HostLoc) of the pinned guest register this value is about to be written to, 0xff: none
    std::uint8_t GetPinHint() const { return pin_hint; }
    void SetPinHint(std::uint8_t loc) const { pin_hint = loc; }
    // Add32 / Add64: argument 1 is shifted left by this many bits (0-3) by the LEA
    std::uint8_t GetIndexShift() const { return index_shift; }
    void SetIndexShift(std::uint8_t shift) { index_shift = shift; }
    // A64ReadMemory8-64 (the same byte): what the only user would do to the value is part of the load, and the user does
    // nothing then (A64EmitX64::PlanLoads)
    enum class LoadAs : std::uint8_t {
        Zext,    // (as any load)
        Sext32,  // SignExtendByteToWord / HalfToWord
        Sext64,  // SignExtendByteToLong / HalfToLong / WordToLong
        Xmm,     // ZeroExtendLongToQuad (of ZeroExtendWordToLong)
    };
    LoadAs GetLoadAs() const { return IsSharedMemoryRead() ? static_cast<LoadAs>(index_shift) : LoadAs::Zext; }
    void SetLoadAs(LoadAs as) { index_shift = static_cast<std::uint8_t>(as); }

private:
    void Use(const Value& value);
    void UndoUse(const Value& value);

    Opcode op;
    unsigned use_count = 0;
    unsigned name = 0;
    mutable std::uint8_t location_hint = 0xff;  // in the padding before args
    mutable std::uint8_t backend_flags = 0;
    mutable std::uint8_t pin_hint = 0xff;
    std::uint8_t index_shift = 0;
    std::array<Value, max_arg_count> args;

    // Linked list of pseudooperations associated with this instruction.
    Inst* next_pseudoop = nullptr;
};

}  // namespace Dynarmic::IR
