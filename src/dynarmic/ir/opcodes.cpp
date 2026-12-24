/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/ir/opcodes.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <initializer_list>

#include <mcl/assert.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/ir/type.h"

namespace Dynarmic::IR {

// Opcode information

namespace OpcodeInfo {

// x86Sim: made by the compiler, without pointers: with a vector per opcode every process built 53 KB of it at its start
struct Meta {
    Type type;
    u32 num_args;
    std::array<Type, 6> arg_types;
};

consteval Meta MakeMeta(Type type, std::initializer_list<Type> arg_types) {
    Meta meta{type, static_cast<u32>(arg_types.size()), {}};
    std::copy(arg_types.begin(), arg_types.end(), meta.arg_types.begin());
    return meta;
}

constexpr Type Void = Type::Void;
constexpr Type A32Reg = Type::A32Reg;
constexpr Type A32ExtReg = Type::A32ExtReg;
constexpr Type A64Reg = Type::A64Reg;
constexpr Type A64Vec = Type::A64Vec;
constexpr Type Opaque = Type::Opaque;
constexpr Type U1 = Type::U1;
constexpr Type U8 = Type::U8;
constexpr Type U16 = Type::U16;
constexpr Type U32 = Type::U32;
constexpr Type U64 = Type::U64;
constexpr Type U128 = Type::U128;
constexpr Type CoprocInfo = Type::CoprocInfo;
constexpr Type NZCV = Type::NZCVFlags;
constexpr Type Cond = Type::Cond;
constexpr Type Table = Type::Table;
constexpr Type AccType = Type::AccType;

static constexpr std::array opcode_info{
#define OPCODE(name, type, ...) MakeMeta(type, {__VA_ARGS__}),
#define A32OPC(name, type, ...) MakeMeta(type, {__VA_ARGS__}),
#define A64OPC(name, type, ...) MakeMeta(type, {__VA_ARGS__}),
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
};

// The names, one behind the other
static constexpr char names[] =
#define OPCODE(name, type, ...) #name "\0"
#define A32OPC(name, type, ...) #name "\0"
#define A64OPC(name, type, ...) #name "\0"
#include "./opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
    ;

}  // namespace OpcodeInfo

Type GetTypeOf(Opcode op) {
    return OpcodeInfo::opcode_info.at(static_cast<size_t>(op)).type;
}

// x86Sim: a flat byte table (Inst::NumArgs runs for every argument loop while translating)
static constexpr auto num_args_of = [] {
    std::array<u8, OpcodeInfo::opcode_info.size()> n{};
    for (size_t i = 0; i < n.size(); i++)
        n[i] = static_cast<u8>(OpcodeInfo::opcode_info[i].num_args);
    return n;
}();

size_t GetNumArgsOf(Opcode op) {
    return num_args_of[static_cast<size_t>(op)];
}

Type GetArgTypeOf(Opcode op, size_t arg_index) {
    const auto& info = OpcodeInfo::opcode_info.at(static_cast<size_t>(op));
    ASSERT(arg_index < info.num_args);
    return info.arg_types[arg_index];
}

std::string GetNameOf(Opcode op) {
    const char* name = OpcodeInfo::names;
    for (size_t i = 0; i < static_cast<size_t>(op) && *name; i++) {
        name += std::strlen(name) + 1;
    }
    return name;
}

}  // namespace Dynarmic::IR
