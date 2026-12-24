/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <optional>
#include <string_view>
#include <utility>

#include <mcl/assert.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/frontend/decoder/decoder_detail.h"

namespace Dynarmic::A64 {

namespace detail {
inline constexpr size_t ToFastLookupIndex(u32 instruction) {
    return ((instruction >> 10) & 0x00F) | ((instruction >> 18) & 0xFF0);
}

struct Encoding {
    std::string_view name;
    std::string_view bits;
};
inline constexpr Encoding encodings[] = {
#define INST(fn, name, bitstring) {name, bitstring},
#include "./a64.inc"
#undef INST
};
inline constexpr size_t instructions = std::size(encodings);

struct Order {
    std::array<u32, instructions> mask{}, expected{};
    std::array<u16, instructions> by_rank{};  // the instructions of a64.inc, most specific first
};
consteval Order GetOrder() {
    Order o;
    std::array<u16, 33> next{};  // where the instructions with this many fixed bits go
    std::array<u8, instructions> fixed{};
    size_t early = 0;
    for (size_t i = 0; i < instructions; i++) {
        for (size_t bit = 0; bit < 32; bit++) {
            const char c = encodings[i].bits[31 - bit];
            o.mask[i] |= static_cast<u32>(c == '0' || c == '1') << bit;
            o.expected[i] |= static_cast<u32>(c == '1') << bit;
        }
        // If a matcher has more bits in its mask it is more specific, so it should come first.
        fixed[i] = static_cast<u8>(32 - std::popcount(o.mask[i]));
        // Exceptions to the above rule of thumb.
        if (encodings[i].name == "MOVI, MVNI, ORR, BIC (vector, immediate)" || encodings[i].name == "FMOV (vector, immediate)" || encodings[i].name == "Unallocated SIMD modified immediate") {
            fixed[i] = 0xFF;
            early++;
        } else {
            next[fixed[i]]++;
        }
    }
    size_t at = early;
    for (auto& n : next) {
        at += std::exchange(n, static_cast<u16>(at));
    }
    // (the exceptions among themselves: the same rule)
    size_t placed = 0;
    for (int free_bits = 0; free_bits <= 32; free_bits++) {
        for (size_t i = 0; i < instructions && placed < early; i++) {
            if (fixed[i] == 0xFF && 32 - std::popcount(o.mask[i]) == free_bits) {
                o.by_rank[placed++] = static_cast<u16>(i);
            }
        }
    }
    for (size_t i = 0; i < instructions; i++) {
        if (fixed[i] != 0xFF) {
            o.by_rank[next[fixed[i]]++] = static_cast<u16>(i);
        }
    }
    return o;
}
inline constexpr Order order = GetOrder();

/// For each fast lookup index the instructions that can match it, most specific first: entries[first[i]] to
/// entries[first[i + 1]]. Made by the compiler: built by each process it was 200 KB of heap in every one.
template<typename F>
consteval void ForEachIndex(F&& f) {  // f(index, instruction): each instruction's fixed index bits with every value of the others
    for (const u16 i : order.by_rank) {
        const u32 expect = static_cast<u32>(ToFastLookupIndex(order.expected[i]));
        const u32 free_bits = ~static_cast<u32>(ToFastLookupIndex(order.mask[i])) & 0xFFF;
        for (u32 bits = free_bits;; bits = (bits - 1) & free_bits) {
            f(expect | bits, i);
            if (bits == 0) {
                break;
            }
        }
    }
}
consteval std::array<u16, 0x1001> GetFirst() {
    std::array<u16, 0x1001> first{};
    ForEachIndex([&](size_t index, u16) { first[index + 1]++; });
    for (size_t i = 1; i < first.size(); i++) {
        first[i] = static_cast<u16>(first[i] + first[i - 1]);
    }
    return first;
}
inline constexpr auto first = GetFirst();
consteval auto GetEntries() {
    std::array<u16, first.back()> entries{};
    auto next = first;
    ForEachIndex([&](size_t index, u16 instruction) { entries[next[index]++] = instruction; });
    return entries;
}
inline constexpr auto entries = GetEntries();
}  // namespace detail

/// An instruction of a64.inc and the visitor's function for it
template<typename Visitor>
class Matcher {
public:
    using opcode_type = u32;
    using visitor_type = Visitor;
    using handler_return_type = typename Visitor::instruction_return_type;
    using handler_function = handler_return_type (*)(Visitor&, u32);

    explicit constexpr Matcher(size_t instruction)
            : instruction{instruction} {}

    const char* GetName() const { return detail::encodings[instruction].name.data(); }
    u32 GetMask() const { return detail::order.mask[instruction]; }
    u32 GetExpected() const { return detail::order.expected[instruction]; }
    bool Matches(u32 word) const { return (word & GetMask()) == GetExpected(); }

    handler_return_type call(Visitor& v, u32 word) const {
        ASSERT(Matches(word));
        return functions[instruction](v, word);
    }

private:
    size_t instruction;

    template<auto bits, auto fn>
    struct Caller;
    template<auto bits, typename... Args, handler_return_type (Visitor::*fn)(Args...)>
    struct Caller<bits, fn> {
        static handler_return_type Call(Visitor& v, u32 word) {
            static constexpr auto fields = Decoder::detail::detail<Matcher>::template GetArgInfo<sizeof...(Args)>(bits);
            return [&]<size_t... n>(std::index_sequence<n...>) {
                (void)word;
                return (v.*fn)(static_cast<Args>((word & std::get<0>(fields)[n]) >> std::get<1>(fields)[n])...);
            }(std::index_sequence_for<Args...>{});
        }
    };
    static constexpr handler_function functions[] = {
#define INST(fn, name, bitstring) &Caller<Decoder::detail::StringToArray<32>(bitstring), &Visitor::fn>::Call,
#include "./a64.inc"
#undef INST
    };
};

template<typename V>
std::optional<Matcher<V>> Decode(u32 instruction) {
    const size_t index = detail::ToFastLookupIndex(instruction);
    for (u32 i = detail::first[index]; i < detail::first[index + 1]; i++) {
        const Matcher<V> matcher{detail::entries[i]};
        if (matcher.Matches(instruction)) {
            return matcher;
        }
    }
    return std::nullopt;
}

}  // namespace Dynarmic::A64
