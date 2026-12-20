/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// The software fused multiply-add (FP::FPMulAdd, FPRecipStepFused and FPRSqrtStepFused, all through FP::FusedMulAdd)
// is what the x64 backend calls when the host has no FMA (and for half precision, or for a denormal or NaN result
// that needs correcting, even when it has). Each is checked here against the host's correctly rounded std::fma.

#include <cmath>
#include <cstdint>
#include <random>

#include <catch2/catch_test_macros.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/op/FPMulAdd.h"
#include "dynarmic/common/fp/op/FPRSqrtStepFused.h"
#include "dynarmic/common/fp/op/FPRecipStepFused.h"

using namespace Dynarmic;
using namespace Dynarmic::FP;

namespace {

u64 Bits(double d) {
    return mcl::bit_cast<u64>(d);
}

u32 Bits(float f) {
    return mcl::bit_cast<u32>(f);
}

// A random finite double well inside the normal range: random sign and fraction, exponent in [-64, 64].
double RandomDouble(std::mt19937_64& rng) {
    const u64 sign = rng() & 1;
    const u64 exponent = 1023 - 64 + rng() % 129;
    const u64 fraction = rng() & ((u64{1} << 52) - 1);
    return mcl::bit_cast<double>((sign << 63) | (exponent << 52) | fraction);
}

float RandomFloat(std::mt19937_64& rng) {
    const u32 sign = rng() & 1;
    const u32 exponent = 127 - 32 + rng() % 65;
    const u32 fraction = rng() & ((u32{1} << 23) - 1);
    return mcl::bit_cast<float>((sign << 31) | (exponent << 23) | fraction);
}

u64 SoftFMA(double addend, double op1, double op2) {
    FPSR fpsr;
    return FPMulAdd<u64>(Bits(addend), Bits(op1), Bits(op2), FPCR{}, fpsr);
}

u32 SoftFMA(float addend, float op1, float op2) {
    FPSR fpsr;
    return FPMulAdd<u32>(Bits(addend), Bits(op1), Bits(op2), FPCR{}, fpsr);
}

}  // namespace

TEST_CASE("FPMulAdd: near-total cancellation (double)", "[fp]") {
    // (1 + 2^-52) * (1 - 2^-52) - 1 = -2^-104 exactly: the 128-bit difference fits in its low 64 bits.
    const double a = 1.0 + 0x1p-52;
    const double b = 1.0 - 0x1p-52;
    REQUIRE(std::fma(a, b, -1.0) == -0x1p-104);
    CHECK(SoftFMA(-1.0, a, b) == Bits(-0x1p-104));
    CHECK(SoftFMA(1.0, -a, b) == Bits(0x1p-104));

    // The same with the addend one binade above / below the product (exp_diff of -1 and 1).
    CHECK(SoftFMA(-2.0, a, 2.0 * b) == Bits(std::fma(a, 2.0 * b, -2.0)));
    CHECK(SoftFMA(-0.5, 0.5 * a, b) == Bits(std::fma(0.5 * a, b, -0.5)));
}

TEST_CASE("FPMulAdd: product error term a*b - round(a*b) (double)", "[fp]") {
    // fma(a, b, -(a*b)) is the error-free product libm's double-double code (atan2, exp, log, pow, ...) relies on.
    // Its exact result is the rounding error of a*b, so the subtraction cancels all but the lowest bits: below 2^-60
    // relative for about 1 in 128 random pairs.
    std::mt19937_64 rng{764};
    for (int i = 0; i < 200000; i++) {
        const double a = RandomDouble(rng);
        const double b = RandomDouble(rng);
        const double p = a * b;
        INFO("a=" << a << " b=" << b);
        REQUIRE(SoftFMA(-p, a, b) == Bits(std::fma(a, b, -p)));
        REQUIRE(SoftFMA(p, -a, b) == Bits(std::fma(-a, b, p)));
    }
}

TEST_CASE("FPMulAdd: random operands (double)", "[fp]") {
    std::mt19937_64 rng{0x764};
    for (int i = 0; i < 200000; i++) {
        const double a = RandomDouble(rng);
        const double b = RandomDouble(rng);
        const double c = RandomDouble(rng);
        INFO("a=" << a << " b=" << b << " c=" << c);
        REQUIRE(SoftFMA(c, a, b) == Bits(std::fma(a, b, c)));
    }
}

TEST_CASE("FPMulAdd: product error term and random operands (single)", "[fp]") {
    std::mt19937_64 rng{764};
    for (int i = 0; i < 200000; i++) {
        const float a = RandomFloat(rng);
        const float b = RandomFloat(rng);
        const float c = RandomFloat(rng);
        const float p = a * b;
        INFO("a=" << a << " b=" << b << " c=" << c);
        REQUIRE(SoftFMA(-p, a, b) == Bits(std::fmaf(a, b, -p)));
        REQUIRE(SoftFMA(c, a, b) == Bits(std::fmaf(a, b, c)));
    }
}

TEST_CASE("FPRecipStepFused / FPRSqrtStepFused: near-total cancellation (double)", "[fp]") {
    // FRECPS is 2 - a*b and FRSQRTS (3 - a*b) / 2, each rounded once; b = round(2/a) or round(3/a) makes a*b land
    // next to 2 or 3, which is how Newton-Raphson steps use them.
    std::mt19937_64 rng{764};
    for (int i = 0; i < 200000; i++) {
        const double a = RandomDouble(rng);
        const double b2 = 2.0 / a;
        const double b3 = 3.0 / a;
        INFO("a=" << a);
        FPSR fpsr;
        REQUIRE(FPRecipStepFused<u64>(Bits(a), Bits(b2), FPCR{}, fpsr) == Bits(std::fma(-a, b2, 2.0)));
        REQUIRE(FPRSqrtStepFused<u64>(Bits(a), Bits(b3), FPCR{}, fpsr) == Bits(std::fma(-a, b3, 3.0) / 2.0));
    }

    const double a = 1.0 + 0x1p-52;
    const double b = 2.0 - 0x1p-51;  // a*b = 2 - 2^-103
    FPSR fpsr;
    CHECK(FPRecipStepFused<u64>(Bits(a), Bits(b), FPCR{}, fpsr) == Bits(0x1p-103));
}
