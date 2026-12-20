/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

// The software fused multiply-add (FP::FPMulAdd, FPRecipStepFused and FPRSqrtStepFused, all through FP::FusedMulAdd)
// is what the x64 backend calls when the host has no FMA (and for half precision, or for a denormal or NaN result
// that needs correcting, even when it has). Each is checked here against the host's correctly rounded fma.

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <random>
#include <type_traits>

#include <catch2/catch_test_macros.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/fp/op/FPMulAdd.h"
#include "dynarmic/common/fp/op/FPRSqrtStepFused.h"
#include "dynarmic/common/fp/op/FPRecipStepFused.h"
#include "dynarmic/common/fp/rounding_mode.h"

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

struct Mode {
    RoundingMode dynarmic;
    int host;
    const char* name;
};

constexpr Mode modes[] = {
    {RoundingMode::ToNearest_TieEven, FE_TONEAREST, "nearest"},
    {RoundingMode::TowardsPlusInfinity, FE_UPWARD, "up"},
    {RoundingMode::TowardsMinusInfinity, FE_DOWNWARD, "down"},
    {RoundingMode::TowardsZero, FE_TOWARDZERO, "towards zero"},
};

FPCR FPCRWith(RoundingMode rounding, bool fz = false) {
    FPCR fpcr;
    fpcr.RMode(rounding);
    fpcr.FZ(fz);
    return fpcr;
}

// The host's fma in a given rounding mode. Called through volatile pointers so the compiler can neither fold it nor
// move it across fesetround.
double (*volatile host_fma)(double, double, double) = ::fma;
float (*volatile host_fmaf)(float, float, float) = ::fmaf;

template<typename T>
T HostFMA(T a, T b, T c, int rounding = FE_TONEAREST) {
    std::fesetround(rounding);
    T result;
    if constexpr (std::is_same_v<T, double>) {
        result = host_fma(a, b, c);
    } else {
        result = host_fmaf(a, b, c);
    }
    std::fesetround(FE_TONEAREST);
    return result;
}

u64 SoftFMA(double addend, double op1, double op2, FPCR fpcr = {}) {
    FPSR fpsr;
    return FPMulAdd<u64>(Bits(addend), Bits(op1), Bits(op2), fpcr, fpsr);
}

u32 SoftFMA(float addend, float op1, float op2, FPCR fpcr = {}) {
    FPSR fpsr;
    return FPMulAdd<u32>(Bits(addend), Bits(op1), Bits(op2), fpcr, fpsr);
}

// Operands over the whole finite range, denormals included: a anywhere, b chosen so that a*b lands at a random
// exponent between overflow and far below the smallest denormal, c a random value near a*b or the negated rounded
// product (near-total cancellation).
template<typename T>
struct WideOperands {
    using Bits_t = std::conditional_t<std::is_same_v<T, double>, u64, u32>;
    static constexpr int mantissa_bits = std::is_same_v<T, double> ? 52 : 23;
    static constexpr int exponent_max = std::is_same_v<T, double> ? 1023 : 127;
    static constexpr int denormal_min = std::is_same_v<T, double> ? -1074 : -149;

    static T Significand(std::mt19937_64& rng) {  // in [1, 2)
        return std::ldexp(static_cast<T>((Bits_t{1} << mantissa_bits) | (rng() & ((Bits_t{1} << mantissa_bits) - 1))), -mantissa_bits);
    }
    static T Signed(std::mt19937_64& rng, T v) {
        return (rng() & 1) ? -v : v;
    }
    static int Exponent(std::mt19937_64& rng, int lo, int hi) {
        return lo + static_cast<int>(rng() % static_cast<u64>(hi - lo + 1));
    }

    T a, b, c;

    explicit WideOperands(std::mt19937_64& rng) {
        const int ea = Exponent(rng, denormal_min, exponent_max);
        const int target = Exponent(rng, denormal_min - 40, exponent_max);
        a = Signed(rng, std::ldexp(Significand(rng), ea));
        b = Signed(rng, std::ldexp(Significand(rng), std::clamp(target - ea, denormal_min, exponent_max)));
        switch (rng() % 3) {
        case 0:
            c = -(a * b);
            break;
        case 1:
            c = Signed(rng, std::ldexp(Significand(rng), std::clamp(target + Exponent(rng, -3, 3), denormal_min, exponent_max)));
            break;
        default:
            c = Signed(rng, std::ldexp(Significand(rng), Exponent(rng, denormal_min, exponent_max)));
            break;
        }
    }
};

}  // namespace

TEST_CASE("FPMulAdd: near-total cancellation (double)", "[fp]") {
    // (1 + 2^-52) * (1 - 2^-52) - 1 = -2^-104 exactly: the 128-bit difference fits in its low 64 bits.
    const double a = 1.0 + 0x1p-52;
    const double b = 1.0 - 0x1p-52;
    REQUIRE(HostFMA(a, b, -1.0) == -0x1p-104);
    CHECK(SoftFMA(-1.0, a, b) == Bits(-0x1p-104));
    CHECK(SoftFMA(1.0, -a, b) == Bits(0x1p-104));

    // The same with the addend one binade above / below the product (exp_diff of -1 and 1).
    CHECK(SoftFMA(-2.0, a, 2.0 * b) == Bits(HostFMA(a, 2.0 * b, -2.0)));
    CHECK(SoftFMA(-0.5, 0.5 * a, b) == Bits(HostFMA(0.5 * a, b, -0.5)));
}

TEST_CASE("FPMulAdd: near-total cancellation below the denormal range (double)", "[fp]") {
    // The difference is far below half the smallest denormal: it rounds to zero, not to +-2^-1074 (the 64-bit
    // difference has bit 63 set, which FPRound must not get unnormalized).
    const double a = 0x1.517490377527cp-309;
    const double b = -0x1.55e2c3a37f9b5p-706;
    const double c = 0x1.c2ab2ee47f4bp-1015;
    for (const Mode& mode : modes) {
        INFO(mode.name);
        CHECK(SoftFMA(c, a, b, FPCRWith(mode.dynarmic)) == Bits(HostFMA(a, b, c, mode.host)));
    }
    CHECK((SoftFMA(c, a, b) & ~(u64{1} << 63)) == 0);

    // A cancellation that leaves a denormal: (1 + 2^-52)(1 - 2^-52) 2^-960 - 2^-960 = -2^-1064.
    const double p = 0x1p-480 + 0x1p-532;
    const double q = 0x1p-480 - 0x1p-532;
    CHECK(SoftFMA(-0x1p-960, p, q) == Bits(-0x1p-1064));
    CHECK(Bits(HostFMA(p, q, -0x1p-960)) == Bits(-0x1p-1064));

    // Flush-to-zero: the same denormal result flushes to -0 and sets UFC.
    FPSR fpsr;
    CHECK(FPMulAdd<u64>(Bits(-0x1p-960), Bits(p), Bits(q), FPCRWith(RoundingMode::ToNearest_TieEven, true), fpsr) == Bits(-0.0));
    CHECK(fpsr.UFC());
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
        REQUIRE(SoftFMA(-p, a, b) == Bits(HostFMA(a, b, -p)));
        REQUIRE(SoftFMA(p, -a, b) == Bits(HostFMA(-a, b, p)));
    }
}

TEST_CASE("FPMulAdd: random operands (double)", "[fp]") {
    std::mt19937_64 rng{0x764};
    for (int i = 0; i < 200000; i++) {
        const double a = RandomDouble(rng);
        const double b = RandomDouble(rng);
        const double c = RandomDouble(rng);
        INFO("a=" << a << " b=" << b << " c=" << c);
        REQUIRE(SoftFMA(c, a, b) == Bits(HostFMA(a, b, c)));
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
        REQUIRE(SoftFMA(-p, a, b) == Bits(HostFMA(a, b, -p)));
        REQUIRE(SoftFMA(c, a, b) == Bits(HostFMA(a, b, c)));
    }
}

TEST_CASE("FPMulAdd: whole range, every rounding mode (double and single)", "[fp]") {
    // Denormal operands and results, overflow, and underflow far below the smallest denormal, in all four rounding
    // modes; flush-to-zero off.
    std::mt19937_64 rng{0x7640};
    for (const Mode& mode : modes) {
        const FPCR fpcr = FPCRWith(mode.dynarmic);
        for (int i = 0; i < 150000; i++) {
            const WideOperands<double> d{rng};
            INFO(mode.name << ": a=" << std::hexfloat << d.a << " b=" << d.b << " c=" << d.c);
            REQUIRE(SoftFMA(d.c, d.a, d.b, fpcr) == Bits(HostFMA(d.a, d.b, d.c, mode.host)));
        }
        for (int i = 0; i < 50000; i++) {
            const WideOperands<float> f{rng};
            INFO(mode.name << ": a=" << std::hexfloat << f.a << " b=" << f.b << " c=" << f.c);
            REQUIRE(SoftFMA(f.c, f.a, f.b, fpcr) == Bits(HostFMA(f.a, f.b, f.c, mode.host)));
        }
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
        REQUIRE(FPRecipStepFused<u64>(Bits(a), Bits(b2), FPCR{}, fpsr) == Bits(HostFMA(-a, b2, 2.0)));
        REQUIRE(FPRSqrtStepFused<u64>(Bits(a), Bits(b3), FPCR{}, fpsr) == Bits(HostFMA(-a, b3, 3.0) / 2.0));
    }

    const double a = 1.0 + 0x1p-52;
    const double b = 2.0 - 0x1p-51;  // a*b = 2 - 2^-103
    FPSR fpsr;
    CHECK(FPRecipStepFused<u64>(Bits(a), Bits(b), FPCR{}, fpsr) == Bits(0x1p-103));
}
