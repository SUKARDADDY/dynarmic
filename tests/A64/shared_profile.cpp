/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <functional>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

TEST_CASE("a shared translation lost to another Jit leaves the winner's timings intact", "[a64][shared-profile]") {
    struct Env : A64TestEnv {
        std::function<void()> on_read;

        std::optional<u32> MemoryReadCode(u64 pc) override {
            if (auto publish = std::exchange(on_read, {})) {
                publish();
            }
            return A64TestEnv::MemoryReadCode(pc);
        }
    } env;

    env.code_mem = {0x14000000};  // B .
    A64::UserConfig conf{&env};
    conf.shared_translations = true;
    auto shared = A64::Jit::MakeSharedCode(conf);
    A64::Jit first{conf, shared}, second{conf, shared};
    A64::Jit::SharedStats winner;
    // GetBlock translates outside the lock. Publish the very same block during that window,
    // without relying on thread scheduling. Run with X86SIM_A64_PROFILE=1 for CPU and lock time.
    env.on_read = [&] {
        second.Pretranslate(0);
        winner = A64::Jit::GetSharedStats(*shared);
    };
    first.Pretranslate(0);
    const auto after = A64::Jit::GetSharedStats(*shared);
    REQUIRE(winner.blocks == 1);
    CHECK(after.blocks == winner.blocks);
    CHECK(after.translate_ns == winner.translate_ns);
    CHECK(after.translate_cpu_ns == winner.translate_cpu_ns);
    CHECK(after.translate_lock_ns == winner.translate_lock_ns);
}
