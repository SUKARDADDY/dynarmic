/* This file is part of the dynarmic project.
 * Copyright (C) 2026 Lubos Dolezel
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/stdint.hpp>

namespace Dynarmic::Common::Crypto {

// Arm's QARMA5 variant of QARMA-64. The modifier is the tweak.
u64 Qarma5(u64 data, u64 modifier, u64 key_high, u64 key_low);

// PACGA returns only the upper word of the QARMA5 result.
u64 Qarma5GenericCode(u64 data, u64 modifier, const std::array<u64, 2>* key);

}  // namespace Dynarmic::Common::Crypto
