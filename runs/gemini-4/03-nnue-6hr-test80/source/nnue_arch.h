#pragma once

#include "nnue_format.h"

namespace NNUEArch {

constexpr int K_BUCKETS = 10;
constexpr int HL        = 768;
constexpr int O_BUCKETS = 8;
constexpr int ACT_MODE  = NNUEFormat::ACT_DEEP_RESIDUAL;
constexpr int QA        = 181;
constexpr int QB        = 512;
constexpr int SCALE     = 175;

} // namespace NNUEArch
