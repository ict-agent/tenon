#pragma once

#include "tenon-amd/AmdIr.hpp"
#include <memory>
#include "tenon-amd/AmdTargetSpec.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

#include <cstdint>
#include <string>
#include <vector>

#ifdef TENON_AMD_HAS_MLIR
namespace mlir {
class Pass;
}
#endif

namespace tenon::amd {

struct PassEventRecord {
  std::string pass;
  bool triggered = false;
  bool ir_mutated = false;
  int64_t elapsed_us = 0;
  std::string decision_branch;
  std::string reason;
  std::string features_json = "{}";
  std::string ir_delta_json = "{}";
};

} // namespace tenon::amd
