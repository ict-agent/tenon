#pragma once

#include "tenon-amd/AmdIr.hpp"
#include "tenon-amd/AmdPasses.hpp"
#include "tenon-amd/AmdTargetSpec.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

#include <sstream>
#include <string>
#include <vector>

namespace tenon::amd::detail {

struct TranslateResult {
  bool ok = false;
  std::string hip_source;
  LaunchSpec launch_spec;
  std::string backend_path;
  std::string error;
};

std::string hip_scalar_ctype(ScalarDType dt);
std::string hip_float_lit(double v);
std::string hip_kernel_preamble(const AmdModuleIR &mod, const AmdTargetSpec &spec);
std::string hip_param_decl(const AmdModuleIR &mod);
LaunchSpec build_launch_spec(const AmdModuleIR &mod, const AmdTargetSpec &spec,
                             const std::string &backend_path);
std::string build_telemetry_json(const AmdTargetSpec &spec,
                                 const AmdModuleIR &mod,
                                 const LaunchSpec &ls,
                                 const std::string &hip_source,
                                 const std::vector<PassEventRecord> &events,
                                 const std::unordered_map<std::string, std::string> &overrides);

} // namespace tenon::amd::detail
