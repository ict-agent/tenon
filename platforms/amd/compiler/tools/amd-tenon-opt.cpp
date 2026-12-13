#include "tenon-amd/TenonAmdPipeline.hpp"

#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char **argv) {
  std::string input_path;
  bool emit_hip = true;
  bool emit_telemetry = false;
  bool emit_post_ir = false;
  tenon::amd::CompileOptions opts;
  opts.target = "gfx942";

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--telemetry") {
      emit_telemetry = true;
    } else if (arg == "--post-ir") {
      emit_post_ir = true;
      opts.dump_ir = true;
    } else if (arg == "--no-hip") {
      emit_hip = false;
    } else if (arg == "--no-verify") {
      opts.verify_ir = false;
    } else if (arg.rfind("--arch=", 0) == 0) {
      opts.target = arg.substr(7);
    } else if (arg == "--arch" && i + 1 < argc) {
      opts.target = argv[++i];
    } else if (arg.rfind("--override=", 0) == 0) {
      std::string kv = arg.substr(11);
      size_t eq = kv.find('=');
      if (eq != std::string::npos)
        opts.pass_overrides[kv.substr(0, eq)] = kv.substr(eq + 1);
    } else if (arg == "-h" || arg == "--help") {
      std::cout << "Usage: amd-tenon-opt [options] [input.mlir]\n"
                << "  --arch=<gfx90a|gfx942>  Target AMD CDNA architecture\n"
                << "  --telemetry             Print PassTelemetry JSON\n"
                << "  --post-ir               Print post-pass IR\n"
                << "  --no-hip                Suppress HIP C++ output\n"
                << "  --no-verify             Skip optional MLIR bridge verification\n"
                << "  --override=k=v          Pass override key=value\n";
      return 0;
    } else {
      input_path = arg;
    }
  }

  std::ostringstream buf;
  if (input_path.empty() || input_path == "-") {
    buf << std::cin.rdbuf();
  } else {
    std::ifstream ifs(input_path);
    if (!ifs) {
      std::cerr << "error: cannot open input file: " << input_path << "\n";
      return 1;
    }
    buf << ifs.rdbuf();
  }

  auto res = tenon::amd::compile_mlir_to_hip(buf.str(), opts);
  if (!res.ok) {
    std::cerr << "compile error: " << res.error << "\n";
    return 1;
  }
  if (emit_post_ir)
    std::cout << "// === POST-PASS IR ===\n" << res.post_ir << "\n";
  if (emit_hip)
    std::cout << res.hip_source << "\n";
  if (emit_telemetry)
    std::cout << "// === TELEMETRY ===\n" << res.telemetry_json << "\n";
  return 0;
}
