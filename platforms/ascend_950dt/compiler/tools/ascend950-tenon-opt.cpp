#include "tenon-ascend950/TenonAscend950Pipeline.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {
bool writeFile(const std::string &path, const std::string &content) {
  std::ofstream ofs(path); if (!ofs) return false; ofs << content; return static_cast<bool>(ofs);
}
} // namespace

int main(int argc, char **argv) {
  tenon::ascend950::CompileOptions opts;
  bool emitAsc = false, emitMeta = false, emitTelemetry = false, emitPostIr = false;
  std::string inputPath, ascOut, metaOut, telOut;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      std::cerr << "Usage: " << argv[0] << " [--emit-asc|--emit-meta|--emit-telemetry|--emit-post-ir] [--vector-mode=auto|simd|simt] [--disable-nz-bridge] [-o <asc>] [--meta-out <json>] [--telemetry-out <json>] <input.mlir|->\n";
      return 0;
    } else if (a == "--emit-asc") emitAsc = true;
    else if (a == "--emit-meta") emitMeta = true;
    else if (a == "--emit-telemetry") emitTelemetry = true;
    else if (a == "--emit-post-ir") emitPostIr = true;
    else if (a.rfind("--vector-mode=", 0) == 0) opts.vector_mode = a.substr(14);
    else if (a == "--disable-nz-bridge") opts.disable_nz_bridge = true;
    else if (a == "-o" && i + 1 < argc) ascOut = argv[++i];
    else if (a == "--meta-out" && i + 1 < argc) metaOut = argv[++i];
    else if (a == "--telemetry-out" && i + 1 < argc) telOut = argv[++i];
    else if (a == "-" || a[0] != '-') inputPath = a;
    else { std::cerr << "unknown option: " << a << "\n"; return 1; }
  }
  if (!emitAsc && !emitMeta && !emitTelemetry && !emitPostIr && ascOut.empty()) emitAsc = true;

  std::ostringstream buf;
  if (inputPath.empty() || inputPath == "-") buf << std::cin.rdbuf();
  else {
    std::ifstream ifs(inputPath);
    if (!ifs) { std::cerr << "error: cannot open input file: " << inputPath << "\n"; return 1; }
    buf << ifs.rdbuf();
  }

  auto res = tenon::ascend950::compile_mlir_to_asc(buf.str(), opts);
  if (!res.ok) { std::cerr << "compile error: " << res.error << "\n"; return 1; }
  if (!ascOut.empty() && !writeFile(ascOut, res.asc_source)) { std::cerr << "error: failed to write " << ascOut << "\n"; return 1; }
  if (!metaOut.empty() && !writeFile(metaOut, res.meta_json)) { std::cerr << "error: failed to write " << metaOut << "\n"; return 1; }
  if (!telOut.empty() && !writeFile(telOut, res.telemetry_json)) { std::cerr << "error: failed to write " << telOut << "\n"; return 1; }

  if (emitPostIr) std::cout << "// === POST-PASS MLIR ===\n" << res.post_ir << "\n";
  if (emitAsc) std::cout << res.asc_source;
  if (emitMeta) std::cout << res.meta_json << "\n";
  if (emitTelemetry) std::cout << res.telemetry_json << "\n";
  return 0;
}
