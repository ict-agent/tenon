#include "tenon-ascend950/PassTelemetry.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/Support/raw_ostream.h"

namespace tenon::ascend950 {
std::string jsonEscape(std::string_view s) {
  std::string out; out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else out += (static_cast<unsigned char>(c) < 0x20) ? ' ' : c;
  }
  return out;
}

JsonObj &JsonObj::str(std::string_view k, std::string_view v) { comma(); os_ << '"' << jsonEscape(k) << "\":\"" << jsonEscape(v) << '"'; return *this; }
JsonObj &JsonObj::i64(std::string_view k, int64_t v) { comma(); os_ << '"' << jsonEscape(k) << "\":" << v; return *this; }
JsonObj &JsonObj::f64(std::string_view k, double v) { comma(); os_ << '"' << jsonEscape(k) << "\":" << v; return *this; }
JsonObj &JsonObj::boolean(std::string_view k, bool v) { comma(); os_ << '"' << jsonEscape(k) << "\":" << (v ? "true" : "false"); return *this; }
JsonObj &JsonObj::raw(std::string_view k, std::string_view rawJson) { comma(); os_ << '"' << jsonEscape(k) << "\":" << (rawJson.empty() ? "null" : rawJson); return *this; }

std::string dictAttrToJson(mlir::DictionaryAttr dict) {
  if (!dict) return "{}";
  JsonObj j;
  for (mlir::NamedAttribute na : dict) {
    std::string k = na.getName().str();
    mlir::Attribute v = na.getValue();
    if (auto b = mlir::dyn_cast<mlir::BoolAttr>(v)) j.boolean(k, b.getValue());
    else if (auto i = mlir::dyn_cast<mlir::IntegerAttr>(v)) j.i64(k, i.getInt());
    else if (auto f = mlir::dyn_cast<mlir::FloatAttr>(v)) j.f64(k, f.getValueAsDouble());
    else if (auto s = mlir::dyn_cast<mlir::StringAttr>(v)) j.str(k, s.getValue().str());
  }
  return j.finish();
}

std::string PassTelemetryCollector::toJson() const {
  std::ostringstream arr; arr << '[';
  for (size_t i = 0; i < events_.size(); ++i) {
    if (i > 0) arr << ',';
    const auto &e = events_[i]; JsonObj ej;
    ej.str("pass", e.pass).boolean("triggered", e.triggered).boolean("ir_mutated", e.ir_mutated)
      .str("decision_branch", e.decision_branch).str("reason", e.reason)
      .raw("features", e.features_json.empty() ? "{}" : e.features_json)
      .raw("ir_delta", e.ir_delta_json.empty() ? "{}" : e.ir_delta_json).i64("elapsed_us", e.elapsed_us);
    arr << ej.finish();
  }
  arr << ']';
  JsonObj root;
  root.i64("schema_version", 1).str("target", "ascend_950dt").str("kernel_name", kernelName_)
      .str("op_family", opFamily_).str("backend_path", backendPath_).raw("pass_events", arr.str());
  return root.finish();
}

namespace {
int64_t countOps(mlir::Operation *root) { int64_t n = 0; root->walk([&](mlir::Operation *) { ++n; }); return n; }
size_t hashOpText(mlir::Operation *root) {
  std::string s; llvm::raw_string_ostream os(s); root->print(os); os.flush();
  return static_cast<size_t>(llvm::hash_value(llvm::StringRef(s)));
}
mlir::func::FuncOp firstEntryFunc(mlir::Operation *op) {
  if (auto fn = mlir::dyn_cast<mlir::func::FuncOp>(op)) return fn;
  if (auto mod = mlir::dyn_cast<mlir::ModuleOp>(op))
    for (auto fn : mod.getOps<mlir::func::FuncOp>()) if (!fn.empty()) return fn;
  return {};
}
} // namespace

void Ascend950TelemetryInstrumentation::runBeforePass(mlir::Pass *, mlir::Operation *op) {
  startTime_ = std::chrono::steady_clock::now();
  beforeOps_ = countOps(op); beforeHash_ = hashOpText(op);
}

void Ascend950TelemetryInstrumentation::runAfterPass(mlir::Pass *pass, mlir::Operation *op) {
  auto elapsedUs = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - startTime_).count();
  int64_t afterOps = countOps(op);
  bool mutated = (hashOpText(op) != beforeHash_);
  std::string passName = pass->getArgument().empty() ? pass->getName().str() : pass->getArgument().str();

  PassEvent ev; ev.pass = passName; ev.ir_mutated = mutated; ev.triggered = mutated; ev.elapsed_us = elapsedUs;
  JsonObj delta;
  delta.i64("ops_before", beforeOps_).i64("ops_after", afterOps).i64("ops_delta", afterOps - beforeOps_);

  auto entry = firstEntryFunc(op);
  struct PassSpec { const char *pass, *attr, *missBranch, *missReason; };
  static constexpr PassSpec kSpecs[] = {
      {"tenon-ascend950-semantic-lift", "ascend950.semantic_lift", "passthrough", "all semantic attributes already explicit or no idiom matched"},
      {"tenon-ascend950-region-partition", "ascend950.region_plan", nullptr, nullptr},
      {"tenon-ascend950-l2-tile-schedule", "ascend950.l2_schedule", nullptr, nullptr},
      {"tenon-ascend950-schedule-verifier", "ascend950.verified_laws", nullptr, nullptr},
      {"tenon-ascend950-ub-capacity", "ascend950.schedule", nullptr, nullptr},
      {"tenon-ascend950-general-vector-lower", "ascend950.vector_plan", "not_vector_kernel", "entry kernel scheduled for cube core"},
      {"tenon-ascend950-general-cube-lower", "ascend950.cube_plan", "not_cube_kernel", "no dot/tile_matmul/mma_atom in entry kernel"},
      {"tenon-ascend950-layout-lattice", "ascend950.layout_plan", nullptr, nullptr},
  };
  bool handled = false;
  if (entry) {
    for (const auto &sp : kSpecs) {
      if (passName != sp.pass) continue;
      handled = true;
      if (auto d = entry->getAttrOfType<mlir::DictionaryAttr>(sp.attr)) {
        ev.triggered = true;
        if (auto b = d.getAs<mlir::StringAttr>("decision_branch")) ev.decision_branch = b.getValue().str();
        if (auto r = d.getAs<mlir::StringAttr>("reason")) ev.reason = r.getValue().str();
        ev.features_json = dictAttrToJson(d);
        if (passName == "tenon-ascend950-ub-capacity") {
          if (auto a = d.getAs<mlir::IntegerAttr>("used_ub_bytes")) delta.i64("sram_bytes", a.getInt());
          if (auto a = d.getAs<mlir::IntegerAttr>("stages")) delta.i64("stages", a.getInt());
          if (auto a = d.getAs<mlir::IntegerAttr>("dyn_ubuf_size")) delta.i64("dyn_ubuf_size", a.getInt());
          if (auto a = d.getAs<mlir::IntegerAttr>("vec_width")) delta.i64("vec_width", a.getInt());
        } else if (passName == "tenon-ascend950-general-cube-lower") {
          if (auto a = d.getAs<mlir::IntegerAttr>("l1_bytes")) delta.i64("l1_bytes", a.getInt());
          if (auto a = d.getAs<mlir::IntegerAttr>("l0c_bytes")) delta.i64("l0c_bytes", a.getInt());
          if (auto a = d.getAs<mlir::IntegerAttr>("l1_stages")) delta.i64("stages", a.getInt());
        }
      } else if (sp.missBranch) {
        ev.triggered = false; ev.decision_branch = sp.missBranch; ev.reason = sp.missReason;
      }
      break;
    }
  }
  if (!handled) {
    ev.decision_branch = mutated ? "rewrote_ir" : "unchanged";
    ev.reason = mutated ? "generic MLIR pass updated IR" : "no matching IR pattern";
  }
  ev.ir_delta_json = delta.finish();
  collector_.addEvent(std::move(ev));
}

void Ascend950TelemetryInstrumentation::runAfterPassFailed(mlir::Pass *pass, mlir::Operation *) {
  PassEvent ev;
  ev.pass = pass->getArgument().empty() ? pass->getName().str() : pass->getArgument().str();
  ev.triggered = true; ev.decision_branch = "pass_failed"; ev.reason = "MLIR pass signaled failure";
  ev.elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - startTime_).count();
  collector_.addEvent(std::move(ev));
}
} // namespace tenon::ascend950
