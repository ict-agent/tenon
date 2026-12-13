#pragma once
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Pass/PassInstrumentation.h"
#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace tenon::ascend950 {
std::string jsonEscape(std::string_view s);
std::string dictAttrToJson(mlir::DictionaryAttr dict);

class JsonObj {
public:
  JsonObj() { os_ << '{'; }
  JsonObj &str(std::string_view k, std::string_view v);
  JsonObj &i64(std::string_view k, int64_t v);
  JsonObj &f64(std::string_view k, double v);
  JsonObj &boolean(std::string_view k, bool v);
  JsonObj &raw(std::string_view k, std::string_view rawJson);
  std::string finish() { os_ << '}'; return os_.str(); }
private:
  void comma() { if (!first_) os_ << ','; first_ = false; }
  bool first_ = true;
  std::ostringstream os_;
};

struct PassEvent {
  std::string pass, decision_branch = "passthrough", reason, features_json = "{}", ir_delta_json = "{}";
  bool triggered = false, ir_mutated = false;
  int64_t elapsed_us = 0;
};

class PassTelemetryCollector {
public:
  void setHeader(std::string k, std::string fam, std::string path) { kernelName_ = std::move(k); opFamily_ = std::move(fam); backendPath_ = std::move(path); }
  void addEvent(PassEvent ev) { events_.push_back(std::move(ev)); }
  const std::vector<PassEvent> &events() const { return events_; }
  std::string toJson() const;
private:
  std::string kernelName_, opFamily_, backendPath_;
  std::vector<PassEvent> events_;
};

class Ascend950TelemetryInstrumentation : public mlir::PassInstrumentation {
public:
  explicit Ascend950TelemetryInstrumentation(PassTelemetryCollector &c) : collector_(c) {}
  void runBeforePass(mlir::Pass *pass, mlir::Operation *op) override;
  void runAfterPass(mlir::Pass *pass, mlir::Operation *op) override;
  void runAfterPassFailed(mlir::Pass *pass, mlir::Operation *op) override;
private:
  PassTelemetryCollector &collector_;
  std::chrono::steady_clock::time_point startTime_;
  int64_t beforeOps_ = 0;
  size_t beforeHash_ = 0;
};
} // namespace tenon::ascend950
