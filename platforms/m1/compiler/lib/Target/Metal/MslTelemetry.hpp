#pragma once

#include "tenon-m1/TenonM1Pipeline.hpp"

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace tenon::m1::detail {

struct BackendTelemetry {
  std::string translator;
  std::string op_family;
  std::string backend_path;
  std::string decision_branch;
  std::string reason;
  std::string features_json = "{}";
};

struct TranslateResult {
  bool ok = false;
  std::string msl_source;
  LaunchSpec launch_spec;
  BackendTelemetry telemetry;
  std::string error;
};

inline std::string jsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          out += ' ';
        } else {
          out += c;
        }
        break;
    }
  }
  return out;
}

class JsonObj {
public:
  JsonObj() { os_ << '{'; }

  JsonObj &str(std::string_view key, std::string_view val) {
    comma();
    os_ << '"' << jsonEscape(key) << "\":\"" << jsonEscape(val) << '"';
    return *this;
  }

  JsonObj &i64(std::string_view key, int64_t val) {
    comma();
    os_ << '"' << jsonEscape(key) << "\":" << val;
    return *this;
  }

  JsonObj &u64(std::string_view key, uint64_t val) {
    comma();
    os_ << '"' << jsonEscape(key) << "\":" << val;
    return *this;
  }

  JsonObj &f64(std::string_view key, double val) {
    comma();
    os_ << '"' << jsonEscape(key) << "\":" << val;
    return *this;
  }

  JsonObj &boolean(std::string_view key, bool val) {
    comma();
    os_ << '"' << jsonEscape(key) << "\":" << (val ? "true" : "false");
    return *this;
  }

  JsonObj &raw(std::string_view key, std::string_view rawJson) {
    comma();
    os_ << '"' << jsonEscape(key) << "\":" << (rawJson.empty() ? "null" : rawJson);
    return *this;
  }

  std::string finish() {
    os_ << '}';
    return os_.str();
  }

private:
  void comma() {
    if (!first_) os_ << ',';
    first_ = false;
  }
  bool first_ = true;
  std::ostringstream os_;
};

/// Parse comma-separated `key=value` diagnostic pass overrides.
inline std::optional<std::string> lookupPassOverride(const std::string &overrides,
                                                     std::string_view key) {
  if (overrides.empty() || key.empty()) return std::nullopt;
  size_t pos = 0;
  while (pos < overrides.size()) {
    size_t end = overrides.find(',', pos);
    if (end == std::string::npos) end = overrides.size();
    std::string_view tok(overrides.data() + pos, end - pos);
    while (!tok.empty() && tok.front() == ' ') tok.remove_prefix(1);
    while (!tok.empty() && tok.back() == ' ') tok.remove_suffix(1);
    size_t eq = tok.find('=');
    if (eq != std::string_view::npos) {
      std::string_view k = tok.substr(0, eq);
      std::string_view v = tok.substr(eq + 1);
      while (!k.empty() && k.back() == ' ') k.remove_suffix(1);
      while (!v.empty() && v.front() == ' ') v.remove_prefix(1);
      if (k == key) return std::string(v);
    }
    pos = end + 1;
  }
  return std::nullopt;
}

inline std::optional<bool> lookupPassOverrideBool(const std::string &overrides,
                                                  std::string_view key) {
  auto v = lookupPassOverride(overrides, key);
  if (!v) return std::nullopt;
  if (*v == "1" || *v == "true" || *v == "on" || *v == "yes") return true;
  if (*v == "0" || *v == "false" || *v == "off" || *v == "no") return false;
  return std::nullopt;
}

} // namespace tenon::m1::detail
