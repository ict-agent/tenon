#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "hip_runtime.hpp"
#include "tenon-amd/TenonAmdPipeline.hpp"

namespace py = pybind11;

namespace {

using tenon::amd::CompiledHIP;
using tenon::amd::CompileOptions;
using tenon::amd::LaunchSpec;
using tenon::amd::ParamSlot;
using tenon::amd::ScalarDType;
using tenon::amd::runtime::ArgKind;
using tenon::amd::runtime::ArgValue;
using tenon::amd::runtime::HipRuntime;
using tenon::amd::runtime::KernelStats;
using tenon::amd::runtime::OfflineCompileResult;

static std::string g_last_telemetry_json;

static ArgKind parse_kind(const std::string &tag) {
  if (tag == "ptr") return ArgKind::Ptr;
  if (tag == "i64") return ArgKind::I64;
  if (tag == "i32") return ArgKind::I32;
  if (tag == "u32") return ArgKind::U32;
  if (tag == "f32") return ArgKind::F32;
  if (tag == "f64") return ArgKind::F64;
  throw std::invalid_argument("unsupported arg tag: " + tag);
}

static ArgValue parse_arg(ArgKind k, py::handle val_obj) {
  switch (k) {
  case ArgKind::Ptr: {
    PyObject *raw = val_obj.ptr();
    if (PyObject_HasAttrString(raw, "data_ptr")) {
      py::object dp = val_obj.attr("data_ptr")();
      return ArgValue::from_ptr(dp.cast<uint64_t>());
    }
    return ArgValue::from_ptr(val_obj.cast<uint64_t>());
  }
  case ArgKind::I64: return ArgValue::from_i64(val_obj.cast<int64_t>());
  case ArgKind::I32: return ArgValue::from_i32(val_obj.cast<int32_t>());
  case ArgKind::U32: return ArgValue::from_u32(val_obj.cast<uint32_t>());
  case ArgKind::F32: return ArgValue::from_f32(val_obj.cast<float>());
  case ArgKind::F64: return ArgValue::from_f64(val_obj.cast<double>());
  }
  return ArgValue{};
}

static PyObject *g_data_ptr_attr = nullptr;

static PyObject *get_data_ptr_attr() {
  if (!g_data_ptr_attr)
    g_data_ptr_attr = PyUnicode_InternFromString("data_ptr");
  return g_data_ptr_attr;
}

class FastLauncher {
 public:
  FastLauncher(uint64_t kernel_id, std::vector<std::string> kinds,
               std::array<uint32_t, 3> block_dims, uint32_t dyn_lds)
      : kernel_id_(kernel_id),
        func_handle_(HipRuntime::instance().get_hip_function_handle(kernel_id)),
        block_dims_(block_dims),
        dyn_lds_(dyn_lds) {
    kinds_.reserve(kinds.size());
    for (const auto &k : kinds)
      kinds_.push_back(parse_kind(k));
  }

  void launch_tuple(uint32_t gx, uint32_t gy, uint32_t gz, py::tuple args,
                    uint64_t stream_ptr) {
    const size_t n = kinds_.size();
    if (static_cast<size_t>(PyTuple_GET_SIZE(args.ptr())) != n) {
      throw std::invalid_argument("FastLauncher arg count mismatch");
    }
    constexpr size_t kStackMax = 32;
    if (n <= kStackMax) {
      alignas(8) uint64_t val_buf[kStackMax];
      void *arg_ptrs[kStackMax];
      PyObject *dp_attr = get_data_ptr_attr();
      PyObject *tup = args.ptr();
      for (size_t i = 0; i < n; ++i) {
        PyObject *raw = PyTuple_GET_ITEM(tup, static_cast<Py_ssize_t>(i));
        switch (kinds_[i]) {
        case ArgKind::Ptr: {
          uint64_t ptr_v = 0;
          if (PyLong_CheckExact(raw)) {
            ptr_v = PyLong_AsUnsignedLongLong(raw);
          } else {
            PyObject *dp = PyObject_CallMethodNoArgs(raw, dp_attr);
            if (dp) {
              ptr_v = PyLong_AsUnsignedLongLong(dp);
              Py_DECREF(dp);
            } else {
              PyErr_Clear();
              ptr_v = py::handle(raw).cast<uint64_t>();
            }
          }
          val_buf[i] = ptr_v;
          arg_ptrs[i] = &val_buf[i];
          break;
        }
        case ArgKind::I64: {
          int64_t v = PyLong_Check(raw) ? PyLong_AsLongLong(raw)
                                        : py::handle(raw).cast<int64_t>();
          std::memcpy(&val_buf[i], &v, sizeof(v));
          arg_ptrs[i] = &val_buf[i];
          break;
        }
        case ArgKind::I32: {
          int32_t v = PyLong_Check(raw)
                          ? static_cast<int32_t>(PyLong_AsLongLong(raw))
                          : py::handle(raw).cast<int32_t>();
          std::memcpy(&val_buf[i], &v, sizeof(v));
          arg_ptrs[i] = &val_buf[i];
          break;
        }
        case ArgKind::U32: {
          uint32_t v = PyLong_Check(raw)
                           ? static_cast<uint32_t>(PyLong_AsUnsignedLongLong(raw))
                           : py::handle(raw).cast<uint32_t>();
          std::memcpy(&val_buf[i], &v, sizeof(v));
          arg_ptrs[i] = &val_buf[i];
          break;
        }
        case ArgKind::F32: {
          float v = PyFloat_Check(raw)
                        ? static_cast<float>(PyFloat_AS_DOUBLE(raw))
                        : (PyLong_Check(raw)
                               ? static_cast<float>(PyLong_AsDouble(raw))
                               : py::handle(raw).cast<float>());
          std::memcpy(&val_buf[i], &v, sizeof(v));
          arg_ptrs[i] = &val_buf[i];
          break;
        }
        case ArgKind::F64: {
          double v = PyFloat_Check(raw)
                         ? PyFloat_AS_DOUBLE(raw)
                         : (PyLong_Check(raw) ? PyLong_AsDouble(raw)
                                              : py::handle(raw).cast<double>());
          std::memcpy(&val_buf[i], &v, sizeof(v));
          arg_ptrs[i] = &val_buf[i];
          break;
        }
        }
      }
      HipRuntime::instance().launch_function_raw(
          func_handle_, gx, gy, gz,
          block_dims_[0], block_dims_[1], block_dims_[2],
          dyn_lds_, stream_ptr, n ? arg_ptrs : nullptr);
      return;
    }

    std::vector<ArgValue> vals(n);
    for (size_t i = 0; i < n; ++i)
      vals[i] = parse_arg(kinds_[i], args[i]);
    HipRuntime::instance().launch_kernel(
        kernel_id_, gx, gy, gz,
        block_dims_[0], block_dims_[1], block_dims_[2],
        dyn_lds_, stream_ptr, vals);
  }

  void launch(uint32_t gx, uint32_t gy, uint32_t gz, uint64_t stream_ptr,
              py::tuple args) {
    launch_tuple(gx, gy, gz, std::move(args), stream_ptr);
  }

 private:
  uint64_t kernel_id_;
  uintptr_t func_handle_;
  std::vector<ArgKind> kinds_;
  std::array<uint32_t, 3> block_dims_;
  uint32_t dyn_lds_;
};

} // namespace

PYBIND11_MODULE(_C, m) {
  m.doc() = "Tenon AMD C++20 compiler and HIP runtime bindings";

  py::enum_<ScalarDType>(m, "ScalarDType")
      .value("F32", ScalarDType::F32)
      .value("F16", ScalarDType::F16)
      .value("BF16", ScalarDType::BF16)
      .value("FP8E4M3", ScalarDType::FP8E4M3)
      .value("I64", ScalarDType::I64)
      .value("I32", ScalarDType::I32)
      .value("I16", ScalarDType::I16)
      .value("I8", ScalarDType::I8)
      .value("U32", ScalarDType::U32)
      .value("Bool", ScalarDType::Bool);

  py::class_<ParamSlot>(m, "ParamSlot")
      .def_readonly("name", &ParamSlot::name)
      .def_readonly("is_pointer", &ParamSlot::is_pointer)
      .def_readonly("is_writable", &ParamSlot::is_writable)
      .def_readonly("dtype", &ParamSlot::dtype)
      .def_readonly("align_bytes", &ParamSlot::align_bytes);

  py::class_<LaunchSpec>(m, "LaunchSpec")
      .def_readonly("kernel_name", &LaunchSpec::kernel_name)
      .def_readonly("params", &LaunchSpec::params)
      .def_readonly("block_x", &LaunchSpec::block_x)
      .def_readonly("block_y", &LaunchSpec::block_y)
      .def_readonly("block_z", &LaunchSpec::block_z)
      .def_readonly("dynamic_lds_bytes", &LaunchSpec::dynamic_lds_bytes)
      .def_readonly("static_lds_bytes", &LaunchSpec::static_lds_bytes)
      .def_readonly("vec_width", &LaunchSpec::vec_width)
      .def_readonly("num_stages", &LaunchSpec::num_stages)
      .def_readonly("tile_m", &LaunchSpec::tile_m)
      .def_readonly("tile_n", &LaunchSpec::tile_n)
      .def_readonly("tile_k", &LaunchSpec::tile_k)
      .def_readonly("split_k", &LaunchSpec::split_k)
      .def_readonly("zero_init_arg", &LaunchSpec::zero_init_arg)
      .def_readonly("mats_per_wg", &LaunchSpec::mats_per_wg)
      .def_readonly("elems_per_wg", &LaunchSpec::elems_per_wg)
      .def_readonly("mlir_bridge_active", &LaunchSpec::mlir_bridge_active)
      .def_readonly("target_arch", &LaunchSpec::target_arch)
      .def_readonly("backend_path", &LaunchSpec::backend_path);

  py::class_<CompiledHIP>(m, "CompiledHIP")
      .def_readonly("ok", &CompiledHIP::ok)
      .def_readonly("hip_source", &CompiledHIP::hip_source)
      .def_readonly("launch_spec", &CompiledHIP::launch_spec)
      .def_readonly("pre_ir", &CompiledHIP::pre_ir)
      .def_readonly("post_ir", &CompiledHIP::post_ir)
      .def_readonly("telemetry_json", &CompiledHIP::telemetry_json)
      .def_readonly("error", &CompiledHIP::error);

  py::class_<OfflineCompileResult>(m, "OfflineCompileResult")
      .def_readonly("ok", &OfflineCompileResult::ok)
      .def_readonly("arch", &OfflineCompileResult::arch)
      .def_readonly("asm_text", &OfflineCompileResult::asm_text)
      .def_readonly("asm_path", &OfflineCompileResult::asm_path)
      .def_readonly("hsaco_path", &OfflineCompileResult::hsaco_path)
      .def_readonly("hsaco_bytes", &OfflineCompileResult::hsaco_bytes)
      .def_readonly("error", &OfflineCompileResult::error);

  py::class_<KernelStats>(m, "KernelStats")
      .def_readonly("arch", &KernelStats::arch)
      .def_readonly("hsaco_path", &KernelStats::hsaco_path)
      .def_readonly("hsaco_bytes", &KernelStats::hsaco_bytes)
      .def_readonly("build_log", &KernelStats::build_log);

  py::class_<FastLauncher>(m, "FastLauncher")
      .def("launch", &FastLauncher::launch)
      .def("launch_tuple", &FastLauncher::launch_tuple);

  m.def(
      "compile_mlir_to_hip",
      [](const std::string &mlir_text, bool verify_ir, bool dump_ir,
         bool fast_math, const std::string &target,
         const std::unordered_map<std::string, std::string> &pass_overrides) {
        CompileOptions opts;
        opts.verify_ir = verify_ir;
        opts.dump_ir = dump_ir;
        opts.fast_math = fast_math;
        opts.target = target;
        opts.pass_overrides = pass_overrides;
        CompiledHIP res = tenon::amd::compile_mlir_to_hip(mlir_text, opts);
        if (res.ok && !res.telemetry_json.empty()) {
          g_last_telemetry_json = res.telemetry_json;
        }
        return res;
      },
      py::arg("mlir_text"), py::arg("verify_ir") = true,
      py::arg("dump_ir") = false, py::arg("fast_math") = true,
      py::arg("target") = "gfx90a",
      py::arg("pass_overrides") = std::unordered_map<std::string, std::string>{});

  m.def(
      "compile_hip_kernel",
      [](const std::string &hip_source, const std::string &kernel_name,
         uint32_t dynamic_lds_bytes, bool fast_math, const std::string &arch) {
        return HipRuntime::instance().compile_hip_source(
            hip_source, kernel_name, dynamic_lds_bytes, fast_math, arch);
      },
      py::arg("hip_source"), py::arg("kernel_name"),
      py::arg("dynamic_lds_bytes") = 0, py::arg("fast_math") = true,
      py::arg("arch") = "gfx90a");

  m.def(
      "compile_hip_offline",
      [](const std::string &hip_source, const std::string &kernel_name,
         const std::string &arch, const std::string &out_dir, bool fast_math) {
        return HipRuntime::instance().compile_hip_offline(
            hip_source, kernel_name, arch, out_dir, fast_math);
      },
      py::arg("hip_source"), py::arg("kernel_name"),
      py::arg("arch") = "gfx942", py::arg("out_dir") = "",
      py::arg("fast_math") = true);

  m.def(
      "create_fast_launcher",
      [](uint64_t kernel_id, std::vector<std::string> kinds,
         std::array<uint32_t, 3> block_dims, uint32_t dynamic_lds_bytes) {
        return FastLauncher(kernel_id, std::move(kinds), block_dims,
                            dynamic_lds_bytes);
      });

  m.def(
      "launch_kernel",
      [](uint64_t kernel_id, std::array<uint32_t, 3> grid,
         std::array<uint32_t, 3> block, uint32_t dynamic_lds_bytes,
         uint64_t stream_ptr, py::list packed_args) {
        std::vector<ArgValue> vals;
        vals.reserve(packed_args.size());
        for (py::handle item : packed_args) {
          py::tuple tup = item.cast<py::tuple>();
          std::string tag = tup[0].cast<std::string>();
          vals.push_back(parse_arg(parse_kind(tag), tup[1]));
        }
        HipRuntime::instance().launch_kernel(
            kernel_id, grid[0], grid[1], grid[2], block[0], block[1], block[2],
            dynamic_lds_bytes, stream_ptr, vals);
      });

  m.def("synchronize",
        [](uint64_t stream_ptr) { HipRuntime::instance().synchronize(stream_ptr); },
        py::arg("stream_ptr") = 0);
  m.def("get_kernel_stats",
        [](uint64_t kernel_id) {
          return HipRuntime::instance().get_kernel_stats(kernel_id);
        });
  m.def("get_cache_epoch",
        []() { return HipRuntime::instance().get_cache_epoch(); });
  m.def("clear_cache", []() { HipRuntime::instance().clear_cache(); });
  m.def("get_dispatch_count",
        []() { return HipRuntime::instance().get_dispatch_count(); });
  m.def("reset_dispatch_count",
        []() { HipRuntime::instance().reset_dispatch_count(); });
  m.def("get_last_telemetry", []() { return g_last_telemetry_json; });
  m.def("set_last_telemetry", [](const std::string &s) { g_last_telemetry_json = s; });
}
