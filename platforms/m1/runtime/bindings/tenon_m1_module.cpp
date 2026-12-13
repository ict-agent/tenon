#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "runtime/metal_runtime.hpp"
#include "tenon-m1/TenonM1Pipeline.hpp"

namespace py = pybind11;

namespace {

struct PyRef {
  PyObject* ptr = nullptr;
  PyRef() = default;
  explicit PyRef(PyObject* p) : ptr(p) {}
  ~PyRef() { Py_XDECREF(ptr); }
  PyRef(const PyRef&) = delete;
  PyRef& operator=(const PyRef&) = delete;
  PyRef(PyRef&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
  PyRef& operator=(PyRef&& other) noexcept {
    if (this != &other) {
      Py_XDECREF(ptr);
      ptr = other.ptr;
      other.ptr = nullptr;
    }
    return *this;
  }
  explicit operator bool() const { return ptr != nullptr; }
};

inline PyObject* call_no_args(PyObject* callable) {
#if PY_VERSION_HEX >= 0x03090000
  return PyObject_CallNoArgs(callable);
#else
  return PyObject_CallFunctionObjArgs(callable, nullptr);
#endif
}

inline PyObject* call_method_no_args(PyObject* obj, PyObject* name) {
#if PY_VERSION_HEX >= 0x03090000
  return PyObject_CallMethodNoArgs(obj, name);
#else
  return PyObject_CallMethodObjArgs(obj, name, nullptr);
#endif
}

inline PyObject* call_one_arg(PyObject* callable, PyObject* arg) {
#if PY_VERSION_HEX >= 0x03090000
  return PyObject_CallOneArg(callable, arg);
#else
  return PyObject_CallFunctionObjArgs(callable, arg, nullptr);
#endif
}

inline PyObject* call_unbound_no_args(PyObject* method_descr, PyObject* self_obj) {
#if PY_VERSION_HEX >= 0x03090000
  return PyObject_Vectorcall(method_descr, &self_obj, 1, nullptr);
#else
  return PyObject_CallFunctionObjArgs(method_descr, self_obj, nullptr);
#endif
}

struct TensorAttrIds {
  PyObject* dtype = nullptr;
  PyObject* is_mps = nullptr;
  PyObject* is_contiguous = nullptr;
  PyObject* numel = nullptr;
  PyObject* storage_offset = nullptr;
  PyObject* untyped_storage = nullptr;
  PyObject* data_ptr = nullptr;
  PyObject* last_gpu_ms = nullptr;
  PyObject* launch_slow = nullptr;
  PyObject* run_slow = nullptr;
  PyObject* zero_float = nullptr;
  PyObject* kw_wait = nullptr;
  PyObject* kw_sync_mps = nullptr;
  PyObject* kw_num_warps = nullptr;
  PyObject* kw_num_stages = nullptr;
  PyObject* kw_fast_math = nullptr;
  PyObject* kw_dump_ir = nullptr;
  PyObject* kw_dump_msl = nullptr;
  PyObject* kw_num_ctas = nullptr;
  PyObject* kw_verify_ir = nullptr;
  PyObject* kw_verify = nullptr;
  PyObject* kw_strict_occupancy = nullptr;
};

const TensorAttrIds& get_tensor_attr_ids() {
  static TensorAttrIds ids = []() {
    TensorAttrIds a;
    a.dtype = PyUnicode_InternFromString("dtype");
    a.is_mps = PyUnicode_InternFromString("is_mps");
    a.is_contiguous = PyUnicode_InternFromString("is_contiguous");
    a.numel = PyUnicode_InternFromString("numel");
    a.storage_offset = PyUnicode_InternFromString("storage_offset");
    a.untyped_storage = PyUnicode_InternFromString("untyped_storage");
    a.data_ptr = PyUnicode_InternFromString("data_ptr");
    a.last_gpu_ms = PyUnicode_InternFromString("last_gpu_ms");
    a.launch_slow = PyUnicode_InternFromString("_launch_slow");
    a.run_slow = PyUnicode_InternFromString("_run_slow");
    a.zero_float = PyFloat_FromDouble(0.0);
    a.kw_wait = PyUnicode_InternFromString("wait");
    a.kw_sync_mps = PyUnicode_InternFromString("sync_mps");
    a.kw_num_warps = PyUnicode_InternFromString("num_warps");
    a.kw_num_stages = PyUnicode_InternFromString("num_stages");
    a.kw_fast_math = PyUnicode_InternFromString("fast_math");
    a.kw_dump_ir = PyUnicode_InternFromString("dump_ir");
    a.kw_dump_msl = PyUnicode_InternFromString("dump_msl");
    a.kw_num_ctas = PyUnicode_InternFromString("num_ctas");
    a.kw_verify_ir = PyUnicode_InternFromString("verify_ir");
    a.kw_verify = PyUnicode_InternFromString("verify");
    a.kw_strict_occupancy = PyUnicode_InternFromString("strict_occupancy");
    return a;
  }();
  return ids;
}

struct EnvFastCheck {
  PyObject* os_dict = nullptr;
  PyObject* k_environ = nullptr;
  PyObject* cached_env = nullptr;
  PyObject* env_data = nullptr;
  PyObject* k_dump_ir = nullptr;
  PyObject* k_dump_msl = nullptr;
  PyObject* k_profile = nullptr;
  bool ready = false;

  void init() {
    if (ready) return;
    PyRef os_mod(PyImport_ImportModule("os"));
    if (!os_mod) {
      PyErr_Clear();
      return;
    }
    os_dict = PyModule_GetDict(os_mod.ptr);
    k_environ = PyUnicode_InternFromString("environ");
    PyObject* env = (os_dict && k_environ) ? PyDict_GetItem(os_dict, k_environ) : nullptr;
    if (!env) return;
    PyRef data(PyObject_GetAttrString(env, "_data"));
    if (!data || !PyDict_CheckExact(data.ptr)) {
      PyErr_Clear();
      return;
    }
    cached_env = env;
    env_data = data.ptr;
    Py_INCREF(cached_env);
    Py_INCREF(env_data);
    k_dump_ir = PyBytes_FromString("M1TRITON_DUMP_IR");
    k_dump_msl = PyBytes_FromString("M1TRITON_DUMP_MSL");
    k_profile = PyBytes_FromString("M1TRITON_PROFILE");
    ready = (k_dump_ir != nullptr && k_dump_msl != nullptr && k_profile != nullptr);
  }

  inline bool is_clean() const noexcept {
    if (__builtin_expect(!ready, 0)) return false;
    if (__builtin_expect(PyDict_GetItem(os_dict, k_environ) != cached_env, 0)) {
      return false;
    }
    if (__builtin_expect(PyDict_GetItem(env_data, k_dump_ir) != nullptr, 0)) return false;
    if (__builtin_expect(PyDict_GetItem(env_data, k_dump_msl) != nullptr, 0)) return false;
    PyObject* prof = PyDict_GetItem(env_data, k_profile);
    if (__builtin_expect(prof != nullptr, 0)) {
      if (!PyBytes_Check(prof)) return false;
      if (PyBytes_GET_SIZE(prof) == 1 && PyBytes_AS_STRING(prof)[0] == '1') {
        return false;
      }
    }
    return true;
  }
};

const EnvFastCheck& get_env_fast_check() {
  static EnvFastCheck check = []() {
    EnvFastCheck e;
    e.init();
    return e;
  }();
  return check;
}

struct TensorDescrCache {
  PyTypeObject* tensor_type = nullptr;
  Py_ssize_t dictoffset = 0;
  py::object dtype_descr;
  descrgetfunc dtype_get = nullptr;
  py::object is_mps_descr;
  descrgetfunc is_mps_get = nullptr;
  py::object is_contiguous_fn;
  py::object numel_fn;
  py::object storage_offset_fn;
  py::object untyped_storage_fn;
  py::object data_ptr_fn;
  bool fast_ok = false;

  void init(PyObject* tensor_type_obj) {
    if (!tensor_type_obj || !PyType_Check(tensor_type_obj)) {
      return;
    }
    const TensorAttrIds& ids = get_tensor_attr_ids();
    tensor_type = reinterpret_cast<PyTypeObject*>(tensor_type_obj);
    dictoffset = tensor_type->tp_dictoffset;

    auto grab_attr = [&](PyObject* name) -> py::object {
      PyObject* attr = PyObject_GetAttr(tensor_type_obj, name);
      if (!attr) {
        PyErr_Clear();
        return py::object();
      }
      return py::reinterpret_steal<py::object>(attr);
    };

    dtype_descr = grab_attr(ids.dtype);
    is_mps_descr = grab_attr(ids.is_mps);
    is_contiguous_fn = grab_attr(ids.is_contiguous);
    numel_fn = grab_attr(ids.numel);
    storage_offset_fn = grab_attr(ids.storage_offset);
    untyped_storage_fn = grab_attr(ids.untyped_storage);
    data_ptr_fn = grab_attr(ids.data_ptr);

    if (dtype_descr && is_mps_descr && is_contiguous_fn && numel_fn &&
        storage_offset_fn && untyped_storage_fn && data_ptr_fn) {
      dtype_get = Py_TYPE(dtype_descr.ptr())->tp_descr_get;
      is_mps_get = Py_TYPE(is_mps_descr.ptr())->tp_descr_get;
      if (dtype_get != nullptr && is_mps_get != nullptr &&
          PyCallable_Check(is_contiguous_fn.ptr()) &&
          PyCallable_Check(numel_fn.ptr()) &&
          PyCallable_Check(storage_offset_fn.ptr()) &&
          PyCallable_Check(untyped_storage_fn.ptr()) &&
          PyCallable_Check(data_ptr_fn.ptr())) {
        fast_ok = true;
      }
    }
  }

  inline bool has_no_instance_dict(PyObject* obj) const noexcept {
    if (dictoffset <= 0) return true;
    PyObject* const* dict_ptr =
        reinterpret_cast<PyObject* const*>(reinterpret_cast<const char*>(obj) + dictoffset);
    return *dict_ptr == nullptr;
  }
};

// Reusable per-thread launch argument storage to eliminate per-dispatch heap churn.
struct ScratchLaunchArgs {
  static constexpr size_t kInlineCap = 32;
  std::vector<tenon::m1::runtime::BufferArg> buffers;
  std::vector<tenon::m1::runtime::ScalarArg> scalars;
  std::vector<std::vector<uint8_t>> byte_pool;
  bool in_use = false;

  ScratchLaunchArgs() {
    buffers.reserve(kInlineCap);
    scalars.reserve(kInlineCap);
    byte_pool.reserve(kInlineCap);
  }

  void reset_for(size_t num_bufs, size_t num_scals) {
    buffers.clear();
    if (buffers.capacity() < num_bufs) {
      buffers.reserve(num_bufs);
    }
    while (scalars.size() > num_scals) {
      byte_pool.push_back(std::move(scalars.back().bytes));
      scalars.pop_back();
    }
    if (scalars.capacity() < num_scals) {
      scalars.reserve(num_scals);
    }
    while (scalars.size() < num_scals) {
      tenon::m1::runtime::ScalarArg s;
      if (!byte_pool.empty()) {
        s.bytes = std::move(byte_pool.back());
        byte_pool.pop_back();
      } else {
        s.bytes.reserve(8);
      }
      s.bytes.clear();
      scalars.push_back(std::move(s));
    }
    for (size_t i = 0; i < num_scals; ++i) {
      scalars[i].bytes.clear();
    }
  }
};

struct ScratchGuard {
  ScratchLaunchArgs* active = nullptr;
  std::unique_ptr<ScratchLaunchArgs> fallback;
  bool owns_tl = false;

  ScratchGuard() {
    thread_local ScratchLaunchArgs tl_scratch;
    if (__builtin_expect(!tl_scratch.in_use, 1)) {
      tl_scratch.in_use = true;
      active = &tl_scratch;
      owns_tl = true;
    } else {
      fallback = std::make_unique<ScratchLaunchArgs>();
      active = fallback.get();
      owns_tl = false;
    }
  }

  ~ScratchGuard() {
    if (owns_tl && active) {
      active->in_use = false;
    }
  }

  ScratchGuard(const ScratchGuard&) = delete;
  ScratchGuard& operator=(const ScratchGuard&) = delete;
};

inline bool extract_grid_dims(PyObject* raw_grid, uint32_t* gx, uint32_t* gy, uint32_t* gz) noexcept {
  auto to_pos_u32 = [](PyObject* item, uint32_t* out) noexcept -> bool {
    if (__builtin_expect(!PyLong_CheckExact(item), 0)) {
      return false;
    }
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(item, &overflow);
    if (__builtin_expect(overflow != 0 || v <= 0 || v > 0xFFFFFFFFLL, 0)) {
      if (PyErr_Occurred()) PyErr_Clear();
      return false;
    }
    *out = static_cast<uint32_t>(v);
    return true;
  };

  if (PyTuple_CheckExact(raw_grid)) {
    const Py_ssize_t gl = PyTuple_GET_SIZE(raw_grid);
    if (gl == 1) {
      *gy = 1u;
      *gz = 1u;
      return to_pos_u32(PyTuple_GET_ITEM(raw_grid, 0), gx);
    }
    if (gl == 2) {
      *gz = 1u;
      return to_pos_u32(PyTuple_GET_ITEM(raw_grid, 0), gx) &&
             to_pos_u32(PyTuple_GET_ITEM(raw_grid, 1), gy);
    }
    if (gl == 3) {
      return to_pos_u32(PyTuple_GET_ITEM(raw_grid, 0), gx) &&
             to_pos_u32(PyTuple_GET_ITEM(raw_grid, 1), gy) &&
             to_pos_u32(PyTuple_GET_ITEM(raw_grid, 2), gz);
    }
    return false;
  }
  if (PyLong_CheckExact(raw_grid)) {
    *gy = 1u;
    *gz = 1u;
    return to_pos_u32(raw_grid, gx);
  }
  return false;
}

struct FastBufSlot {
  Py_ssize_t arg_pos = 0;
  uint32_t buf_idx = 0;
  uint32_t elem_size = 4;
  bool writable = false;
  bool expected_align16 = false;
  bool expected_idx32 = false;
  py::object expected_dtype;
};

struct FastScalarSlot {
  Py_ssize_t arg_pos = 0;
  uint32_t buf_idx = 0;
  int skind = 0;
  bool explicit_ann = false;
  bool check_div4 = false;
  bool expected_div4 = false;
  bool is_head_dim = false;
  bool has_const_val = false;
  int64_t expected_const_val = 0;
};

class FastLaunchPlan {
 public:
  FastLaunchPlan(uint64_t kernel_id,
                 uint32_t tg_x,
                 uint32_t tg_y,
                 uint32_t tg_z,
                 uint32_t tg_mem_bytes,
                 const py::sequence& buf_specs,
                 const py::sequence& scalar_specs,
                 py::object tensor_type,
                 py::object sync_mps_fn)
      : kernel_id_(kernel_id),
        tg_x_(tg_x),
        tg_y_(tg_y),
        tg_z_(tg_z),
        tg_mem_bytes_(tg_mem_bytes),
        tensor_type_(std::move(tensor_type)),
        sync_mps_fn_(std::move(sync_mps_fn)) {
    tensor_descrs_.init(tensor_type_.ptr());

    buf_slots_.reserve(buf_specs.size());
    for (const auto& item : buf_specs) {
      py::tuple t = py::cast<py::tuple>(item);
      if (t.size() != 7) {
        throw py::value_error("FastLaunchPlan: buf_specs entry must be a 7-tuple");
      }
      FastBufSlot bs;
      bs.arg_pos = t[0].cast<Py_ssize_t>();
      bs.buf_idx = t[1].cast<uint32_t>();
      bs.writable = t[2].cast<bool>();
      bs.elem_size = t[3].cast<uint32_t>();
      bs.expected_dtype = t[4];
      bs.expected_align16 = t[5].cast<bool>();
      bs.expected_idx32 = t[6].cast<bool>();
      buf_slots_.push_back(std::move(bs));
    }

    scalar_slots_.reserve(scalar_specs.size());
    for (const auto& item : scalar_specs) {
      py::tuple t = py::cast<py::tuple>(item);
      if (t.size() != 9) {
        throw py::value_error("FastLaunchPlan: scalar_specs entry must be a 9-tuple");
      }
      FastScalarSlot ss;
      ss.arg_pos = t[0].cast<Py_ssize_t>();
      ss.buf_idx = t[1].cast<uint32_t>();
      ss.skind = t[2].cast<int>();
      ss.explicit_ann = t[3].cast<bool>();
      ss.check_div4 = t[4].cast<bool>();
      ss.expected_div4 = t[5].cast<bool>();
      ss.is_head_dim = t[6].cast<bool>();
      ss.has_const_val = t[7].cast<bool>();
      ss.expected_const_val = t[8].cast<int64_t>();
      scalar_slots_.push_back(ss);
    }
  }

  size_t num_buf_slots() const noexcept { return buf_slots_.size(); }

  // Validates all specialization guards in C++ and launches directly.
  // Returns: 1 on launch (*gpu_ms_out set), 0 on guard miss (caller falls back),
  //         -1 on Python/Metal exception (PyErr already set).
  int try_launch_raw(PyObject* const* bound,
                     Py_ssize_t n_vals,
                     uint32_t gx,
                     uint32_t gy,
                     uint32_t gz,
                     PyObject* grid_obj,
                     PyObject* meta_dict,
                     bool wait,
                     bool sync_mps,
                     const uint8_t* expected_is_mps,
                     size_t expected_is_mps_len,
                     double* gpu_ms_out) const noexcept {
    ScratchGuard guard;
    ScratchLaunchArgs& scratch = *guard.active;
    scratch.reset_for(buf_slots_.size(), scalar_slots_.size());

    bool any_neg_int = false;
    for (size_t i = 0; i < scalar_slots_.size(); ++i) {
      const FastScalarSlot& ss = scalar_slots_[i];
      if (__builtin_expect(ss.arg_pos < 0 || ss.arg_pos >= n_vals, 0)) {
        return 0;
      }
      PyObject* obj = bound[ss.arg_pos];
      auto& dst = scratch.scalars[i];
      dst.index = ss.buf_idx;

      if (ss.skind == 0) {
        if (__builtin_expect(!PyLong_CheckExact(obj), 0)) {
          return 0;
        }
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (__builtin_expect(overflow != 0 || (v == -1 && PyErr_Occurred()), 0)) {
          PyErr_Clear();
          return 0;
        }
        if (__builtin_expect(v < -2147483648LL || v > 2147483647LL, 0)) {
          return 0;
        }
        if (v < 0) {
          any_neg_int = true;
        }
        if (ss.check_div4 && (((v & 3LL) == 0LL) != ss.expected_div4)) {
          return 0;
        }
        if (ss.is_head_dim) {
          if (ss.has_const_val) {
            if (v != ss.expected_const_val) {
              return 0;
            }
          } else if (v == 64LL || v == 128LL) {
            return 0;
          }
        }
        const int32_t v32 = static_cast<int32_t>(v);
        dst.bytes.resize(sizeof(v32));
        std::memcpy(dst.bytes.data(), &v32, sizeof(v32));
      } else if (ss.skind == 2) {
        if (__builtin_expect(!PyLong_CheckExact(obj), 0)) {
          return 0;
        }
        int overflow = 0;
        const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (__builtin_expect(overflow != 0 || (v == -1 && PyErr_Occurred()), 0)) {
          PyErr_Clear();
          return 0;
        }
        if (!ss.explicit_ann && v >= -2147483648LL && v <= 2147483647LL) {
          return 0;
        }
        if (v < 0) {
          any_neg_int = true;
        }
        if (ss.check_div4 && (((v & 3LL) == 0LL) != ss.expected_div4)) {
          return 0;
        }
        if (ss.is_head_dim) {
          if (ss.has_const_val) {
            if (v != ss.expected_const_val) {
              return 0;
            }
          } else if (v == 64LL || v == 128LL) {
            return 0;
          }
        }
        const int64_t v64 = static_cast<int64_t>(v);
        dst.bytes.resize(sizeof(v64));
        std::memcpy(dst.bytes.data(), &v64, sizeof(v64));
      } else if (ss.skind == 4) {
        if (__builtin_expect(!PyFloat_CheckExact(obj), 0)) {
          return 0;
        }
        const float vf = static_cast<float>(PyFloat_AS_DOUBLE(obj));
        dst.bytes.resize(sizeof(vf));
        std::memcpy(dst.bytes.data(), &vf, sizeof(vf));
      } else if (ss.skind == 6) {
        if (__builtin_expect(!PyBool_Check(obj), 0)) {
          return 0;
        }
        const uint8_t vb = (obj == Py_True) ? 1u : 0u;
        dst.bytes.push_back(vb);
      } else {
        return 0;
      }
    }

    const TensorAttrIds& ids = get_tensor_attr_ids();
    auto* expected_tensor_type = reinterpret_cast<PyTypeObject*>(tensor_type_.ptr());
    const bool use_fast_descrs = tensor_descrs_.fast_ok;
    PyObject* const tensor_type_obj = tensor_type_.ptr();
    bool has_mps = false;

    for (size_t i = 0; i < buf_slots_.size(); ++i) {
      const FastBufSlot& bs = buf_slots_[i];
      if (__builtin_expect(bs.arg_pos < 0 || bs.arg_pos >= n_vals, 0)) {
        return 0;
      }
      PyObject* obj = bound[bs.arg_pos];
      if (__builtin_expect(Py_TYPE(obj) != expected_tensor_type, 0)) {
        return 0;
      }

      const bool direct = use_fast_descrs && tensor_descrs_.has_no_instance_dict(obj);

      PyRef dt(direct ? tensor_descrs_.dtype_get(tensor_descrs_.dtype_descr.ptr(), obj, tensor_type_obj)
                      : PyObject_GetAttr(obj, ids.dtype));
      if (__builtin_expect(!dt || dt.ptr != bs.expected_dtype.ptr(), 0)) {
        if (PyErr_Occurred()) PyErr_Clear();
        return 0;
      }

      PyRef mps_obj(direct ? tensor_descrs_.is_mps_get(tensor_descrs_.is_mps_descr.ptr(), obj, tensor_type_obj)
                           : PyObject_GetAttr(obj, ids.is_mps));
      if (__builtin_expect(!mps_obj, 0)) {
        PyErr_Clear();
        return 0;
      }
      const bool is_mps = (mps_obj.ptr == Py_True);
      if (expected_is_mps != nullptr) {
        if (__builtin_expect(i >= expected_is_mps_len || (is_mps ? 1u : 0u) != expected_is_mps[i], 0)) {
          return 0;
        }
      }

      PyRef contig(direct ? call_unbound_no_args(tensor_descrs_.is_contiguous_fn.ptr(), obj)
                          : call_method_no_args(obj, ids.is_contiguous));
      if (__builtin_expect(!contig || contig.ptr != Py_True, 0)) {
        if (PyErr_Occurred()) PyErr_Clear();
        return 0;
      }

      PyRef numel_obj(direct ? call_unbound_no_args(tensor_descrs_.numel_fn.ptr(), obj)
                             : call_method_no_args(obj, ids.numel));
      if (__builtin_expect(!numel_obj, 0)) {
        PyErr_Clear();
        return 0;
      }
      const long long numel = PyLong_AsLongLong(numel_obj.ptr);
      if (__builtin_expect(numel < 0 || (numel == -1 && PyErr_Occurred()), 0)) {
        PyErr_Clear();
        return 0;
      }

      const bool idx32_ok = (!any_neg_int) && (numel <= 0x7FFFFFFFLL);
      if (__builtin_expect(idx32_ok != bs.expected_idx32, 0)) {
        return 0;
      }

      tenon::m1::runtime::BufferArg barg;
      barg.index = bs.buf_idx;
      barg.writable = bs.writable;
      barg.is_metal_buffer = is_mps;
      barg.nbytes = static_cast<uint64_t>(numel) * static_cast<uint64_t>(bs.elem_size);

      if (is_mps) {
        has_mps = true;
        PyRef soff_obj(direct ? call_unbound_no_args(tensor_descrs_.storage_offset_fn.ptr(), obj)
                              : call_method_no_args(obj, ids.storage_offset));
        if (__builtin_expect(!soff_obj, 0)) {
          PyErr_Clear();
          return 0;
        }
        const long long soff = PyLong_AsLongLong(soff_obj.ptr);
        if (__builtin_expect(soff < 0 || (soff == -1 && PyErr_Occurred()), 0)) {
          PyErr_Clear();
          return 0;
        }
        const uint64_t byte_offset =
            static_cast<uint64_t>(soff) * static_cast<uint64_t>(bs.elem_size);
        const bool aligned = ((byte_offset & 15u) == 0u);
        if (__builtin_expect(aligned != bs.expected_align16, 0)) {
          return 0;
        }

        // For non-empty tensors with storage_offset == 0, Tensor::data_ptr() returns
        // storage_.data() + 0 == untyped_storage().data_ptr() without allocating a
        // temporary Python torch.UntypedStorage wrapper.
        PyRef dptr;
        if (__builtin_expect(soff == 0 && numel > 0, 1)) {
          dptr = PyRef(direct ? call_unbound_no_args(tensor_descrs_.data_ptr_fn.ptr(), obj)
                              : call_method_no_args(obj, ids.data_ptr));
        } else {
          PyRef storage(direct ? call_unbound_no_args(tensor_descrs_.untyped_storage_fn.ptr(), obj)
                               : call_method_no_args(obj, ids.untyped_storage));
          if (!storage) {
            PyErr_Clear();
            return 0;
          }
          dptr = PyRef(call_method_no_args(storage.ptr, ids.data_ptr));
        }
        if (__builtin_expect(!dptr, 0)) {
          PyErr_Clear();
          return 0;
        }
        const unsigned long long handle = PyLong_AsUnsignedLongLong(dptr.ptr);
        if (__builtin_expect(PyErr_Occurred() != nullptr, 0)) {
          PyErr_Clear();
          return 0;
        }
        barg.handle = static_cast<uintptr_t>(handle);
        barg.byte_offset = byte_offset;
      } else {
        PyRef dptr(direct ? call_unbound_no_args(tensor_descrs_.data_ptr_fn.ptr(), obj)
                          : call_method_no_args(obj, ids.data_ptr));
        if (__builtin_expect(!dptr, 0)) {
          PyErr_Clear();
          return 0;
        }
        const unsigned long long handle = PyLong_AsUnsignedLongLong(dptr.ptr);
        if (__builtin_expect(PyErr_Occurred() != nullptr, 0)) {
          PyErr_Clear();
          return 0;
        }
        const bool aligned = ((handle & 15u) == 0u);
        if (__builtin_expect(aligned != bs.expected_align16, 0)) {
          return 0;
        }
        barg.handle = static_cast<uintptr_t>(handle);
        barg.byte_offset = 0;
      }
      scratch.buffers.push_back(barg);
    }

    if (grid_obj != nullptr) {
      if (!extract_grid_dims(grid_obj, &gx, &gy, &gz)) {
        if (!PyCallable_Check(grid_obj)) {
          return 0;
        }
        PyRef raw_grid(call_one_arg(grid_obj, meta_dict));
        if (!raw_grid) {
          return -1;
        }
        if (!extract_grid_dims(raw_grid.ptr, &gx, &gy, &gz)) {
          return 0;
        }
      }
    }

    auto& rt = tenon::m1::runtime::MetalRuntime::instance();
    if (sync_mps && has_mps && !rt.in_graph_capture()) {
      if (sync_mps_fn_.is_none()) {
        return 0;
      }
      PyRef sync_res(call_no_args(sync_mps_fn_.ptr()));
      if (!sync_res) {
        return -1;
      }
    }

    tenon::m1::runtime::LaunchConfig cfg;
    cfg.grid_x = gx;
    cfg.grid_y = gy;
    cfg.grid_z = gz;
    cfg.tg_x = tg_x_;
    cfg.tg_y = tg_y_;
    cfg.tg_z = tg_z_;
    cfg.threadgroup_mem_bytes = tg_mem_bytes_;
    cfg.wait = wait;
    std::string err;
    double gpu_ms = 0.0;
    if (wait) {
      Py_BEGIN_ALLOW_THREADS
      gpu_ms = rt.launch_kernel(kernel_id_, scratch.buffers, scratch.scalars, cfg, &err);
      Py_END_ALLOW_THREADS
    } else {
      gpu_ms = rt.launch_kernel(kernel_id_, scratch.buffers, scratch.scalars, cfg, &err);
    }
    if (__builtin_expect(gpu_ms < 0.0, 0)) {
      PyErr_SetString(PyExc_RuntimeError, err.c_str());
      return -1;
    }
    *gpu_ms_out = gpu_ms;
    return 1;
  }

  // Backward-compatible pybind11 entry point.
  py::object try_launch(const py::list& bound_vals,
                        uint32_t gx,
                        uint32_t gy,
                        uint32_t gz,
                        bool wait,
                        bool sync_mps) const {
    PyObject* list_obj = bound_vals.ptr();
    const Py_ssize_t n_vals = PyList_GET_SIZE(list_obj);
    constexpr Py_ssize_t kStackCap = 64;
    PyObject* stack_ptrs[kStackCap];
    std::vector<PyObject*> heap_ptrs;
    PyObject** ptrs = stack_ptrs;
    if (__builtin_expect(n_vals > kStackCap, 0)) {
      heap_ptrs.resize(static_cast<size_t>(n_vals));
      ptrs = heap_ptrs.data();
    }
    for (Py_ssize_t i = 0; i < n_vals; ++i) {
      ptrs[i] = PyList_GET_ITEM(list_obj, i);
    }
    double gpu_ms = 0.0;
    const int rc = try_launch_raw(
        ptrs, n_vals, gx, gy, gz, nullptr, nullptr, wait, sync_mps, nullptr, 0, &gpu_ms);
    if (rc < 0) {
      throw py::error_already_set();
    }
    if (rc == 0) {
      return py::none();
    }
    return py::float_(gpu_ms);
  }

 private:
  uint64_t kernel_id_;
  uint32_t tg_x_;
  uint32_t tg_y_;
  uint32_t tg_z_;
  uint32_t tg_mem_bytes_;
  std::vector<FastBufSlot> buf_slots_;
  std::vector<FastScalarSlot> scalar_slots_;
  py::object tensor_type_;
  py::object sync_mps_fn_;
  TensorDescrCache tensor_descrs_;
};

struct ExpectedValue {
  enum class Kind : uint8_t { None, Bool, Int64, Double, Object };
  Py_ssize_t param_idx = -1;
  Kind kind = Kind::Object;
  PyTypeObject* expected_type = nullptr;
  int64_t i64_val = 0;
  double f64_val = 0.0;
  PyObject* obj_ref = nullptr;

  ExpectedValue() = default;
  ~ExpectedValue() {
    if (obj_ref && Py_IsInitialized()) {
      Py_DECREF(obj_ref);
    }
  }
  ExpectedValue(const ExpectedValue&) = delete;
  ExpectedValue& operator=(const ExpectedValue&) = delete;
  ExpectedValue(ExpectedValue&& o) noexcept
      : param_idx(o.param_idx),
        kind(o.kind),
        expected_type(o.expected_type),
        i64_val(o.i64_val),
        f64_val(o.f64_val),
        obj_ref(o.obj_ref) {
    o.obj_ref = nullptr;
  }
  ExpectedValue& operator=(ExpectedValue&& o) noexcept {
    if (this != &o) {
      if (obj_ref && Py_IsInitialized()) {
        Py_DECREF(obj_ref);
      }
      param_idx = o.param_idx;
      kind = o.kind;
      expected_type = o.expected_type;
      i64_val = o.i64_val;
      f64_val = o.f64_val;
      obj_ref = o.obj_ref;
      o.obj_ref = nullptr;
    }
    return *this;
  }

  static bool from_py(Py_ssize_t idx, PyObject* val, ExpectedValue* out) {
    out->param_idx = idx;
    out->expected_type = Py_TYPE(val);
    if (out->obj_ref && Py_IsInitialized()) {
      Py_DECREF(out->obj_ref);
      out->obj_ref = nullptr;
    }
    if (val == Py_None) {
      out->kind = Kind::None;
      return true;
    }
    if (PyBool_Check(val)) {
      out->kind = Kind::Bool;
      out->obj_ref = val;
      Py_INCREF(val);
      return true;
    }
    if (PyLong_CheckExact(val)) {
      int overflow = 0;
      const long long v = PyLong_AsLongLongAndOverflow(val, &overflow);
      if (overflow != 0 || (v == -1 && PyErr_Occurred())) {
        PyErr_Clear();
        return false;
      }
      out->kind = Kind::Int64;
      out->i64_val = static_cast<int64_t>(v);
      return true;
    }
    if (PyFloat_CheckExact(val)) {
      const double d = PyFloat_AS_DOUBLE(val);
      if (std::isnan(d)) {
        return false;
      }
      out->kind = Kind::Double;
      out->f64_val = d;
      return true;
    }
    out->kind = Kind::Object;
    out->obj_ref = val;
    Py_INCREF(val);
    return true;
  }

  inline bool matches(PyObject* v) const noexcept {
    if (__builtin_expect(Py_TYPE(v) != expected_type, 0)) {
      return false;
    }
    switch (kind) {
      case Kind::None:
        return v == Py_None;
      case Kind::Bool:
        return v == obj_ref;
      case Kind::Int64: {
        int overflow = 0;
        const long long lv = PyLong_AsLongLongAndOverflow(v, &overflow);
        if (__builtin_expect(overflow != 0 || (lv == -1 && PyErr_Occurred()), 0)) {
          PyErr_Clear();
          return false;
        }
        return static_cast<int64_t>(lv) == i64_val;
      }
      case Kind::Double:
        return PyFloat_AS_DOUBLE(v) == f64_val;
      case Kind::Object: {
        if (v == obj_ref) return true;
        const int eq = PyObject_RichCompareBool(v, obj_ref, Py_EQ);
        if (eq < 0) {
          PyErr_Clear();
          return false;
        }
        return eq == 1;
      }
    }
    return false;
  }
};

enum KwTarget : int16_t {
  kKwFallback = -1,
  kKwWait = -2,
  kKwSyncMps = -3,
  kKwNumWarps = -4,
  kKwNumStages = -5,
  kKwFastMath = -6,
  kKwDumpFlag = -7,
  kKwIgnoredLaunch = -8,
};

struct KwNamesCacheEntry {
  PyObject* kwnames = nullptr;
  std::vector<int16_t> targets;
  bool has_fallback = false;
};

struct KwNamesCache {
  static constexpr size_t kCap = 4;
  std::array<KwNamesCacheEntry, kCap> entries{};

  ~KwNamesCache() { clear(); }

  void clear() {
    if (!Py_IsInitialized()) return;
    for (auto& e : entries) {
      Py_XDECREF(e.kwnames);
      e.kwnames = nullptr;
      e.targets.clear();
      e.has_fallback = false;
    }
  }

  static int16_t classify_kw(PyObject* name, PyObject* param_index_dict) noexcept {
    PyObject* idx_obj = PyDict_GetItem(param_index_dict, name);
    if (idx_obj != nullptr) {
      const long idx = PyLong_AsLong(idx_obj);
      if (idx >= 0 && idx < 32767) {
        return static_cast<int16_t>(idx);
      }
      if (PyErr_Occurred()) PyErr_Clear();
      return kKwFallback;
    }
    const TensorAttrIds& ids = get_tensor_attr_ids();
    auto eq_name = [&](PyObject* interned) noexcept -> bool {
      if (name == interned) return true;
      if (!PyUnicode_Check(name)) return false;
      return PyUnicode_Compare(name, interned) == 0;
    };
    if (eq_name(ids.kw_wait)) return kKwWait;
    if (eq_name(ids.kw_sync_mps)) return kKwSyncMps;
    if (eq_name(ids.kw_num_warps)) return kKwNumWarps;
    if (eq_name(ids.kw_num_stages)) return kKwNumStages;
    if (eq_name(ids.kw_fast_math)) return kKwFastMath;
    if (eq_name(ids.kw_dump_ir) || eq_name(ids.kw_dump_msl)) return kKwDumpFlag;
    if (eq_name(ids.kw_num_ctas) || eq_name(ids.kw_verify_ir) ||
        eq_name(ids.kw_verify) || eq_name(ids.kw_strict_occupancy)) {
      return kKwIgnoredLaunch;
    }
    return kKwFallback;
  }

  const KwNamesCacheEntry& lookup(PyObject* kwnames, PyObject* param_index_dict) {
    if (__builtin_expect(entries[0].kwnames == kwnames, 1)) {
      return entries[0];
    }
    for (size_t i = 1; i < kCap; ++i) {
      if (entries[i].kwnames == kwnames) {
        std::swap(entries[0], entries[i]);
        return entries[0];
      }
    }
    KwNamesCacheEntry& slot = entries[kCap - 1];
    Py_XDECREF(slot.kwnames);
    slot.kwnames = kwnames;
    Py_INCREF(kwnames);
    const Py_ssize_t nkws = PyTuple_GET_SIZE(kwnames);
    slot.targets.resize(static_cast<size_t>(nkws));
    slot.has_fallback = false;
    for (Py_ssize_t j = 0; j < nkws; ++j) {
      const int16_t t = classify_kw(PyTuple_GET_ITEM(kwnames, j), param_index_dict);
      slot.targets[static_cast<size_t>(j)] = t;
      if (t == kKwFallback) {
        slot.has_fallback = true;
      }
    }
    std::swap(entries[0], entries[kCap - 1]);
    return entries[0];
  }
};

struct ParsedLaunchOpts {
  bool fast_math = false;
  bool wait = false;
  bool sync_mps = true;
  bool has_num_warps = false;
  int64_t num_warps = 0;
  bool has_num_stages = false;
  int64_t num_stages = 0;
};

inline bool fast_is_truthy(PyObject* val, bool* out) noexcept {
  if (val == Py_False) {
    *out = false;
    return true;
  }
  if (val == Py_True) {
    *out = true;
    return true;
  }
  const int b = PyObject_IsTrue(val);
  if (b < 0) {
    PyErr_Clear();
    return false;
  }
  *out = (b != 0);
  return true;
}

inline bool set_compiled_last_gpu_ms(PyObject* compiled, double gpu_ms) noexcept {
  const TensorAttrIds& ids = get_tensor_attr_ids();
  if (gpu_ms == 0.0 && ids.zero_float != nullptr) {
    return PyObject_SetAttr(compiled, ids.last_gpu_ms, ids.zero_float) == 0;
  }
  PyRef fobj(PyFloat_FromDouble(gpu_ms));
  if (!fobj) return false;
  return PyObject_SetAttr(compiled, ids.last_gpu_ms, fobj.ptr) == 0;
}

inline PyObject* call_python_fallback(PyObject* owner,
                                      PyObject* method_name,
                                      PyObject* grid,
                                      PyObject* const* args,
                                      Py_ssize_t nargs,
                                      PyObject* kwnames) {
  PyRef args_tuple(PyTuple_New(nargs));
  if (!args_tuple) return nullptr;
  for (Py_ssize_t i = 0; i < nargs; ++i) {
    Py_INCREF(args[i]);
    PyTuple_SET_ITEM(args_tuple.ptr, i, args[i]);
  }
  PyRef kwargs_dict(PyDict_New());
  if (!kwargs_dict) return nullptr;
  if (kwnames != nullptr) {
    const Py_ssize_t nkws = PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t j = 0; j < nkws; ++j) {
      if (PyDict_SetItem(kwargs_dict.ptr, PyTuple_GET_ITEM(kwnames, j), args[nargs + j]) < 0) {
        return nullptr;
      }
    }
  }
  return PyObject_CallMethodObjArgs(owner, method_name, grid, args_tuple.ptr, kwargs_dict.ptr, nullptr);
}

struct FastJitEntry {
  std::shared_ptr<FastLaunchPlan> plan;
  py::object compiled_kernel;
  py::object meta_dict;
  py::object cache_key;
  std::vector<ExpectedValue> ce_checks;
  bool expected_fast_math = false;
  bool has_num_warps = false;
  int64_t expected_num_warps = 0;
  bool has_num_stages = false;
  int64_t expected_num_stages = 0;
};

class FastJitDispatcher;
class FastAutotuneDispatcher;

// Forward declarations of CPython factory helpers.
PyObject* create_fast_jit_factory(PyObject* disp_pyobj, FastJitDispatcher* disp);
PyObject* create_fast_autotune_factory(PyObject* disp_pyobj, FastAutotuneDispatcher* disp);

class FastJitDispatcher {
 public:
  FastJitDispatcher(Py_ssize_t num_params,
                    const py::dict& param_index,
                    const py::sequence& default_vals,
                    py::object empty_sentinel,
                    bool default_fast_math,
                    bool dump_ir,
                    bool dump_msl)
      : num_params_(num_params),
        param_index_(py::reinterpret_steal<py::dict>(PyDict_Copy(param_index.ptr()))),
        empty_sentinel_(std::move(empty_sentinel)),
        default_fast_math_(default_fast_math),
        dump_ir_(dump_ir),
        dump_msl_(dump_msl) {
    if (!param_index_.ptr()) {
      throw py::error_already_set();
    }
    default_vals_.reserve(static_cast<size_t>(num_params));
    default_ptrs_.reserve(static_cast<size_t>(num_params));
    for (const auto& item : default_vals) {
      py::object obj = py::reinterpret_borrow<py::object>(item);
      default_ptrs_.push_back(obj.ptr());
      default_vals_.push_back(std::move(obj));
    }
    if (static_cast<Py_ssize_t>(default_ptrs_.size()) != num_params_) {
      throw py::value_error("FastJitDispatcher: default_vals length mismatch");
    }
  }

  void set_dump_flags(bool dump_ir, bool dump_msl) noexcept {
    dump_ir_ = dump_ir;
    dump_msl_ = dump_msl;
  }

  void clear() {
    entries_.clear();
    kw_cache_.clear();
    epoch_.fetch_add(1, std::memory_order_release);
  }

  uint64_t epoch() const noexcept {
    return epoch_.load(std::memory_order_acquire);
  }

  Py_ssize_t num_params() const noexcept { return num_params_; }
  PyObject* empty_sentinel() const noexcept { return empty_sentinel_.ptr(); }
  bool default_fast_math() const noexcept { return default_fast_math_; }

  inline bool is_env_and_dump_clean() const noexcept {
    return !dump_ir_ && !dump_msl_ && get_env_fast_check().is_clean();
  }

  bool bind_args_and_kwargs(PyObject* const* args,
                            Py_ssize_t nargs,
                            PyObject* kwnames,
                            PyObject** bound,
                            ParsedLaunchOpts* opts) noexcept {
    if (__builtin_expect(nargs > num_params_, 0)) {
      return false;
    }
    if (num_params_ > 0) {
      std::memcpy(bound, default_ptrs_.data(), static_cast<size_t>(num_params_) * sizeof(PyObject*));
    }
    if (nargs > 0) {
      std::memcpy(bound, args, static_cast<size_t>(nargs) * sizeof(PyObject*));
    }
    opts->fast_math = default_fast_math_;
    opts->wait = false;
    opts->sync_mps = true;
    opts->has_num_warps = false;
    opts->num_warps = 0;
    opts->has_num_stages = false;
    opts->num_stages = 0;

    if (kwnames != nullptr) {
      const KwNamesCacheEntry& kwe = kw_cache_.lookup(kwnames, param_index_.ptr());
      if (__builtin_expect(kwe.has_fallback, 0)) {
        return false;
      }
      const Py_ssize_t nkws = static_cast<Py_ssize_t>(kwe.targets.size());
      for (Py_ssize_t j = 0; j < nkws; ++j) {
        const int16_t tgt = kwe.targets[static_cast<size_t>(j)];
        PyObject* val = args[nargs + j];
        if (tgt >= 0) {
          if (__builtin_expect(tgt < nargs, 0)) {
            return false;
          }
          bound[tgt] = val;
        } else if (tgt == kKwWait) {
          if (__builtin_expect(!fast_is_truthy(val, &opts->wait), 0)) return false;
        } else if (tgt == kKwSyncMps) {
          if (__builtin_expect(!fast_is_truthy(val, &opts->sync_mps), 0)) return false;
        } else if (tgt == kKwNumWarps) {
          if (__builtin_expect(!PyLong_CheckExact(val), 0)) return false;
          int ov = 0;
          const long long nw = PyLong_AsLongLongAndOverflow(val, &ov);
          if (ov != 0 || (nw == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            return false;
          }
          opts->has_num_warps = true;
          opts->num_warps = static_cast<int64_t>(nw);
        } else if (tgt == kKwNumStages) {
          if (__builtin_expect(!PyLong_CheckExact(val), 0)) return false;
          int ov = 0;
          const long long ns = PyLong_AsLongLongAndOverflow(val, &ov);
          if (ov != 0 || (ns == -1 && PyErr_Occurred())) {
            PyErr_Clear();
            return false;
          }
          opts->has_num_stages = true;
          opts->num_stages = static_cast<int64_t>(ns);
        } else if (tgt == kKwFastMath) {
          if (__builtin_expect(!fast_is_truthy(val, &opts->fast_math), 0)) return false;
        } else if (tgt == kKwDumpFlag) {
          bool d = false;
          if (!fast_is_truthy(val, &d) || d) return false;
        } else if (tgt == kKwIgnoredLaunch) {
          // Intentionally ignored on fast path (verify_ir/verify/num_ctas/strict_occupancy).
        } else {
          return false;
        }
      }
    }
    return true;
  }

  bool register_entry(std::shared_ptr<FastLaunchPlan> plan,
                      py::object compiled_kernel,
                      py::object meta_dict,
                      const py::sequence& ce_pairs,
                      bool fast_math,
                      py::object num_warps,
                      py::object num_stages,
                      py::object cache_key) {
    for (const auto& existing : entries_) {
      if (existing.cache_key.ptr() == cache_key.ptr()) {
        return true;
      }
      const int eq = PyObject_RichCompareBool(existing.cache_key.ptr(), cache_key.ptr(), Py_EQ);
      if (eq < 0) {
        PyErr_Clear();
      } else if (eq == 1) {
        return true;
      }
    }

    FastJitEntry e;
    e.plan = std::move(plan);
    e.compiled_kernel = std::move(compiled_kernel);
    e.meta_dict = std::move(meta_dict);
    e.cache_key = std::move(cache_key);
    e.expected_fast_math = fast_math;
    if (!num_warps.is_none()) {
      e.has_num_warps = true;
      e.expected_num_warps = num_warps.cast<int64_t>();
    }
    if (!num_stages.is_none()) {
      e.has_num_stages = true;
      e.expected_num_stages = num_stages.cast<int64_t>();
    }
    e.ce_checks.reserve(ce_pairs.size());
    for (const auto& item : ce_pairs) {
      py::tuple pair = py::cast<py::tuple>(item);
      if (pair.size() != 2) return false;
      const Py_ssize_t idx = pair[0].cast<Py_ssize_t>();
      ExpectedValue ev;
      if (!ExpectedValue::from_py(idx, pair[1].ptr(), &ev)) {
        return false;
      }
      e.ce_checks.push_back(std::move(ev));
    }
    entries_.insert(entries_.begin(), std::move(e));
    return true;
  }

  // Returns: 1 on hit (*out_result set to new ref), 0 on miss, -1 on error (PyErr set).
  int try_dispatch(PyObject* grid,
                   PyObject* const* args,
                   Py_ssize_t nargs,
                   PyObject* kwnames,
                   PyObject** out_result) noexcept {
    if (__builtin_expect(entries_.empty() || !is_env_and_dump_clean(), 0)) {
      return 0;
    }

    constexpr Py_ssize_t kStackCap = 64;
    PyObject* stack_bound[kStackCap];
    std::vector<PyObject*> heap_bound;
    PyObject** bound = stack_bound;
    if (__builtin_expect(num_params_ > kStackCap, 0)) {
      heap_bound.resize(static_cast<size_t>(num_params_));
      bound = heap_bound.data();
    }

    ParsedLaunchOpts opts;
    if (__builtin_expect(!bind_args_and_kwargs(args, nargs, kwnames, bound, &opts), 0)) {
      return 0;
    }

    PyObject* const empty_ptr = empty_sentinel_.ptr();
    for (Py_ssize_t i = 0; i < num_params_; ++i) {
      if (__builtin_expect(bound[i] == empty_ptr, 0)) {
        return 0;
      }
    }

    for (size_t idx = 0; idx < entries_.size(); ++idx) {
      const FastJitEntry& e = entries_[idx];
      if (e.expected_fast_math != opts.fast_math ||
          e.has_num_warps != opts.has_num_warps ||
          (e.has_num_warps && e.expected_num_warps != opts.num_warps) ||
          e.has_num_stages != opts.has_num_stages ||
          (e.has_num_stages && e.expected_num_stages != opts.num_stages)) {
        continue;
      }
      bool ce_ok = true;
      for (const auto& ce : e.ce_checks) {
        if (!ce.matches(bound[ce.param_idx])) {
          ce_ok = false;
          break;
        }
      }
      if (!ce_ok) {
        continue;
      }

      const uint64_t ep_before = epoch_.load(std::memory_order_relaxed);
      const size_t n_before = entries_.size();
      auto plan_ref = e.plan;
      PyObject* compiled = e.compiled_kernel.ptr();
      PyObject* meta = e.meta_dict.ptr();
      Py_INCREF(compiled);
      Py_INCREF(meta);

      double gpu_ms = 0.0;
      const int rc = plan_ref->try_launch_raw(
          bound, num_params_, 0, 0, 0, grid, meta, opts.wait, opts.sync_mps, nullptr, 0, &gpu_ms);
      Py_DECREF(meta);
      if (rc < 0) {
        Py_DECREF(compiled);
        return -1;
      }
      if (rc == 1) {
        if (!set_compiled_last_gpu_ms(compiled, gpu_ms)) {
          Py_DECREF(compiled);
          return -1;
        }
        if (idx > 0 && epoch_.load(std::memory_order_relaxed) == ep_before && entries_.size() == n_before) {
          std::swap(entries_[0], entries_[idx]);
        }
        *out_result = compiled;
        return 1;
      }
      Py_DECREF(compiled);
      if (epoch_.load(std::memory_order_relaxed) != ep_before || entries_.size() != n_before) {
        return 0;
      }
    }
    return 0;
  }

 private:
  Py_ssize_t num_params_ = 0;
  py::dict param_index_;
  std::vector<py::object> default_vals_;
  std::vector<PyObject*> default_ptrs_;
  py::object empty_sentinel_;
  bool default_fast_math_ = false;
  bool dump_ir_ = false;
  bool dump_msl_ = false;
  std::atomic<uint64_t> epoch_{1};
  KwNamesCache kw_cache_;
  std::vector<FastJitEntry> entries_;
};

struct ExtraParamBinding {
  Py_ssize_t param_idx = -1;
  py::object val;
};

struct FastAutotuneEntry {
  py::object cfg_obj;
  py::object autotune_key;
  std::vector<ExpectedValue> key_checks;
  std::vector<ExtraParamBinding> cfg_extra;
  std::vector<uint8_t> expected_buf_is_mps;
  std::shared_ptr<FastLaunchPlan> plan;
  py::object compiled_kernel;
  py::object meta_dict;
  py::object cache_key;
  std::vector<ExpectedValue> ce_checks;
  bool expected_fast_math = false;
  uint64_t jit_epoch = 0;
};

class FastAutotuneDispatcher {
 public:
  explicit FastAutotuneDispatcher(std::shared_ptr<FastJitDispatcher> jit_disp)
      : jit_disp_(std::move(jit_disp)) {}

  void clear() {
    entries_.clear();
    last_cfg_ = py::none();
  }

  void set_best_config(py::object cfg) {
    last_cfg_ = std::move(cfg);
  }

  py::object get_best_config() const {
    return last_cfg_;
  }

  bool register_entry(py::object cfg_obj,
                      py::object autotune_key,
                      const py::sequence& key_pairs,
                      const py::sequence& cfg_extra_pairs,
                      const py::sequence& buf_is_mps_seq,
                      std::shared_ptr<FastLaunchPlan> plan,
                      py::object compiled_kernel,
                      py::object meta_dict,
                      const py::sequence& ce_pairs,
                      bool fast_math,
                      py::object cache_key) {
    if (!plan || buf_is_mps_seq.size() != plan->num_buf_slots()) {
      return false;
    }
    std::vector<uint8_t> buf_is_mps;
    buf_is_mps.reserve(buf_is_mps_seq.size());
    for (const auto& item : buf_is_mps_seq) {
      buf_is_mps.push_back(item.cast<bool>() ? 1u : 0u);
    }

    const uint64_t cur_epoch = jit_disp_->epoch();
    for (const auto& existing : entries_) {
      if (existing.jit_epoch == cur_epoch &&
          existing.cfg_obj.ptr() == cfg_obj.ptr() &&
          existing.expected_buf_is_mps == buf_is_mps) {
        const int ck_eq = (existing.cache_key.ptr() == cache_key.ptr())
                              ? 1
                              : PyObject_RichCompareBool(existing.cache_key.ptr(), cache_key.ptr(), Py_EQ);
        if (ck_eq < 0) {
          PyErr_Clear();
          continue;
        }
        if (ck_eq == 1) {
          const int ak_eq = (existing.autotune_key.ptr() == autotune_key.ptr())
                                ? 1
                                : PyObject_RichCompareBool(existing.autotune_key.ptr(), autotune_key.ptr(), Py_EQ);
          if (ak_eq < 0) {
            PyErr_Clear();
            continue;
          }
          if (ak_eq == 1) {
            return true;
          }
        }
      }
    }

    FastAutotuneEntry e;
    e.cfg_obj = std::move(cfg_obj);
    e.autotune_key = std::move(autotune_key);
    e.expected_buf_is_mps = std::move(buf_is_mps);
    e.plan = std::move(plan);
    e.compiled_kernel = std::move(compiled_kernel);
    e.meta_dict = std::move(meta_dict);
    e.cache_key = std::move(cache_key);
    e.expected_fast_math = fast_math;
    e.jit_epoch = cur_epoch;

    e.key_checks.reserve(key_pairs.size());
    for (const auto& item : key_pairs) {
      py::tuple pair = py::cast<py::tuple>(item);
      if (pair.size() != 2) return false;
      const Py_ssize_t idx = pair[0].cast<Py_ssize_t>();
      if (idx < 0 || idx >= jit_disp_->num_params()) return false;
      ExpectedValue ev;
      if (!ExpectedValue::from_py(idx, pair[1].ptr(), &ev)) return false;
      e.key_checks.push_back(std::move(ev));
    }

    e.cfg_extra.reserve(cfg_extra_pairs.size());
    for (const auto& item : cfg_extra_pairs) {
      py::tuple pair = py::cast<py::tuple>(item);
      if (pair.size() != 2) return false;
      const Py_ssize_t idx = pair[0].cast<Py_ssize_t>();
      if (idx < 0 || idx >= jit_disp_->num_params()) return false;
      e.cfg_extra.push_back(ExtraParamBinding{idx, py::reinterpret_borrow<py::object>(pair[1])});
    }

    e.ce_checks.reserve(ce_pairs.size());
    for (const auto& item : ce_pairs) {
      py::tuple pair = py::cast<py::tuple>(item);
      if (pair.size() != 2) return false;
      const Py_ssize_t idx = pair[0].cast<Py_ssize_t>();
      ExpectedValue ev;
      if (!ExpectedValue::from_py(idx, pair[1].ptr(), &ev)) return false;
      e.ce_checks.push_back(std::move(ev));
    }

    entries_.insert(entries_.begin(), std::move(e));
    return true;
  }

  int try_dispatch(PyObject* grid,
                   PyObject* const* args,
                   Py_ssize_t nargs,
                   PyObject* kwnames,
                   PyObject** out_result) noexcept {
    if (__builtin_expect(entries_.empty() || !jit_disp_->is_env_and_dump_clean(), 0)) {
      return 0;
    }

    const Py_ssize_t n_params = jit_disp_->num_params();
    constexpr Py_ssize_t kStackCap = 64;
    PyObject* stack_bound[kStackCap];
    PyObject* stack_bound_cfg[kStackCap];
    std::vector<PyObject*> heap_bound;
    std::vector<PyObject*> heap_bound_cfg;
    PyObject** bound = stack_bound;
    PyObject** bound_cfg = stack_bound_cfg;
    if (__builtin_expect(n_params > kStackCap, 0)) {
      heap_bound.resize(static_cast<size_t>(n_params));
      heap_bound_cfg.resize(static_cast<size_t>(n_params));
      bound = heap_bound.data();
      bound_cfg = heap_bound_cfg.data();
    }

    ParsedLaunchOpts opts;
    if (__builtin_expect(!jit_disp_->bind_args_and_kwargs(args, nargs, kwnames, bound, &opts), 0)) {
      return 0;
    }
    if (__builtin_expect(opts.has_num_warps || opts.has_num_stages, 0)) {
      return 0;
    }

    const uint64_t cur_epoch = jit_disp_->epoch();
    PyObject* const empty_ptr = jit_disp_->empty_sentinel();

    for (size_t idx = 0; idx < entries_.size(); ++idx) {
      const FastAutotuneEntry& e = entries_[idx];
      if (__builtin_expect(e.jit_epoch != cur_epoch, 0)) {
        continue;
      }
      if (e.expected_fast_math != opts.fast_math) {
        continue;
      }
      bool keys_ok = true;
      for (const auto& kc : e.key_checks) {
        if (!kc.matches(bound[kc.param_idx])) {
          keys_ok = false;
          break;
        }
      }
      if (!keys_ok) {
        continue;
      }

      if (n_params > 0) {
        std::memcpy(bound_cfg, bound, static_cast<size_t>(n_params) * sizeof(PyObject*));
      }
      bool extra_ok = true;
      for (const auto& ex : e.cfg_extra) {
        if (__builtin_expect(ex.param_idx < nargs, 0)) {
          extra_ok = false;
          break;
        }
        bound_cfg[ex.param_idx] = ex.val.ptr();
      }
      if (!extra_ok) {
        continue;
      }
      bool all_bound = true;
      for (Py_ssize_t i = 0; i < n_params; ++i) {
        if (__builtin_expect(bound_cfg[i] == empty_ptr, 0)) {
          all_bound = false;
          break;
        }
      }
      if (!all_bound) {
        continue;
      }

      bool ce_ok = true;
      for (const auto& ce : e.ce_checks) {
        if (!ce.matches(bound_cfg[ce.param_idx])) {
          ce_ok = false;
          break;
        }
      }
      if (!ce_ok) {
        continue;
      }

      const size_t n_before = entries_.size();
      auto plan_ref = e.plan;
      PyObject* compiled = e.compiled_kernel.ptr();
      PyObject* meta = e.meta_dict.ptr();
      PyObject* cfg_ptr = e.cfg_obj.ptr();
      Py_INCREF(compiled);
      Py_INCREF(meta);
      Py_INCREF(cfg_ptr);

      // Copy small expected_buf_is_mps to stack to stay safe if grid(meta) mutates entries_.
      uint8_t mps_stack[32];
      std::vector<uint8_t> mps_heap;
      const uint8_t* mps_ptr = mps_stack;
      const size_t mps_len = e.expected_buf_is_mps.size();
      if (__builtin_expect(mps_len <= sizeof(mps_stack), 1)) {
        if (mps_len > 0) {
          std::memcpy(mps_stack, e.expected_buf_is_mps.data(), mps_len);
        }
      } else {
        mps_heap = e.expected_buf_is_mps;
        mps_ptr = mps_heap.data();
      }

      double gpu_ms = 0.0;
      const int rc = plan_ref->try_launch_raw(
          bound_cfg,
          n_params,
          0,
          0,
          0,
          grid,
          meta,
          opts.wait,
          opts.sync_mps,
          mps_ptr,
          mps_len,
          &gpu_ms);
      Py_DECREF(meta);
      if (rc < 0) {
        Py_DECREF(cfg_ptr);
        Py_DECREF(compiled);
        return -1;
      }
      if (rc == 1) {
        if (!set_compiled_last_gpu_ms(compiled, gpu_ms)) {
          Py_DECREF(cfg_ptr);
          Py_DECREF(compiled);
          return -1;
        }
        if (last_cfg_.ptr() != cfg_ptr) {
          last_cfg_ = py::reinterpret_borrow<py::object>(cfg_ptr);
        }
        Py_DECREF(cfg_ptr);
        if (idx > 0 && jit_disp_->epoch() == cur_epoch && entries_.size() == n_before) {
          std::swap(entries_[0], entries_[idx]);
        }
        *out_result = compiled;
        return 1;
      }
      Py_DECREF(cfg_ptr);
      Py_DECREF(compiled);
      if (jit_disp_->epoch() != cur_epoch || entries_.size() != n_before) {
        return 0;
      }
    }
    return 0;
  }

 private:
  std::shared_ptr<FastJitDispatcher> jit_disp_;
  py::object last_cfg_ = py::none();
  std::vector<FastAutotuneEntry> entries_;
};

// Native CPython vectorcall objects for sub-50ns `kernel[grid](*args, **kwargs)` dispatch.
struct FastGridLauncherObj {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  PyObject* disp_obj;
  FastJitDispatcher* disp;
  PyObject* owner;
  PyObject* grid;
};

struct FastJitFactoryObj {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  PyObject* disp_obj;
  FastJitDispatcher* disp;
};

struct FastAutotuneLauncherObj {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  PyObject* disp_obj;
  FastAutotuneDispatcher* disp;
  PyObject* owner;
  PyObject* grid;
};

struct FastAutotuneFactoryObj {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  PyObject* disp_obj;
  FastAutotuneDispatcher* disp;
};

constexpr size_t kLauncherFreelistCap = 16;
FastGridLauncherObj* g_jit_launcher_freelist[kLauncherFreelistCap];
size_t g_jit_launcher_freelist_len = 0;

FastAutotuneLauncherObj* g_autotune_launcher_freelist[kLauncherFreelistCap];
size_t g_autotune_launcher_freelist_len = 0;

PyTypeObject FastGridLauncherType{};
PyTypeObject FastJitFactoryType{};
PyTypeObject FastAutotuneLauncherType{};
PyTypeObject FastAutotuneFactoryType{};

void fast_grid_launcher_dealloc(PyObject* self_obj) {
  auto* self = reinterpret_cast<FastGridLauncherObj*>(self_obj);
  Py_XDECREF(self->disp_obj);
  Py_XDECREF(self->owner);
  Py_XDECREF(self->grid);
  self->disp_obj = nullptr;
  self->disp = nullptr;
  self->owner = nullptr;
  self->grid = nullptr;
  if (g_jit_launcher_freelist_len < kLauncherFreelistCap) {
    g_jit_launcher_freelist[g_jit_launcher_freelist_len++] = self;
  } else {
    PyObject_Del(self_obj);
  }
}

PyObject* fast_grid_launcher_vectorcall(PyObject* self_obj,
                                        PyObject* const* args,
                                        size_t nargsf,
                                        PyObject* kwnames) {
  auto* self = reinterpret_cast<FastGridLauncherObj*>(self_obj);
  const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  PyObject* result = nullptr;
  const int rc = self->disp->try_dispatch(self->grid, args, nargs, kwnames, &result);
  if (__builtin_expect(rc == 1, 1)) {
    return result;
  }
  if (__builtin_expect(rc < 0, 0)) {
    return nullptr;
  }
  return call_python_fallback(self->owner, get_tensor_attr_ids().launch_slow, self->grid, args, nargs, kwnames);
}

void fast_jit_factory_dealloc(PyObject* self_obj) {
  auto* self = reinterpret_cast<FastJitFactoryObj*>(self_obj);
  Py_XDECREF(self->disp_obj);
  self->disp_obj = nullptr;
  self->disp = nullptr;
  PyObject_Del(self_obj);
}

PyObject* fast_jit_factory_vectorcall(PyObject* self_obj,
                                      PyObject* const* args,
                                      size_t nargsf,
                                      PyObject* kwnames) {
  if (__builtin_expect(kwnames != nullptr || PyVectorcall_NARGS(nargsf) != 2, 0)) {
    PyErr_SetString(PyExc_TypeError, "FastJitFactory expects exactly 2 positional arguments (owner, grid)");
    return nullptr;
  }
  auto* factory = reinterpret_cast<FastJitFactoryObj*>(self_obj);
  FastGridLauncherObj* obj = nullptr;
  if (__builtin_expect(g_jit_launcher_freelist_len > 0, 1)) {
    obj = g_jit_launcher_freelist[--g_jit_launcher_freelist_len];
    Py_SET_REFCNT(obj, 1);
  } else {
    obj = PyObject_New(FastGridLauncherObj, &FastGridLauncherType);
    if (!obj) return nullptr;
    obj->vectorcall = fast_grid_launcher_vectorcall;
  }
  obj->disp_obj = factory->disp_obj;
  Py_INCREF(obj->disp_obj);
  obj->disp = factory->disp;
  obj->owner = args[0];
  Py_INCREF(obj->owner);
  obj->grid = args[1];
  Py_INCREF(obj->grid);
  return reinterpret_cast<PyObject*>(obj);
}

void fast_autotune_launcher_dealloc(PyObject* self_obj) {
  auto* self = reinterpret_cast<FastAutotuneLauncherObj*>(self_obj);
  Py_XDECREF(self->disp_obj);
  Py_XDECREF(self->owner);
  Py_XDECREF(self->grid);
  self->disp_obj = nullptr;
  self->disp = nullptr;
  self->owner = nullptr;
  self->grid = nullptr;
  if (g_autotune_launcher_freelist_len < kLauncherFreelistCap) {
    g_autotune_launcher_freelist[g_autotune_launcher_freelist_len++] = self;
  } else {
    PyObject_Del(self_obj);
  }
}

PyObject* fast_autotune_launcher_vectorcall(PyObject* self_obj,
                                            PyObject* const* args,
                                            size_t nargsf,
                                            PyObject* kwnames) {
  auto* self = reinterpret_cast<FastAutotuneLauncherObj*>(self_obj);
  const Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  PyObject* result = nullptr;
  const int rc = self->disp->try_dispatch(self->grid, args, nargs, kwnames, &result);
  if (__builtin_expect(rc == 1, 1)) {
    return result;
  }
  if (__builtin_expect(rc < 0, 0)) {
    return nullptr;
  }
  return call_python_fallback(self->owner, get_tensor_attr_ids().run_slow, self->grid, args, nargs, kwnames);
}

void fast_autotune_factory_dealloc(PyObject* self_obj) {
  auto* self = reinterpret_cast<FastAutotuneFactoryObj*>(self_obj);
  Py_XDECREF(self->disp_obj);
  self->disp_obj = nullptr;
  self->disp = nullptr;
  PyObject_Del(self_obj);
}

PyObject* fast_autotune_factory_vectorcall(PyObject* self_obj,
                                           PyObject* const* args,
                                           size_t nargsf,
                                           PyObject* kwnames) {
  if (__builtin_expect(kwnames != nullptr || PyVectorcall_NARGS(nargsf) != 2, 0)) {
    PyErr_SetString(PyExc_TypeError, "FastAutotuneFactory expects exactly 2 positional arguments (owner, grid)");
    return nullptr;
  }
  auto* factory = reinterpret_cast<FastAutotuneFactoryObj*>(self_obj);
  FastAutotuneLauncherObj* obj = nullptr;
  if (__builtin_expect(g_autotune_launcher_freelist_len > 0, 1)) {
    obj = g_autotune_launcher_freelist[--g_autotune_launcher_freelist_len];
    Py_SET_REFCNT(obj, 1);
  } else {
    obj = PyObject_New(FastAutotuneLauncherObj, &FastAutotuneLauncherType);
    if (!obj) return nullptr;
    obj->vectorcall = fast_autotune_launcher_vectorcall;
  }
  obj->disp_obj = factory->disp_obj;
  Py_INCREF(obj->disp_obj);
  obj->disp = factory->disp;
  obj->owner = args[0];
  Py_INCREF(obj->owner);
  obj->grid = args[1];
  Py_INCREF(obj->grid);
  return reinterpret_cast<PyObject*>(obj);
}

bool init_fast_launcher_types() {
  static bool initialized = false;
  if (initialized) return true;

  Py_SET_REFCNT(&FastGridLauncherType, 1);
  Py_SET_TYPE(&FastGridLauncherType, &PyType_Type);
  FastGridLauncherType.tp_name = "m1triton._C._FastGridLauncher";
  FastGridLauncherType.tp_basicsize = sizeof(FastGridLauncherObj);
  FastGridLauncherType.tp_dealloc = fast_grid_launcher_dealloc;
  FastGridLauncherType.tp_vectorcall_offset = offsetof(FastGridLauncherObj, vectorcall);
  FastGridLauncherType.tp_call = PyVectorcall_Call;
  FastGridLauncherType.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL;
  if (PyType_Ready(&FastGridLauncherType) < 0) return false;

  Py_SET_REFCNT(&FastJitFactoryType, 1);
  Py_SET_TYPE(&FastJitFactoryType, &PyType_Type);
  FastJitFactoryType.tp_name = "m1triton._C._FastJitFactory";
  FastJitFactoryType.tp_basicsize = sizeof(FastJitFactoryObj);
  FastJitFactoryType.tp_dealloc = fast_jit_factory_dealloc;
  FastJitFactoryType.tp_vectorcall_offset = offsetof(FastJitFactoryObj, vectorcall);
  FastJitFactoryType.tp_call = PyVectorcall_Call;
  FastJitFactoryType.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL;
  if (PyType_Ready(&FastJitFactoryType) < 0) return false;

  Py_SET_REFCNT(&FastAutotuneLauncherType, 1);
  Py_SET_TYPE(&FastAutotuneLauncherType, &PyType_Type);
  FastAutotuneLauncherType.tp_name = "m1triton._C._FastAutotuneLauncher";
  FastAutotuneLauncherType.tp_basicsize = sizeof(FastAutotuneLauncherObj);
  FastAutotuneLauncherType.tp_dealloc = fast_autotune_launcher_dealloc;
  FastAutotuneLauncherType.tp_vectorcall_offset = offsetof(FastAutotuneLauncherObj, vectorcall);
  FastAutotuneLauncherType.tp_call = PyVectorcall_Call;
  FastAutotuneLauncherType.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL;
  if (PyType_Ready(&FastAutotuneLauncherType) < 0) return false;

  Py_SET_REFCNT(&FastAutotuneFactoryType, 1);
  Py_SET_TYPE(&FastAutotuneFactoryType, &PyType_Type);
  FastAutotuneFactoryType.tp_name = "m1triton._C._FastAutotuneFactory";
  FastAutotuneFactoryType.tp_basicsize = sizeof(FastAutotuneFactoryObj);
  FastAutotuneFactoryType.tp_dealloc = fast_autotune_factory_dealloc;
  FastAutotuneFactoryType.tp_vectorcall_offset = offsetof(FastAutotuneFactoryObj, vectorcall);
  FastAutotuneFactoryType.tp_call = PyVectorcall_Call;
  FastAutotuneFactoryType.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL;
  if (PyType_Ready(&FastAutotuneFactoryType) < 0) return false;

  initialized = true;
  return true;
}

PyObject* create_fast_jit_factory(PyObject* disp_pyobj, FastJitDispatcher* disp) {
  auto* obj = PyObject_New(FastJitFactoryObj, &FastJitFactoryType);
  if (!obj) return nullptr;
  obj->vectorcall = fast_jit_factory_vectorcall;
  obj->disp_obj = disp_pyobj;
  Py_INCREF(obj->disp_obj);
  obj->disp = disp;
  return reinterpret_cast<PyObject*>(obj);
}

PyObject* create_fast_autotune_factory(PyObject* disp_pyobj, FastAutotuneDispatcher* disp) {
  auto* obj = PyObject_New(FastAutotuneFactoryObj, &FastAutotuneFactoryType);
  if (!obj) return nullptr;
  obj->vectorcall = fast_autotune_factory_vectorcall;
  obj->disp_obj = disp_pyobj;
  Py_INCREF(obj->disp_obj);
  obj->disp = disp;
  return reinterpret_cast<PyObject*>(obj);
}

PyObject* py_fast_synchronize(PyObject*, PyObject*) {
  Py_BEGIN_ALLOW_THREADS
  tenon::m1::runtime::MetalRuntime::instance().synchronize();
  Py_END_ALLOW_THREADS
  Py_RETURN_NONE;
}

PyMethodDef kSyncMethodDef = {
    "synchronize",
    py_fast_synchronize,
    METH_NOARGS,
    "Wait for pending Metal command buffers to complete",
};

void write_py_stderr(const std::string& text) {
  py::module_::import("sys").attr("stderr").attr("write")(text);
}

tenon::m1::CompiledMSL invoke_compile_mlir_to_msl(
    const std::string& mlir_text,
    const tenon::m1::CompileOptions& opts) {
  auto result = tenon::m1::compile_mlir_to_msl(mlir_text, opts);
  if (opts.dump_ir) {
    std::ostringstream os;
    if (!result.pre_ir.empty()) {
      os << "=== Tenon M1 Pre-Pass IR ===\n" << result.pre_ir << "\n";
    }
    if (!result.post_ir.empty()) {
      os << "=== Tenon M1 Post-Pass IR ===\n" << result.post_ir << "\n";
    }
    const std::string ir_dump = os.str();
    if (!ir_dump.empty()) {
      write_py_stderr(ir_dump);
    }
  }
  if (opts.dump_msl && result.ok && !result.msl_source.empty()) {
    std::ostringstream os;
    os << "=== Tenon M1 Generated MSL (" << result.launch_spec.entry_name << ") ===\n"
       << result.msl_source << "\n";
    write_py_stderr(os.str());
  }
  return result;
}

}  // namespace

PYBIND11_MODULE(_C, m) {
  m.doc() = "Tenon M1 MLIR compiler pipeline and Metal runtime bindings";

  py::enum_<tenon::m1::ScalarDType>(m, "ScalarDType")
      .value("F32", tenon::m1::ScalarDType::F32)
      .value("F16", tenon::m1::ScalarDType::F16)
      .value("I32", tenon::m1::ScalarDType::I32)
      .value("U32", tenon::m1::ScalarDType::U32)
      .value("I64", tenon::m1::ScalarDType::I64)
      .value("Bool", tenon::m1::ScalarDType::Bool);

  py::class_<tenon::m1::ParamSlot>(m, "ParamSlot")
      .def(py::init<>())
      .def_readwrite("param_index", &tenon::m1::ParamSlot::param_index)
      .def_readwrite("buffer_index", &tenon::m1::ParamSlot::buffer_index)
      .def_readwrite("name", &tenon::m1::ParamSlot::name)
      .def_readwrite("is_pointer", &tenon::m1::ParamSlot::is_pointer)
      .def_readwrite("writable", &tenon::m1::ParamSlot::writable)
      .def_readwrite("dtype", &tenon::m1::ParamSlot::dtype);

  py::class_<tenon::m1::LaunchSpec>(m, "LaunchSpec")
      .def(py::init<>())
      .def_readwrite("entry_name", &tenon::m1::LaunchSpec::entry_name)
      .def_readwrite("tg_x", &tenon::m1::LaunchSpec::tg_x)
      .def_readwrite("tg_y", &tenon::m1::LaunchSpec::tg_y)
      .def_readwrite("tg_z", &tenon::m1::LaunchSpec::tg_z)
      .def_readwrite("threadgroup_mem_bytes", &tenon::m1::LaunchSpec::threadgroup_mem_bytes)
      .def_readwrite("vec_width", &tenon::m1::LaunchSpec::vec_width)
      .def_readwrite("fast_math", &tenon::m1::LaunchSpec::fast_math)
      .def_readwrite("param_slots", &tenon::m1::LaunchSpec::param_slots);

  py::class_<tenon::m1::CompiledMSL>(m, "CompiledMSL")
      .def(py::init<>())
      .def_readonly("ok", &tenon::m1::CompiledMSL::ok)
      .def_readonly("msl_source", &tenon::m1::CompiledMSL::msl_source)
      .def_readonly("launch_spec", &tenon::m1::CompiledMSL::launch_spec)
      .def_readonly("pre_ir", &tenon::m1::CompiledMSL::pre_ir)
      .def_readonly("post_ir", &tenon::m1::CompiledMSL::post_ir)
      .def_readonly("telemetry_json", &tenon::m1::CompiledMSL::telemetry_json)
      .def_readonly("error", &tenon::m1::CompiledMSL::error);

  py::class_<tenon::m1::CompileOptions>(m, "CompileOptions")
      .def(py::init<>())
      .def_readwrite("verify_ir", &tenon::m1::CompileOptions::verify_ir)
      .def_readwrite("dump_ir", &tenon::m1::CompileOptions::dump_ir)
      .def_readwrite("dump_msl", &tenon::m1::CompileOptions::dump_msl)
      .def_readwrite("fast_math", &tenon::m1::CompileOptions::fast_math)
      .def_readwrite("target", &tenon::m1::CompileOptions::target)
      .def_readwrite("pass_overrides", &tenon::m1::CompileOptions::pass_overrides);

  py::class_<tenon::m1::M1TargetInfo>(m, "TargetSpec")
      .def(py::init<>())
      .def_static("apple_m1_max", &tenon::m1::M1TargetInfo::apple_m1_max)
      .def_readonly("name", &tenon::m1::M1TargetInfo::name)
      .def_readonly("simd_width", &tenon::m1::M1TargetInfo::simd_width)
      .def_readonly("max_threads_per_threadgroup", &tenon::m1::M1TargetInfo::max_threads_per_threadgroup)
      .def_readonly("max_threadgroup_memory_bytes", &tenon::m1::M1TargetInfo::max_threadgroup_memory_bytes)
      .def_readonly("occupancy_cliff_bytes", &tenon::m1::M1TargetInfo::occupancy_cliff_bytes)
      .def_readonly("num_gpu_cores", &tenon::m1::M1TargetInfo::num_gpu_cores)
      .def("fits_threadgroup_memory", &tenon::m1::M1TargetInfo::fits_threadgroup_memory, py::arg("bytes"));

  m.def(
      "compile_mlir_to_msl",
      [](const std::string& mlir_text,
         bool verify_ir,
         bool dump_ir,
         bool dump_msl,
         bool fast_math,
         const std::string& target,
         const std::string& pass_overrides) {
        tenon::m1::CompileOptions opts;
        opts.verify_ir = verify_ir;
        opts.dump_ir = dump_ir;
        opts.dump_msl = dump_msl;
        opts.fast_math = fast_math;
        opts.target = target;
        opts.pass_overrides = pass_overrides;
        return invoke_compile_mlir_to_msl(mlir_text, opts);
      },
      py::arg("mlir_text"),
      py::arg("verify_ir") = true,
      py::arg("dump_ir") = false,
      py::arg("dump_msl") = false,
      py::arg("fast_math") = false,
      py::arg("target") = "m1",
      py::arg("pass_overrides") = "");

  m.def(
      "compile_mlir_to_msl",
      [](const std::string& mlir_text, const tenon::m1::CompileOptions& options) {
        return invoke_compile_mlir_to_msl(mlir_text, options);
      },
      py::arg("mlir_text"),
      py::arg("options"));

  py::class_<tenon::m1::runtime::DeviceInfo>(m, "DeviceInfo")
      .def_readonly("name", &tenon::m1::runtime::DeviceInfo::name)
      .def_readonly("max_threads_per_threadgroup", &tenon::m1::runtime::DeviceInfo::max_threads_per_threadgroup)
      .def_readonly("max_threadgroup_memory_bytes", &tenon::m1::runtime::DeviceInfo::max_threadgroup_memory_bytes)
      .def_readonly("recommended_max_working_set_bytes",
                    &tenon::m1::runtime::DeviceInfo::recommended_max_working_set_bytes)
      .def_readonly("has_unified_memory", &tenon::m1::runtime::DeviceInfo::has_unified_memory)
      .def_readonly("supports_metal3", &tenon::m1::runtime::DeviceInfo::supports_metal3)
      .def_readonly("supports_indirect_command_buffers",
                    &tenon::m1::runtime::DeviceInfo::supports_indirect_command_buffers)
      .def_readonly("available", &tenon::m1::runtime::DeviceInfo::available);

  py::class_<tenon::m1::runtime::BufferArg>(m, "BufferArg")
      .def(py::init<>())
      .def_readwrite("handle", &tenon::m1::runtime::BufferArg::handle)
      .def_readwrite("byte_offset", &tenon::m1::runtime::BufferArg::byte_offset)
      .def_readwrite("nbytes", &tenon::m1::runtime::BufferArg::nbytes)
      .def_readwrite("index", &tenon::m1::runtime::BufferArg::index)
      .def_readwrite("is_metal_buffer", &tenon::m1::runtime::BufferArg::is_metal_buffer)
      .def_readwrite("writable", &tenon::m1::runtime::BufferArg::writable);

  py::class_<tenon::m1::runtime::ScalarArg>(m, "ScalarArg")
      .def(py::init<>())
      .def_readwrite("index", &tenon::m1::runtime::ScalarArg::index)
      .def_readwrite("bytes", &tenon::m1::runtime::ScalarArg::bytes);

  py::class_<tenon::m1::runtime::LaunchConfig>(m, "LaunchConfig")
      .def(py::init<>())
      .def_readwrite("grid_x", &tenon::m1::runtime::LaunchConfig::grid_x)
      .def_readwrite("grid_y", &tenon::m1::runtime::LaunchConfig::grid_y)
      .def_readwrite("grid_z", &tenon::m1::runtime::LaunchConfig::grid_z)
      .def_readwrite("tg_x", &tenon::m1::runtime::LaunchConfig::tg_x)
      .def_readwrite("tg_y", &tenon::m1::runtime::LaunchConfig::tg_y)
      .def_readwrite("tg_z", &tenon::m1::runtime::LaunchConfig::tg_z)
      .def_readwrite("threadgroup_mem_bytes", &tenon::m1::runtime::LaunchConfig::threadgroup_mem_bytes)
      .def_readwrite("wait", &tenon::m1::runtime::LaunchConfig::wait);

  py::class_<tenon::m1::runtime::PatchGuardConfig>(m, "PatchGuardConfig")
      .def(py::init<>())
      .def_readwrite("enabled", &tenon::m1::runtime::PatchGuardConfig::enabled)
      .def_readwrite("expected_num_buffers", &tenon::m1::runtime::PatchGuardConfig::expected_num_buffers)
      .def_readwrite("expected_num_scalars", &tenon::m1::runtime::PatchGuardConfig::expected_num_scalars)
      .def_readwrite("align16_buffer_mask", &tenon::m1::runtime::PatchGuardConfig::align16_buffer_mask)
      .def_readwrite("static_tg_mem_bytes", &tenon::m1::runtime::PatchGuardConfig::static_tg_mem_bytes)
      .def_readwrite("max_tg_mem_bytes", &tenon::m1::runtime::PatchGuardConfig::max_tg_mem_bytes)
      .def_readwrite("require_k_scalar_idx", &tenon::m1::runtime::PatchGuardConfig::require_k_scalar_idx)
      .def_readwrite("require_k_mult", &tenon::m1::runtime::PatchGuardConfig::require_k_mult);

  m.def("device_info", []() { return tenon::m1::runtime::MetalRuntime::instance().device_info(); });
  m.def("get_dispatch_count", []() { return tenon::m1::runtime::MetalRuntime::instance().dispatch_count(); });
  m.def("reset_dispatch_count", []() { tenon::m1::runtime::MetalRuntime::instance().reset_dispatch_count(); });
  m.def("get_last_kernel_name", []() { return tenon::m1::runtime::MetalRuntime::instance().last_kernel_name(); });
  if (PyObject* sync_fn = PyCFunction_NewEx(&kSyncMethodDef, nullptr, nullptr)) {
    if (PyModule_AddObject(m.ptr(), "synchronize", sync_fn) < 0) {
      Py_DECREF(sync_fn);
      throw py::error_already_set();
    }
  } else {
    throw py::error_already_set();
  }

  m.def(
      "compile_kernel",
      [](const std::string& cache_key, const std::string& src, const std::string& fn, bool fast_math) {
        std::string err;
        uint64_t kid = tenon::m1::runtime::MetalRuntime::instance().compile_kernel(
            cache_key, src, fn, fast_math, &err);
        if (kid == 0) {
          throw std::runtime_error(err);
        }
        return kid;
      },
      py::arg("cache_key"),
      py::arg("msl_source"),
      py::arg("fn_name"),
      py::arg("fast_math") = false);

  m.def(
      "launch_kernel",
      [](uint64_t kid,
         const std::vector<tenon::m1::runtime::BufferArg>& buffers,
         const std::vector<tenon::m1::runtime::ScalarArg>& scalars,
         const tenon::m1::runtime::LaunchConfig& cfg) {
        std::string err;
        double gpu_ms = 0.0;
        if (cfg.wait) {
          py::gil_scoped_release release;
          gpu_ms = tenon::m1::runtime::MetalRuntime::instance().launch_kernel(
              kid, buffers, scalars, cfg, &err);
        } else {
          gpu_ms = tenon::m1::runtime::MetalRuntime::instance().launch_kernel(
              kid, buffers, scalars, cfg, &err);
        }
        if (gpu_ms < 0.0) {
          throw std::runtime_error(err);
        }
        return gpu_ms;
      },
      py::arg("kernel_id"),
      py::arg("buffers"),
      py::arg("scalars"),
      py::arg("cfg"));

  if (!init_fast_launcher_types()) {
    throw py::error_already_set();
  }

  py::class_<FastLaunchPlan, std::shared_ptr<FastLaunchPlan>>(m, "FastLaunchPlan")
      .def(py::init<uint64_t,
                    uint32_t,
                    uint32_t,
                    uint32_t,
                    uint32_t,
                    const py::sequence&,
                    const py::sequence&,
                    py::object,
                    py::object>(),
           py::arg("kernel_id"),
           py::arg("tg_x"),
           py::arg("tg_y"),
           py::arg("tg_z"),
           py::arg("tg_mem_bytes"),
           py::arg("buf_specs"),
           py::arg("scalar_specs"),
           py::arg("tensor_type"),
           py::arg("sync_mps_fn"))
      .def("try_launch",
           &FastLaunchPlan::try_launch,
           py::arg("bound_vals"),
           py::arg("grid_x"),
           py::arg("grid_y"),
           py::arg("grid_z"),
           py::arg("wait"),
           py::arg("sync_mps"));

  py::class_<FastJitDispatcher, std::shared_ptr<FastJitDispatcher>>(m, "FastJitDispatcher")
      .def(py::init<Py_ssize_t,
                    const py::dict&,
                    const py::sequence&,
                    py::object,
                    bool,
                    bool,
                    bool>(),
           py::arg("num_params"),
           py::arg("param_index"),
           py::arg("default_vals"),
           py::arg("empty_sentinel"),
           py::arg("default_fast_math"),
           py::arg("dump_ir"),
           py::arg("dump_msl"))
      .def("set_dump_flags", &FastJitDispatcher::set_dump_flags, py::arg("dump_ir"), py::arg("dump_msl"))
      .def("clear", &FastJitDispatcher::clear)
      .def("register_entry",
           &FastJitDispatcher::register_entry,
           py::arg("plan"),
           py::arg("compiled_kernel"),
           py::arg("meta_dict"),
           py::arg("ce_pairs"),
           py::arg("fast_math"),
           py::arg("num_warps"),
           py::arg("num_stages"),
           py::arg("cache_key"))
      .def("make_factory", [](py::object self) {
        auto* disp = self.cast<FastJitDispatcher*>();
        PyObject* fac = create_fast_jit_factory(self.ptr(), disp);
        if (!fac) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(fac);
      });

  py::class_<FastAutotuneDispatcher, std::shared_ptr<FastAutotuneDispatcher>>(m, "FastAutotuneDispatcher")
      .def(py::init<std::shared_ptr<FastJitDispatcher>>(), py::arg("jit_dispatcher"))
      .def("clear", &FastAutotuneDispatcher::clear)
      .def("set_best_config", &FastAutotuneDispatcher::set_best_config, py::arg("cfg"))
      .def("get_best_config", &FastAutotuneDispatcher::get_best_config)
      .def("register_entry",
           &FastAutotuneDispatcher::register_entry,
           py::arg("cfg_obj"),
           py::arg("autotune_key"),
           py::arg("key_pairs"),
           py::arg("cfg_extra_pairs"),
           py::arg("buf_is_mps"),
           py::arg("plan"),
           py::arg("compiled_kernel"),
           py::arg("meta_dict"),
           py::arg("ce_pairs"),
           py::arg("fast_math"),
           py::arg("cache_key"))
      .def("make_factory", [](py::object self) {
        auto* disp = self.cast<FastAutotuneDispatcher*>();
        PyObject* fac = create_fast_autotune_factory(self.ptr(), disp);
        if (!fac) throw py::error_already_set();
        return py::reinterpret_steal<py::object>(fac);
      });

  m.def(
      "launch_kernel_packed",
      [](uint64_t kid,
         const py::list& buf_items,
         const py::list& scalar_items,
         uint32_t gx,
         uint32_t gy,
         uint32_t gz,
         uint32_t tx,
         uint32_t ty,
         uint32_t tz,
         uint32_t tg_mem,
         bool wait) {
        PyObject* buf_list = buf_items.ptr();
        PyObject* scal_list = scalar_items.ptr();
        const Py_ssize_t n_bufs = PyList_GET_SIZE(buf_list);
        const Py_ssize_t n_scals = PyList_GET_SIZE(scal_list);

        ScratchGuard guard;
        ScratchLaunchArgs& scratch = *guard.active;
        scratch.reset_for(static_cast<size_t>(n_bufs), static_cast<size_t>(n_scals));

        for (Py_ssize_t i = 0; i < n_bufs; ++i) {
          PyObject* item = PyList_GET_ITEM(buf_list, i);
          if (!PyTuple_Check(item)) {
            throw py::type_error("launch_kernel_packed: buf_items elements must be 6-tuples");
          }
          if (PyTuple_GET_SIZE(item) != 6) {
            throw py::value_error("launch_kernel_packed: buf_items tuple must have length 6");
          }
          tenon::m1::runtime::BufferArg b;
          b.handle = static_cast<uintptr_t>(PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(item, 0)));
          b.byte_offset = static_cast<uint64_t>(PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(item, 1)));
          b.nbytes = static_cast<uint64_t>(PyLong_AsUnsignedLongLong(PyTuple_GET_ITEM(item, 2)));
          b.index = static_cast<uint32_t>(PyLong_AsUnsignedLong(PyTuple_GET_ITEM(item, 3)));
          const int is_mtl = PyObject_IsTrue(PyTuple_GET_ITEM(item, 4));
          const int is_wr = PyObject_IsTrue(PyTuple_GET_ITEM(item, 5));
          if (PyErr_Occurred() || is_mtl < 0 || is_wr < 0) {
            throw py::error_already_set();
          }
          b.is_metal_buffer = (is_mtl != 0);
          b.writable = (is_wr != 0);
          scratch.buffers.push_back(b);
        }

        for (Py_ssize_t i = 0; i < n_scals; ++i) {
          PyObject* item = PyList_GET_ITEM(scal_list, i);
          if (!PyTuple_Check(item)) {
            throw py::type_error("launch_kernel_packed: scalar_items elements must be 3-tuples");
          }
          if (PyTuple_GET_SIZE(item) != 3) {
            throw py::value_error("launch_kernel_packed: scalar_items tuple must have length 3");
          }
          auto& s = scratch.scalars[static_cast<size_t>(i)];
          s.index = static_cast<uint32_t>(PyLong_AsUnsignedLong(PyTuple_GET_ITEM(item, 0)));
          const long kind = PyLong_AsLong(PyTuple_GET_ITEM(item, 1));
          if (PyErr_Occurred()) {
            throw py::error_already_set();
          }
          PyObject* val_obj = PyTuple_GET_ITEM(item, 2);
          if (kind == 0) {
            const int32_t v = static_cast<int32_t>(PyLong_AsLongLong(val_obj));
            if (PyErr_Occurred()) throw py::error_already_set();
            s.bytes.resize(sizeof(v));
            std::memcpy(s.bytes.data(), &v, sizeof(v));
          } else if (kind == 1) {
            const uint32_t v = static_cast<uint32_t>(PyLong_AsUnsignedLongLong(val_obj));
            if (PyErr_Occurred()) throw py::error_already_set();
            s.bytes.resize(sizeof(v));
            std::memcpy(s.bytes.data(), &v, sizeof(v));
          } else if (kind == 2) {
            const int64_t v = static_cast<int64_t>(PyLong_AsLongLong(val_obj));
            if (PyErr_Occurred()) throw py::error_already_set();
            s.bytes.resize(sizeof(v));
            std::memcpy(s.bytes.data(), &v, sizeof(v));
          } else if (kind == 3) {
            const uint64_t v = static_cast<uint64_t>(PyLong_AsUnsignedLongLong(val_obj));
            if (PyErr_Occurred()) throw py::error_already_set();
            s.bytes.resize(sizeof(v));
            std::memcpy(s.bytes.data(), &v, sizeof(v));
          } else if (kind == 4) {
            const float v = static_cast<float>(PyFloat_AsDouble(val_obj));
            if (PyErr_Occurred()) throw py::error_already_set();
            s.bytes.resize(sizeof(v));
            std::memcpy(s.bytes.data(), &v, sizeof(v));
          } else if (kind == 5) {
            if (!PyBytes_Check(val_obj)) {
              throw py::type_error("launch_kernel_packed: f16 scalar payload must be bytes");
            }
            const char* data = PyBytes_AS_STRING(val_obj);
            const Py_ssize_t len = PyBytes_GET_SIZE(val_obj);
            s.bytes.assign(reinterpret_cast<const uint8_t*>(data),
                           reinterpret_cast<const uint8_t*>(data) + len);
          } else if (kind == 6) {
            const int bval = PyObject_IsTrue(val_obj);
            if (bval < 0) throw py::error_already_set();
            s.bytes.push_back(bval ? 1u : 0u);
          } else {
            throw std::runtime_error("Unsupported packed scalar kind");
          }
        }

        tenon::m1::runtime::LaunchConfig cfg;
        cfg.grid_x = gx;
        cfg.grid_y = gy;
        cfg.grid_z = gz;
        cfg.tg_x = tx;
        cfg.tg_y = ty;
        cfg.tg_z = tz;
        cfg.threadgroup_mem_bytes = tg_mem;
        cfg.wait = wait;
        std::string err;
        double gpu_ms = 0.0;
        if (wait) {
          py::gil_scoped_release release;
          gpu_ms = tenon::m1::runtime::MetalRuntime::instance().launch_kernel(
              kid, scratch.buffers, scratch.scalars, cfg, &err);
        } else {
          gpu_ms = tenon::m1::runtime::MetalRuntime::instance().launch_kernel(
              kid, scratch.buffers, scratch.scalars, cfg, &err);
        }
        if (gpu_ms < 0.0) {
          throw std::runtime_error(err);
        }
        return gpu_ms;
      });

  m.def(
      "kernel_max_threads_per_threadgroup",
      [](uint64_t kernel_id) {
        return tenon::m1::runtime::MetalRuntime::instance().kernel_max_threads_per_threadgroup(kernel_id);
      },
      py::arg("kernel_id"));

  m.def(
      "kernel_supports_icb",
      [](uint64_t kernel_id) {
        return tenon::m1::runtime::MetalRuntime::instance().kernel_supports_icb(kernel_id);
      },
      py::arg("kernel_id"));

  m.def(
      "set_kernel_patch_guard",
      [](uint64_t kernel_id, const tenon::m1::runtime::PatchGuardConfig& guard) {
        std::string err;
        if (!tenon::m1::runtime::MetalRuntime::instance().set_kernel_patch_guard(kernel_id, guard, &err)) {
          throw std::runtime_error(err);
        }
        return true;
      },
      py::arg("kernel_id"),
      py::arg("guard"));

  m.def(
      "benchmark_patch_guard_ns",
      [](uint64_t kernel_id,
         const std::vector<tenon::m1::runtime::BufferArg>& buffers,
         const std::vector<tenon::m1::runtime::ScalarArg>& scalars,
         const tenon::m1::runtime::LaunchConfig& cfg,
         uint64_t iters) {
        double ns = tenon::m1::runtime::MetalRuntime::instance().benchmark_patch_guard_ns(
            kernel_id, buffers, scalars, cfg, iters);
        if (ns < 0.0) {
          throw std::runtime_error("Invalid compiled Metal kernel id");
        }
        return ns;
      },
      py::arg("kernel_id"),
      py::arg("buffers"),
      py::arg("scalars"),
      py::arg("cfg"),
      py::arg("iters") = uint64_t{100000});

  m.def("begin_batch", []() {
    std::string err;
    if (!tenon::m1::runtime::MetalRuntime::instance().begin_batch(&err)) {
      throw std::runtime_error(err);
    }
  });

  m.def(
      "end_batch",
      [](bool wait) {
        std::string err;
        double gpu_ms = tenon::m1::runtime::MetalRuntime::instance().end_batch(wait, &err);
        if (gpu_ms < 0.0) {
          throw std::runtime_error(err);
        }
        return gpu_ms;
      },
      py::arg("wait") = true);

  m.def("abort_batch", []() { tenon::m1::runtime::MetalRuntime::instance().abort_batch(); });
  m.def("in_batch", []() { return tenon::m1::runtime::MetalRuntime::instance().in_batch(); });

  m.def("begin_graph_capture", []() {
    std::string err;
    if (!tenon::m1::runtime::MetalRuntime::instance().begin_graph_capture(&err)) {
      throw std::runtime_error(err);
    }
  });

  m.def("end_graph_capture", []() {
    std::string err;
    uint64_t gid = tenon::m1::runtime::MetalRuntime::instance().end_graph_capture(&err);
    if (gid == 0) {
      throw std::runtime_error(err);
    }
    return gid;
  });

  m.def("abort_graph_capture", []() { tenon::m1::runtime::MetalRuntime::instance().abort_graph_capture(); });
  m.def("in_graph_capture", []() { return tenon::m1::runtime::MetalRuntime::instance().in_graph_capture(); });

  m.def(
      "replay_graph",
      [](uint64_t graph_id, bool wait) {
        std::string err;
        double gpu_ms = tenon::m1::runtime::MetalRuntime::instance().replay_graph(graph_id, wait, &err);
        if (gpu_ms < 0.0) {
          throw std::runtime_error(err);
        }
        return gpu_ms;
      },
      py::arg("graph_id"),
      py::arg("wait") = true);

  m.def(
      "destroy_graph",
      [](uint64_t graph_id) { tenon::m1::runtime::MetalRuntime::instance().destroy_graph(graph_id); },
      py::arg("graph_id"));

  m.def(
      "graph_command_count",
      [](uint64_t graph_id) { return tenon::m1::runtime::MetalRuntime::instance().graph_command_count(graph_id); },
      py::arg("graph_id"));

  m.def(
      "compile_msl_smoke",
      [](const std::string& src, const std::string& fn) {
        std::string err;
        bool ok = tenon::m1::runtime::MetalRuntime::instance().compile_msl_smoke(src, fn, &err);
        if (!ok) {
          throw std::runtime_error(err);
        }
        return true;
      },
      py::arg("msl_source"),
      py::arg("fn_name"));
}
