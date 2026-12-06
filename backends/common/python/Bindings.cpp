//===----------------------------------------------------------------------===//
// Copyright 2026 Leandro Lacerda Campos
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// Python bindings for native GPU execution backends.
//
//===----------------------------------------------------------------------===//

#include "Context.hpp"

#include <pybind11/native_enum.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <vector>

#ifndef GPU_LIBM_BENCH_PYTHON_MODULE
#error "GPU_LIBM_BENCH_PYTHON_MODULE must be defined"
#endif

namespace py = pybind11;

using namespace gpu_libm_bench;
using namespace gpu_libm_bench::GPU_LIBM_BENCH_BACKEND;

[[noreturn]] static void raiseError(const Error &Failure) {
  if (Failure.Kind == ErrorKind::InvalidArgument)
    throw py::value_error(Failure.Message);

  if (Failure.Kind == ErrorKind::NotImplemented) {
    PyErr_SetString(PyExc_NotImplementedError, Failure.Message.c_str());
    throw py::error_already_set();
  }

  throw std::runtime_error(Failure.Message);
}

template <typename T> static T unwrap(Expected<T> Result) {
  if (!Result)
    raiseError(Result.error());

  return *std::move(Result);
}

static void unwrap(const Error &Failure) {
  if (Failure)
    raiseError(Failure);
}

static py::array requireArray(py::handle Object, bool Writable) {
  if (!py::isinstance<py::array>(Object))
    throw py::type_error("copy endpoint must be a NumPy array");

  auto Array = py::reinterpret_borrow<py::array>(Object);
  auto Flags = static_cast<unsigned int>(Array.flags());

  if (Array.ndim() != 1 ||
      !(Flags & static_cast<unsigned int>(py::array::c_style)))
    throw py::value_error(
        "copy endpoint must be a contiguous one-dimensional array");

  if (Writable && !Array.writeable())
    throw py::value_error("copy destination must be writable");

  if (Array.dtype().attr("hasobject").cast<bool>())
    throw py::type_error("copy endpoint must not contain Python objects");

  return Array;
}

static py::int_ parseIndex(py::handle Value, const std::string &ErrorMessage,
                           py::handle NumPyBool) {
  if (PyBool_Check(Value.ptr()) || py::isinstance(Value, NumPyBool))
    throw py::type_error(ErrorMessage);

  PyObject *Indexed = PyNumber_Index(Value.ptr());
  if (!Indexed) {
    if (PyErr_ExceptionMatches(PyExc_TypeError)) {
      PyErr_Clear();
      throw py::type_error(ErrorMessage);
    }
    throw py::error_already_set();
  }

  return py::reinterpret_steal<py::int_>(Indexed);
}

static Dim3 parseDim3(py::handle Value, const char *Name,
                      py::handle NumPyBool) {
  std::string TypeMessage = std::string(Name) + " dimensions must be integers";
  if (py::isinstance<py::str>(Value) || py::isinstance<py::bytes>(Value))
    throw py::type_error(TypeMessage);

  PyObject *RawIterator = PyObject_GetIter(Value.ptr());
  if (!RawIterator) {
    if (PyErr_ExceptionMatches(PyExc_TypeError)) {
      PyErr_Clear();
      throw py::type_error(TypeMessage);
    }
    throw py::error_already_set();
  }
  auto Iterator = py::reinterpret_steal<py::object>(RawIterator);

  std::vector<py::object> RawDimensions;
  RawDimensions.reserve(3);
  while (PyObject *Item = PyIter_Next(Iterator.ptr())) {
    auto Guard = py::reinterpret_steal<py::object>(Item);
    if (RawDimensions.size() == 3)
      throw py::value_error(std::string(Name) +
                            " must have exactly three dimensions");
    RawDimensions.push_back(std::move(Guard));
  }
  if (PyErr_Occurred())
    throw py::error_already_set();

  if (RawDimensions.size() != 3)
    throw py::value_error(std::string(Name) +
                          " must have exactly three dimensions");

  std::array<std::uint32_t, 3> Parsed{};
  for (std::size_t Axis = 0; Axis < 3; ++Axis) {
    auto Dimension = parseIndex(RawDimensions[Axis], TypeMessage, NumPyBool);
    int Overflow = 0;
    long long Signed = PyLong_AsLongLongAndOverflow(Dimension.ptr(), &Overflow);
    if (Signed == -1 && PyErr_Occurred())
      throw py::error_already_set();
    if (Overflow < 0 || (Overflow == 0 && Signed <= 0))
      throw py::value_error(std::string(Name) + " dimensions must be positive");
    if (Overflow > 0 || Signed > std::numeric_limits<std::uint32_t>::max())
      throw py::value_error(std::string(Name) +
                            " dimensions must fit in uint32");

    Parsed[Axis] = static_cast<std::uint32_t>(Signed);
  }

  return Dim3{Parsed[0], Parsed[1], Parsed[2]};
}

static std::size_t parseDynamicSharedMemoryBytes(py::handle Value,
                                                 const py::object &NumPyBool) {
  auto Parsed = parseIndex(
      Value, "dynamic_shared_memory_bytes must be an integer", NumPyBool);
  int Overflow = 0;
  long long Signed = PyLong_AsLongLongAndOverflow(Parsed.ptr(), &Overflow);
  if (Signed == -1 && PyErr_Occurred())
    throw py::error_already_set();
  if (Overflow < 0 || (Overflow == 0 && Signed < 0))
    throw py::value_error("dynamic_shared_memory_bytes must be nonnegative");

  std::size_t Bytes = PyLong_AsSize_t(Parsed.ptr());
  if (Bytes == static_cast<std::size_t>(-1) && PyErr_Occurred()) {
    if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
      PyErr_Clear();
      throw py::value_error(
          "dynamic_shared_memory_bytes exceeds native size_t limit");
    }
    throw py::error_already_set();
  }

  return Bytes;
}

namespace {

struct LaunchArguments {
  std::vector<KernelArgument> KernelArguments;
  LaunchConfig Config;
  std::vector<py::array> ScalarStorages;

  LaunchArguments(const py::tuple &Values, py::handle GridDim,
                  py::handle BlockDim, py::handle DynamicSharedMemoryBytes) {
    auto NumPy = py::module_::import("numpy");
    auto NumPyBool = NumPy.attr("bool_");
    auto NumPyScalar = NumPy.attr("generic");

    Config = LaunchConfig{
        parseDim3(GridDim, "grid_dim", NumPyBool),
        parseDim3(BlockDim, "block_dim", NumPyBool),
        parseDynamicSharedMemoryBytes(DynamicSharedMemoryBytes, NumPyBool),
    };

    KernelArguments.reserve(Values.size());
    ScalarStorages.reserve(Values.size());

    for (py::handle Value : Values) {
      if (py::isinstance<DeviceBuffer>(Value)) {
        KernelArguments.emplace_back(&Value.cast<const DeviceBuffer &>());
      } else {
        if (!py::isinstance(Value, NumPyScalar))
          throw py::type_error(
              "kernel arguments must be device buffers or NumPy scalars");

        auto ScalarStorage = py::array::ensure(Value);
        if (!ScalarStorage ||
            ScalarStorage.dtype().attr("hasobject").cast<bool>())
          throw py::type_error(
              "kernel scalar storage must not contain Python objects");

        ScalarStorages.push_back(std::move(ScalarStorage));
        KernelArguments.emplace_back(ScalarStorages.back().data());
      }
    }
  }
};

} // namespace

PYBIND11_MODULE(GPU_LIBM_BENCH_PYTHON_MODULE, Module) {
  py::native_enum<KernelMetric>(Module, "KernelMetric", "enum.Enum")
      .value("CLOCK_FREQUENCY", KernelMetric::ClockFrequency)
      .value("DURATION", KernelMetric::Duration)
      .finalize();

  py::native_enum<KernelAttribute>(Module, "KernelAttribute", "enum.Enum")
      .value("MAX_THREADS_PER_BLOCK", KernelAttribute::MaxThreadsPerBlock)
      .value("STATIC_SHARED_MEMORY_BYTES",
             KernelAttribute::StaticSharedMemoryBytes)
      .value("REGISTERS_PER_THREAD", KernelAttribute::RegistersPerThread)
      .value("LOCAL_MEMORY_BYTES_PER_THREAD",
             KernelAttribute::LocalMemoryBytesPerThread)
      .finalize();

  py::class_<DeviceBuffer>(Module, "DeviceBuffer")
      .def_property_readonly("num_bytes", &DeviceBuffer::getNumBytes);

  py::class_<DeviceKernel>(Module, "DeviceKernel")
      .def(
          "get_attribute",
          [](const DeviceKernel &Kernel, KernelAttribute Attribute) {
            return unwrap(Kernel.getAttribute(Attribute));
          },
          py::arg("attribute"))
      .def(
          "get_max_active_blocks_per_multiprocessor",
          [](const DeviceKernel &Kernel, int ThreadsPerBlock,
             py::ssize_t DynamicSharedMemoryBytes) {
            if (DynamicSharedMemoryBytes < 0)
              throw py::value_error(
                  "dynamic shared memory bytes must be nonnegative");

            return unwrap(Kernel.getMaxActiveBlocksPerMultiprocessor(
                ThreadsPerBlock,
                static_cast<std::size_t>(DynamicSharedMemoryBytes)));
          },
          py::kw_only(), py::arg("threads_per_block"),
          py::arg("dynamic_shared_memory_bytes") = 0);

  py::class_<DeviceModule>(Module, "DeviceModule")
      .def(
          "get_kernel",
          [](const DeviceModule &LoadedModule, const std::string &Symbol) {
            return unwrap(LoadedModule.getKernel(Symbol));
          },
          py::arg("symbol"));

  py::class_<DeviceContext>(Module, "DeviceContext")
      .def(py::init([](int DeviceID) {
             return unwrap(DeviceContext::create(DeviceID));
           }),
           py::arg("device_id") = 0)

      .def("release", [](DeviceContext &Context) { unwrap(Context.release()); })
      .def_property_readonly("released", &DeviceContext::isReleased)

      .def(
          "create_buffer",
          [](const DeviceContext &Context, py::ssize_t NumBytes) {
            if (NumBytes < 0)
              throw py::value_error(
                  "device buffer byte size must be nonnegative");

            return unwrap(
                Context.createBuffer(static_cast<std::size_t>(NumBytes)));
          },
          py::arg("num_bytes"))

      .def(
          "copy_to_device",
          [](const DeviceContext &Context, DeviceBuffer &Destination,
             py::handle Source) {
            auto Array = requireArray(Source, false);

            unwrap(
                Context.copyToDevice(Destination, Array.data(),
                                     static_cast<std::size_t>(Array.nbytes())));
          },
          py::arg("destination"), py::arg("source"))

      .def(
          "copy_to_host",
          [](const DeviceContext &Context, py::handle Destination,
             const DeviceBuffer &Source) {
            auto Array = requireArray(Destination, true);
            auto NumBytes = Source.getNumBytes();

            if (NumBytes > static_cast<std::size_t>(Array.nbytes()))
              throw py::value_error(
                  "copy exceeds destination host array capacity");

            unwrap(Context.copyToHost(Array.mutable_data(), Source, NumBytes));
          },
          py::arg("destination"), py::arg("source"))

      .def(
          "load_module",
          [](const DeviceContext &Context, const std::string &Path) {
            return unwrap(Context.loadModule(Path));
          },
          py::arg("path"))

      .def(
          "launch",
          [](const DeviceContext &Context, const DeviceKernel &Kernel,
             const py::tuple &KernelArguments, py::handle GridDim,
             py::handle BlockDim, py::handle DynamicSharedMemoryBytes) {
            LaunchArguments Arguments(KernelArguments, GridDim, BlockDim,
                                      DynamicSharedMemoryBytes);
            unwrap(Context.launch(Kernel, Arguments.KernelArguments,
                                  Arguments.Config));
          },
          py::arg("kernel"), py::arg("kernel_arguments"), py::arg("grid_dim"),
          py::arg("block_dim"), py::arg("dynamic_shared_memory_bytes"))

      .def(
          "profile",
          [](const DeviceContext &Context, const DeviceKernel &Kernel,
             const py::tuple &KernelArguments, py::handle GridDim,
             py::handle BlockDim, py::handle DynamicSharedMemoryBytes,
             const std::set<KernelMetric> &Metrics,
             const py::function &ImageResolver) {
            LaunchArguments Arguments(KernelArguments, GridDim, BlockDim,
                                      DynamicSharedMemoryBytes);
            std::exception_ptr CallbackException;
            auto ProfileResult = Context.profile(
                Kernel, Arguments.KernelArguments, Arguments.Config, Metrics,
                [&ImageResolver,
                 &CallbackException]() -> Expected<std::filesystem::path> {
                  try {
                    return ImageResolver().cast<std::filesystem::path>();
                  } catch (...) {
                    // The backend is compiled without exception handling.
                    CallbackException = std::current_exception();
                    return Error{ErrorKind::Runtime,
                                 "profiling image resolver failed"};
                  }
                });
            if (CallbackException)
              std::rethrow_exception(CallbackException);
            KernelProfile Profile = unwrap(std::move(ProfileResult));

            py::dict Result;
            Result["clock_frequency_hz"] = Profile.ClockFrequencyHz;
            Result["duration_ms"] = Profile.DurationMs;

            return Result;
          },
          py::arg("kernel"), py::arg("kernel_arguments"), py::arg("grid_dim"),
          py::arg("block_dim"), py::arg("dynamic_shared_memory_bytes"),
          py::arg("metrics"), py::kw_only(),
          py::arg("profiling_image_resolver"));

  Module.def("device_count", [] { return unwrap(getDeviceCount()); });

  Module.def(
      "get_device_info",
      [](int DeviceID) {
        DeviceInfoTy DeviceInfo = unwrap(getDeviceInfo(DeviceID));

        const LaunchLimitsTy &Limits = DeviceInfo.LaunchLimits;
        py::dict LaunchLimits;
        LaunchLimits["max_grid_dim"] = py::make_tuple(
            Limits.MaxGridDim.X, Limits.MaxGridDim.Y, Limits.MaxGridDim.Z);
        LaunchLimits["max_block_dim"] = py::make_tuple(
            Limits.MaxBlockDim.X, Limits.MaxBlockDim.Y, Limits.MaxBlockDim.Z);
        LaunchLimits["max_threads_per_block"] = Limits.MaxThreadsPerBlock;
        LaunchLimits["max_shared_memory_bytes_per_block"] =
            Limits.MaxSharedMemoryBytesPerBlock;

        py::dict TimerInfo;
        TimerInfo["source"] = DeviceInfo.TimerInfo.Source;
        TimerInfo["counter_bits"] = DeviceInfo.TimerInfo.CounterBits;
        TimerInfo["frequency_hz"] = DeviceInfo.TimerInfo.FrequencyHz;

        py::dict Properties;
        Properties["id"] = DeviceInfo.ID;
        Properties["name"] = DeviceInfo.Name;
        Properties["architecture"] = DeviceInfo.Architecture;
        Properties["multiprocessor_count"] = DeviceInfo.MultiprocessorCount;
        Properties["warp_size"] = DeviceInfo.WarpSize;
        Properties["default_clock_frequency_hz"] =
            DeviceInfo.DefaultClockFrequencyHz;
        Properties["total_memory_bytes"] = DeviceInfo.TotalMemoryBytes;
        Properties["l2_cache_size_bytes"] = DeviceInfo.L2CacheSizeBytes;
        Properties["launch_limits"] = LaunchLimits;
        Properties["timer_info"] = TimerInfo;

        return Properties;
      },
      py::arg("device_id") = 0);
}
