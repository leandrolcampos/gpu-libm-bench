# ===----------------------------------------------------------------------=== #
# Copyright 2026 Leandro Lacerda Campos
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Latency kernel execution."""

from dataclasses import dataclass
from math import isfinite
from time import monotonic, sleep
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.gpu import (
    DeviceBuffer,
    DeviceInfo,
    DeviceKernel,
    DeviceStream,
    KernelMetric,
    LaunchConfig,
)
from gpu_libm_bench.kernels import KernelArgument, KernelSpec
from gpu_libm_bench.types import Scalar

from .._batch_stream import prepare_input_arrays
from .._throttle import ThrottlePolicy, format_discard_summary

_SINGLE_THREAD_LAUNCH = LaunchConfig(
    grid_dim=(1, 1, 1), block_dim=(1, 1, 1), dynamic_shared_memory_bytes=0
)
_CHAIN_PARAMETER_DTYPE = np.dtype(np.uint32)
CHAIN_PARAMETER_MAX = int(np.iinfo(_CHAIN_PARAMETER_DTYPE).max)


class LatencyDeadlineExceeded(TimeoutError):
    def __init__(self, domain: str, detail: str | None) -> None:
        self.detail = detail
        message = f"latency measurement for domain {domain!r} timed out"
        if detail is not None:
            message = f"{message} ({detail})"
        super().__init__(message)


@dataclass(slots=True)
class _LatencyBuffers:
    capacity: int
    mask: DeviceBuffer[Scalar]
    elapsed_ticks: DeviceBuffer[np.uint64]
    output: DeviceBuffer[Scalar]
    inputs: tuple[DeviceBuffer[Scalar], ...]
    host_elapsed_ticks: NDArray[np.uint64]


class KernelRunner:
    def __init__(
        self,
        spec: KernelSpec,
        *,
        stream: DeviceStream,
        device_info: DeviceInfo,
        throttle: ThrottlePolicy | None = None,
    ) -> None:
        self._stream = stream
        self._device_info = device_info
        self._dtypes, self._input_arguments = _parse_latency_spec(spec)
        self._throttle = ThrottlePolicy() if throttle is None else throttle
        self._buffers: _LatencyBuffers | None = None

    @property
    def device_info(self) -> DeviceInfo:
        return self._device_info

    @property
    def input_specs(self) -> tuple[KernelArgument, ...]:
        return self._input_arguments

    def validate_chain_parameters(self, *, num_passes: int, chain_length: int) -> None:
        for name, value in (("num_passes", num_passes), ("chain_length", chain_length)):
            if type(value) is not int or not 1 <= value <= CHAIN_PARAMETER_MAX:
                raise ValueError(
                    f"{name} must be an integer in [1, {CHAIN_PARAMETER_MAX}] "
                    f"for the latency kernel (got {value!r})"
                )

    def warmup(
        self,
        kernel: DeviceKernel,
        batch: inputs.InputBatch,
        *,
        num_passes: int,
        chain_length: int,
        launches: int,
        deadline: float,
    ) -> None:
        if launches <= 0:
            return
        check_deadline(deadline, batch.domain, detail="during warmup")

        self.validate_chain_parameters(num_passes=num_passes, chain_length=chain_length)
        arrays = prepare_input_arrays(
            batch, input_specs=self._input_arguments, metric_name="latency"
        )
        buffers = self._ensure_buffers(batch.size)
        self._copy_inputs(arrays, buffers)

        arguments = self._kernel_arguments(
            num_passes=num_passes,
            chain_length=chain_length,
            batch_size=batch.size,
            buffers=buffers,
        )

        for _ in range(launches):
            check_deadline(deadline, batch.domain, detail="during warmup")
            self._stream.launch(kernel, *arguments, config=_SINGLE_THREAD_LAUNCH)
        check_deadline(deadline, batch.domain, detail="during warmup")

    def measure_batch(
        self,
        kernel: DeviceKernel,
        batch: inputs.InputBatch,
        *,
        num_passes: int,
        chain_length: int,
        deadline: float,
        require_clock: bool = False,
    ) -> tuple[NDArray[np.uint64], float | None]:
        check_deadline(deadline, batch.domain)
        self.validate_chain_parameters(num_passes=num_passes, chain_length=chain_length)
        arrays = prepare_input_arrays(
            batch, input_specs=self._input_arguments, metric_name="latency"
        )
        buffers = self._ensure_buffers(batch.size)
        self._copy_inputs(arrays, buffers)

        arguments = self._kernel_arguments(
            num_passes=num_passes,
            chain_length=chain_length,
            batch_size=batch.size,
            buffers=buffers,
        )
        min_clock_hz = self._throttle.minimum_clock_hz(self._device_info)

        delay_s = self._throttle.initial_delay_s
        throttled_discards = 0
        unavailable_discards = 0
        discard_summary: str | None = None

        while True:
            check_deadline(deadline, batch.domain, detail=discard_summary)
            # One thread processes the batch and records one timing per tuple.
            profile = self._stream.launch_and_profile(
                kernel,
                *arguments,
                config=_SINGLE_THREAD_LAUNCH,
                metrics={KernelMetric.CLOCK_FREQUENCY},
            )
            clock_hz = profile.clock_frequency_hz

            # Clock profiling can fail transiently (e.g. mismatched
            # multiprocessor probes), so retry until the deadline.
            if (require_clock or min_clock_hz > 0.0) and clock_hz is None:
                unavailable_discards += 1
            elif (
                min_clock_hz > 0.0 and clock_hz is not None and clock_hz < min_clock_hz
            ):
                throttled_discards += 1
            else:
                self._stream.copy_from_device(
                    destination=buffers.host_elapsed_ticks, source=buffers.elapsed_ticks
                )
                check_deadline(deadline, batch.domain, detail=discard_summary)
                # Detach from the reused host buffer before returning.
                return buffers.host_elapsed_ticks[: batch.size].copy(), clock_hz

            discard_summary = format_discard_summary(
                throttled_discards=throttled_discards,
                unavailable_discards=unavailable_discards,
                min_clock_hz=min_clock_hz,
            )
            remaining_s = check_deadline(deadline, batch.domain, detail=discard_summary)
            delay_s = self._throttle.recovery_delay_s(
                delay_s, throttled_discards + unavailable_discards
            )

            if delay_s > 0.0:
                sleep(min(delay_s, remaining_s))

    def _ensure_buffers(self, required_size: int) -> _LatencyBuffers:
        if self._buffers is not None and self._buffers.capacity >= required_size:
            return self._buffers

        device = self._stream.get_device()
        dtypes = self._dtypes
        buffers = _LatencyBuffers(
            capacity=required_size,
            mask=device.create_buffer(1, dtype=dtypes["mask"]),
            elapsed_ticks=device.create_buffer(
                required_size, dtype=dtypes["elapsed_ticks"]
            ),
            output=device.create_buffer(required_size, dtype=dtypes["output"]),
            inputs=tuple(
                device.create_buffer(required_size, dtype=argument.dtype)
                for argument in self._input_arguments
            ),
            host_elapsed_ticks=np.empty(required_size, dtype=dtypes["elapsed_ticks"]),
        )

        # Zero mask in device memory preserves input bits while keeping a live
        # data dependency on the previous call.
        self._stream.copy_to_device(
            destination=buffers.mask, source=np.zeros(1, dtype=dtypes["mask"])
        )
        self._buffers = buffers
        return buffers

    def _copy_inputs(
        self, arrays: tuple[NDArray[Scalar], ...], buffers: _LatencyBuffers
    ) -> None:
        for destination, source in zip(buffers.inputs, arrays, strict=True):
            self._stream.copy_to_device(destination=destination, source=source)

    def _kernel_arguments(
        self,
        *,
        num_passes: int,
        chain_length: int,
        batch_size: int,
        buffers: _LatencyBuffers,
    ) -> tuple[DeviceBuffer[Any] | Scalar, ...]:
        return (
            np.uint32(num_passes),
            np.uint32(chain_length),
            np.uint64(batch_size),
            buffers.mask,
            buffers.elapsed_ticks,
            buffers.output,
            *buffers.inputs,
        )


def check_deadline(deadline: float, domain: str, *, detail: str | None = None) -> float:
    if not isfinite(deadline):
        raise ValueError(
            f"latency deadline for domain {domain!r} must be finite (got {deadline})"
        )
    remaining_s = deadline - monotonic()
    if remaining_s <= 0.0:
        raise LatencyDeadlineExceeded(domain, detail)
    return remaining_s


def _parse_latency_spec(
    spec: KernelSpec,
) -> tuple[dict[str, np.dtype[Any]], tuple[KernelArgument, ...]]:
    expected_arguments = (
        ("num_passes", False, _CHAIN_PARAMETER_DTYPE.name),
        ("chain_length", False, _CHAIN_PARAMETER_DTYPE.name),
        ("batch_size", False, "uint64"),
        ("mask", True, None),
        ("elapsed_ticks", True, "uint64"),
        ("output", True, None),
    )
    arguments = iter(spec.arguments)
    dtypes: dict[str, np.dtype[Any]] = {}

    for name, is_pointer, expected_dtype in expected_arguments:
        argument = next(arguments, None)
        if (
            argument is None
            or argument.name != name
            or argument.is_pointer != is_pointer
        ):
            expected_kind = "pointer" if is_pointer else "scalar"
            if argument is None:
                actual = "end of argument list"
            else:
                actual_kind = "pointer" if argument.is_pointer else "scalar"
                actual = f"{argument.name!r} as a {actual_kind}"
            raise ValueError(
                f"latency protocol expects {name!r} as a {expected_kind} (got {actual})"
            )

        actual_dtype = np.dtype(argument.dtype)
        if expected_dtype is not None and actual_dtype != np.dtype(expected_dtype):
            raise ValueError(
                f"{name} must have dtype {expected_dtype} (got {actual_dtype})"
            )
        dtypes[name] = actual_dtype

    input_arguments = tuple(arguments)
    if not input_arguments:
        raise ValueError("latency kernel must declare at least one input argument")
    if not all(argument.is_pointer for argument in input_arguments):
        raise ValueError("latency kernel input arguments must be pointers")

    first_input_dtype = np.dtype(input_arguments[0].dtype)
    if first_input_dtype.kind != "f" or first_input_dtype.itemsize not in (2, 4, 8):
        raise ValueError(
            "latency kernel first input must have dtype float16, float32, or float64 "
            f"(got {first_input_dtype})"
        )

    # Mask and output carry raw bit patterns with the same width as the first input.
    storage_dtype = np.dtype(f"uint{8 * first_input_dtype.itemsize}")
    for name in ("mask", "output"):
        if dtypes[name] != storage_dtype:
            raise ValueError(
                f"{name} must have dtype {storage_dtype} to store {first_input_dtype} "
                f"bits (got {dtypes[name]})"
            )

    return dtypes, input_arguments
