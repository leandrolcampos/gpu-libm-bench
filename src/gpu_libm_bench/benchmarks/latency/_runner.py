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
from gpu_libm_bench.devices import (
    DeviceBuffer,
    DeviceContext,
    DeviceInfo,
    DeviceKernel,
    KernelMetric,
    LaunchConfig,
)
from gpu_libm_bench.kernels import KernelArgument, KernelSpec
from gpu_libm_bench.types import Scalar

from .._throttle import ThrottlePolicy

_SINGLE_THREAD_LAUNCH = LaunchConfig(
    grid_dim=(1, 1, 1), block_dim=(1, 1, 1), shared_memory_bytes=0
)
_LATENCY_ARGUMENTS = (
    ("pass_count", False, "uint32"),
    ("chain_length", False, "uint32"),
    ("batch_size", False, "uint64"),
    ("mask", True, None),
    ("elapsed_ticks", True, "uint64"),
    ("output", True, None),
)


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
        context: DeviceContext,
        spec: KernelSpec,
        *,
        throttle: ThrottlePolicy | None = None,
    ) -> None:
        self._context = context
        self._dtypes, self._input_arguments = _parse_latency_spec(spec)
        self._throttle = ThrottlePolicy() if throttle is None else throttle
        self._buffers: _LatencyBuffers | None = None

    @property
    def device_info(self) -> DeviceInfo:
        return self._context.device_info

    @property
    def input_arguments(self) -> tuple[KernelArgument, ...]:
        return self._input_arguments

    def validate_launch_counts(self, *, pass_count: int, chain_length: int) -> None:
        for name, value in (("pass_count", pass_count), ("chain_length", chain_length)):
            limit = int(np.iinfo(self._dtypes[name]).max)
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError(f"{name} must be an integer in [1, {limit}]")

    def warmup(
        self,
        kernel: DeviceKernel,
        batch: inputs.InputBatch,
        *,
        pass_count: int,
        chain_length: int,
        launches: int,
        deadline: float,
    ) -> None:
        if launches <= 0:
            return
        check_deadline(deadline, batch.domain, detail="during warmup")

        self.validate_launch_counts(pass_count=pass_count, chain_length=chain_length)
        arrays = self._prepare_input_arrays(batch)
        buffers = self._ensure_buffers(batch.size)
        self._copy_inputs(arrays, buffers)

        arguments = self._kernel_arguments(
            pass_count=pass_count,
            chain_length=chain_length,
            batch_size=batch.size,
            buffers=buffers,
        )

        for _ in range(launches):
            check_deadline(deadline, batch.domain, detail="during warmup")
            self._context.launch(kernel, *arguments, config=_SINGLE_THREAD_LAUNCH)
            # Synchronize each warmup launch before checking the deadline.
            self._context.copy_to_host(
                buffers.host_elapsed_ticks, buffers.elapsed_ticks
            )
        check_deadline(deadline, batch.domain, detail="during warmup")

    def measure_batch(
        self,
        kernel: DeviceKernel,
        batch: inputs.InputBatch,
        *,
        pass_count: int,
        chain_length: int,
        deadline: float,
        require_clock: bool = False,
    ) -> tuple[NDArray[np.uint64], float | None]:
        check_deadline(deadline, batch.domain)
        self.validate_launch_counts(pass_count=pass_count, chain_length=chain_length)
        arrays = self._prepare_input_arrays(batch)
        buffers = self._ensure_buffers(batch.size)
        self._copy_inputs(arrays, buffers)

        arguments = self._kernel_arguments(
            pass_count=pass_count,
            chain_length=chain_length,
            batch_size=batch.size,
            buffers=buffers,
        )
        min_clock_hz = self._throttle.minimum_clock_hz(self._context.device_info)

        delay_s = self._throttle.initial_delay_s
        throttled_discards = 0
        unavailable_discards = 0
        discard_summary: str | None = None

        while True:
            check_deadline(deadline, batch.domain, detail=discard_summary)
            # One thread processes the batch and records one timing per tuple.
            profile = self._context.launch_and_profile(
                kernel,
                *arguments,
                config=_SINGLE_THREAD_LAUNCH,
                metrics={KernelMetric.CLOCK_FREQUENCY},
            )
            clock_hz = profile.clock_frequency_hz
            if clock_hz is not None and (not isfinite(clock_hz) or clock_hz <= 0.0):
                clock_hz = None

            # Clock profiling can fail transiently (e.g. mismatched
            # multiprocessor probes), so retry until the deadline.
            if (require_clock or min_clock_hz > 0.0) and clock_hz is None:
                unavailable_discards += 1
            elif (
                min_clock_hz > 0.0 and clock_hz is not None and clock_hz < min_clock_hz
            ):
                throttled_discards += 1
            else:
                self._context.copy_to_host(
                    buffers.host_elapsed_ticks, buffers.elapsed_ticks
                )
                check_deadline(deadline, batch.domain, detail=discard_summary)
                # Detach from the reused host buffer before returning.
                return buffers.host_elapsed_ticks[: batch.size].copy(), clock_hz

            discard_summary = _format_discard_summary(
                throttled_discards=throttled_discards,
                unavailable_discards=unavailable_discards,
            )
            remaining_s = check_deadline(deadline, batch.domain, detail=discard_summary)
            delay_s = self._throttle.recovery_delay_s(
                delay_s, throttled_discards + unavailable_discards
            )

            if delay_s > 0.0:
                sleep(min(delay_s, remaining_s))

    def _prepare_input_arrays(
        self, batch: inputs.InputBatch
    ) -> tuple[NDArray[Scalar], ...]:
        expected_names = {argument.name for argument in self._input_arguments}
        if set(batch.inputs) != expected_names:
            raise ValueError("latency inputs must match the kernel input arguments")

        size: int | None = None
        arrays: list[NDArray[Scalar]] = []
        for argument in self._input_arguments:
            source = batch.inputs[argument.name]
            label = f"latency input {argument.name!r}"

            if not isinstance(source, np.ndarray):
                raise TypeError(f"{label} must be a NumPy array")
            if source.dtype != np.dtype(argument.dtype):
                raise ValueError(f"{label} must have dtype {argument.dtype}")
            if source.ndim != 1 or source.size == 0:
                raise ValueError(f"{label} must be a nonempty one-dimensional array")
            if size is not None and source.size != size:
                raise ValueError("latency inputs must have the same number of elements")

            size = source.size
            arrays.append(np.ascontiguousarray(source))

        return tuple(arrays)

    def _ensure_buffers(self, required_size: int) -> _LatencyBuffers:
        if self._buffers is not None and self._buffers.capacity >= required_size:
            return self._buffers

        dtypes = self._dtypes
        buffers = _LatencyBuffers(
            capacity=required_size,
            mask=self._context.create_buffer(1, dtype=dtypes["mask"]),
            elapsed_ticks=self._context.create_buffer(
                required_size, dtype=dtypes["elapsed_ticks"]
            ),
            output=self._context.create_buffer(required_size, dtype=dtypes["output"]),
            inputs=tuple(
                self._context.create_buffer(required_size, dtype=argument.dtype)
                for argument in self._input_arguments
            ),
            host_elapsed_ticks=np.empty(required_size, dtype=dtypes["elapsed_ticks"]),
        )

        # Zero mask in device memory preserves input bits while keeping a live
        # data dependency on the previous call.
        self._context.copy_to_device(buffers.mask, np.zeros(1, dtype=dtypes["mask"]))
        self._buffers = buffers
        return buffers

    def _copy_inputs(
        self, arrays: tuple[NDArray[Scalar], ...], buffers: _LatencyBuffers
    ) -> None:
        for destination, source in zip(buffers.inputs, arrays, strict=True):
            self._context.copy_to_device(destination, source)

    def _kernel_arguments(
        self,
        *,
        pass_count: int,
        chain_length: int,
        batch_size: int,
        buffers: _LatencyBuffers,
    ) -> tuple[DeviceBuffer[Any] | Scalar, ...]:
        return (
            np.uint32(pass_count),
            np.uint32(chain_length),
            np.uint64(batch_size),
            buffers.mask,
            buffers.elapsed_ticks,
            buffers.output,
            *buffers.inputs,
        )


def check_deadline(deadline: float, domain: str, *, detail: str | None = None) -> float:
    if not isfinite(deadline):
        raise ValueError("latency case deadline must be finite")
    remaining_s = deadline - monotonic()
    if remaining_s <= 0.0:
        message = f"latency measurement for domain {domain!r} timed out"
        if detail is not None:
            message = f"{message} ({detail})"
        raise TimeoutError(message)
    return remaining_s


def _parse_latency_spec(
    spec: KernelSpec,
) -> tuple[dict[str, np.dtype[Any]], tuple[KernelArgument, ...]]:
    arguments = iter(spec.arguments)
    dtypes: dict[str, np.dtype[Any]] = {}

    for name, is_pointer, expected_dtype in _LATENCY_ARGUMENTS:
        argument = next(arguments, None)
        if (
            argument is None
            or argument.name != name
            or argument.is_pointer != is_pointer
        ):
            raise ValueError("kernel does not match the latency protocol")

        actual_dtype = np.dtype(argument.dtype)
        if expected_dtype is not None and actual_dtype != np.dtype(expected_dtype):
            raise ValueError(f"{name} must have dtype {expected_dtype}")
        dtypes[name] = actual_dtype

    input_arguments = tuple(arguments)
    if not input_arguments:
        raise ValueError("latency kernel must declare at least one input argument")
    if not all(argument.is_pointer for argument in input_arguments):
        raise ValueError("latency kernel input arguments must be pointers")

    first_input_dtype = np.dtype(input_arguments[0].dtype)
    if first_input_dtype.kind != "f" or first_input_dtype.itemsize not in (2, 4, 8):
        raise ValueError("latency kernel first input must have a supported float dtype")

    # Mask and output carry raw bit patterns with the same width as the first input.
    storage_dtype = np.dtype(f"uint{8 * first_input_dtype.itemsize}")
    for name in ("mask", "output"):
        if dtypes[name] != storage_dtype:
            raise ValueError(f"{name} must have dtype {storage_dtype}")

    return dtypes, input_arguments


def _format_discard_summary(
    *, throttled_discards: int, unavailable_discards: int
) -> str | None:
    parts = []
    if throttled_discards:
        parts.append(f"{throttled_discards} below clock threshold")
    if unavailable_discards:
        parts.append(f"{unavailable_discards} with clock unavailable")
    return ", ".join(parts) if parts else None
