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

"""Throughput kernel execution."""

from math import isfinite, prod
from time import monotonic, sleep
from typing import Any

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench import inputs
from gpu_libm_bench.devices import (
    DeviceBuffer,
    DeviceContext,
    DeviceKernel,
    KernelMetric,
    LaunchConfig,
    LaunchLimits,
)
from gpu_libm_bench.kernels import KernelArgument, KernelSpec
from gpu_libm_bench.types import Scalar

from .._throttle import ThrottlePolicy

_NUM_PASSES_DTYPE = np.dtype(np.uint32)
NUM_PASSES_MAX = int(np.iinfo(_NUM_PASSES_DTYPE).max)
_BATCH_SIZE_DTYPE = np.dtype(np.uint64)
BATCH_SIZE_MAX = int(np.iinfo(_BATCH_SIZE_DTYPE).max)
_THROUGHPUT_ARGUMENTS = (
    ("num_passes", False, _NUM_PASSES_DTYPE.name),
    ("mask", False, "uint32"),
    ("batch_size", False, _BATCH_SIZE_DTYPE.name),
    ("checksums", True, None),
)


class ThroughputDeadlineExceeded(TimeoutError):
    def __init__(self, domain: str, detail: str | None) -> None:
        self.detail = detail
        message = f"throughput measurement for domain {domain!r} timed out"
        if detail is not None:
            message = f"{message} ({detail})"
        super().__init__(message)


class KernelRunner:
    def __init__(
        self,
        context: DeviceContext,
        spec: KernelSpec,
        *,
        throttle: ThrottlePolicy | None = None,
    ) -> None:
        self._context = context
        self._checksum_dtype, self._input_arguments = parse_throughput_spec(spec)
        self._throttle = ThrottlePolicy() if throttle is None else throttle
        self._input_buffers: tuple[DeviceBuffer[Scalar], ...] | None = None
        self._input_capacity = 0
        self._checksum_buffer: DeviceBuffer[Scalar] | None = None
        self._checksum_capacity = 0
        self._loaded_domain: str | None = None
        self._loaded_batch_size = 0
        self._loaded_inputs_token: object | None = None

    @property
    def launch_limits(self) -> LaunchLimits:
        return self._context.device_info.launch_limits

    @property
    def input_tuple_bytes(self) -> int:
        return sum(
            np.dtype(argument.dtype).itemsize for argument in self._input_arguments
        )

    @property
    def checksum_bytes_per_thread(self) -> int:
        return self._checksum_dtype.itemsize

    @property
    def loaded_inputs_token(self) -> object | None:
        return self._loaded_inputs_token

    def validate_launch_parameters(
        self,
        *,
        num_passes: int,
        batch_size: int,
        launch_config: LaunchConfig,
    ) -> None:
        if type(num_passes) is not int or not 1 <= num_passes <= NUM_PASSES_MAX:
            raise ValueError(
                f"num_passes must be an integer in [1, {NUM_PASSES_MAX}] "
                f"for the throughput kernel (got {num_passes!r})"
            )
        if type(batch_size) is not int or not 1 <= batch_size <= BATCH_SIZE_MAX:
            raise ValueError(
                f"batch_size must be an integer in [1, {BATCH_SIZE_MAX}] "
                f"for the throughput kernel (got {batch_size!r})"
            )
        if not isinstance(launch_config, LaunchConfig):
            raise TypeError("launch_config must be a LaunchConfig")

        limits = self.launch_limits
        for axis, (size, limit) in enumerate(
            zip(launch_config.grid_dim, limits.max_grid_dim, strict=True)
        ):
            if size > limit:
                raise ValueError(
                    f"launch_config.grid_dim[{axis}] ({size}) exceeds device limit "
                    f"({limit})"
                )
        for axis, (size, limit) in enumerate(
            zip(launch_config.block_dim, limits.max_block_dim, strict=True)
        ):
            if size > limit:
                raise ValueError(
                    f"launch_config.block_dim[{axis}] ({size}) exceeds device limit "
                    f"({limit})"
                )
        threads_per_block = prod(launch_config.block_dim)
        if threads_per_block > limits.max_threads_per_block:
            raise ValueError(
                f"launch_config block size ({threads_per_block}) exceeds device "
                f"max_threads_per_block ({limits.max_threads_per_block})"
            )
        if launch_config.shared_memory_bytes > limits.max_shared_memory_bytes_per_block:
            raise ValueError(
                f"launch_config.shared_memory_bytes "
                f"({launch_config.shared_memory_bytes}) exceeds device limit "
                f"({limits.max_shared_memory_bytes_per_block})"
            )

    def load_inputs(
        self,
        batch: inputs.InputBatch,
        *,
        extra_batch: inputs.InputBatch | None = None,
    ) -> int:
        arrays = self._prepare_input_arrays(batch, extra_batch=extra_batch)
        total_size = arrays[0].size
        buffers = self._ensure_input_buffers(total_size)

        self._invalidate_loaded_inputs()
        for destination, source in zip(buffers, arrays, strict=True):
            self._context.copy_to_device(destination, source)

        self._loaded_domain = batch.domain
        self._loaded_batch_size = total_size
        self._loaded_inputs_token = object()
        return total_size

    def release_buffers(self) -> None:
        # Drop search-phase buffers before confirmation so a large search grid
        # cannot combine with doubled confirmation inputs to exceed the budget.
        self._input_buffers = None
        self._input_capacity = 0
        self._checksum_buffer = None
        self._checksum_capacity = 0
        self._invalidate_loaded_inputs()

    def warmup(
        self,
        kernel: DeviceKernel,
        *,
        num_passes: int,
        batch_size: int,
        launch_config: LaunchConfig,
        launches: int,
        domain: str,
        deadline: float,
    ) -> None:
        if launches <= 0:
            return
        check_deadline(deadline, domain, detail="during warmup")
        self.validate_launch_parameters(
            num_passes=num_passes, batch_size=batch_size, launch_config=launch_config
        )
        self._require_loaded_inputs(domain=domain, batch_size=batch_size)

        checksum_buffer = self._ensure_checksum_buffer(_num_threads(launch_config))
        arguments = self._kernel_arguments(
            num_passes=num_passes,
            batch_size=batch_size,
            checksum_buffer=checksum_buffer,
        )

        for _ in range(launches):
            check_deadline(deadline, domain, detail="during warmup")
            self._context.launch(kernel, *arguments, config=launch_config)
        check_deadline(deadline, domain, detail="during warmup")

    def measure_launch(
        self,
        kernel: DeviceKernel,
        *,
        num_passes: int,
        batch_size: int,
        launch_config: LaunchConfig,
        domain: str,
        deadline: float,
    ) -> tuple[float, float | None]:
        check_deadline(deadline, domain)
        self.validate_launch_parameters(
            num_passes=num_passes, batch_size=batch_size, launch_config=launch_config
        )
        self._require_loaded_inputs(domain=domain, batch_size=batch_size)

        checksum_buffer = self._ensure_checksum_buffer(_num_threads(launch_config))
        arguments = self._kernel_arguments(
            num_passes=num_passes,
            batch_size=batch_size,
            checksum_buffer=checksum_buffer,
        )
        min_clock_hz = self._throttle.minimum_clock_hz(self._context.device_info)

        delay_s = self._throttle.initial_delay_s
        throttled_discards = 0
        unavailable_discards = 0
        discard_summary: str | None = None

        while True:
            check_deadline(deadline, domain, detail=discard_summary)
            # CUDA records clock counters outside the duration events.
            profile = self._context.launch_and_profile(
                kernel,
                *arguments,
                config=launch_config,
                metrics={KernelMetric.DURATION, KernelMetric.CLOCK_FREQUENCY},
            )
            duration_ms = profile.duration_ms
            if duration_ms is None or not isfinite(duration_ms) or duration_ms <= 0.0:
                symbol = kernel.symbol or "throughput kernel"
                raise RuntimeError(
                    f"{symbol} for domain {domain!r} returned an invalid GPU "
                    f"duration of {duration_ms!r} ms "
                    f"(num_passes={num_passes}, batch_size={batch_size})"
                )

            clock_hz = profile.clock_frequency_hz
            if min_clock_hz > 0.0 and clock_hz is None:
                unavailable_discards += 1
            elif (
                min_clock_hz > 0.0 and clock_hz is not None and clock_hz < min_clock_hz
            ):
                throttled_discards += 1
            else:
                check_deadline(deadline, domain, detail=discard_summary)
                return duration_ms, clock_hz

            discard_summary = _format_discard_summary(
                throttled_discards=throttled_discards,
                unavailable_discards=unavailable_discards,
                min_clock_hz=min_clock_hz,
            )
            remaining_s = check_deadline(deadline, domain, detail=discard_summary)
            delay_s = self._throttle.recovery_delay_s(
                delay_s, throttled_discards + unavailable_discards
            )

            if delay_s > 0.0:
                sleep(min(delay_s, remaining_s))

    def _prepare_input_arrays(
        self,
        batch: inputs.InputBatch,
        *,
        extra_batch: inputs.InputBatch | None = None,
    ) -> tuple[NDArray[Scalar], ...]:
        primary = self._extract_batch_arrays(batch)
        if extra_batch is None:
            return primary

        if extra_batch.domain != batch.domain:
            raise ValueError(
                f"throughput extra batch domain {extra_batch.domain!r} does not "
                f"match batch domain {batch.domain!r}"
            )
        secondary = self._extract_batch_arrays(extra_batch)
        return tuple(
            np.concatenate((first, second))
            for first, second in zip(primary, secondary, strict=True)
        )

    def _extract_batch_arrays(
        self, batch: inputs.InputBatch
    ) -> tuple[NDArray[Scalar], ...]:
        expected_names = {argument.name for argument in self._input_arguments}
        actual_names = batch.inputs.keys()
        if actual_names != expected_names:
            raise ValueError(
                f"throughput inputs for domain {batch.domain!r} must match the kernel "
                f"arguments (missing {sorted(expected_names - actual_names)}, "
                f"unexpected {sorted(actual_names - expected_names)})"
            )
        if batch.size == 0:
            raise ValueError(
                f"throughput inputs must be nonempty for domain {batch.domain!r}"
            )

        arrays: list[NDArray[Scalar]] = []
        for argument in self._input_arguments:
            source = batch.inputs[argument.name]
            if source.dtype != np.dtype(argument.dtype):
                raise ValueError(
                    f"throughput input {argument.name!r} must have dtype "
                    f"{argument.dtype}"
                )
            arrays.append(np.ascontiguousarray(source))

        return tuple(arrays)

    def _ensure_input_buffers(
        self, required_size: int
    ) -> tuple[DeviceBuffer[Scalar], ...]:
        if self._input_buffers is not None and self._input_capacity >= required_size:
            return self._input_buffers

        # Avoid overlapping the old and new input allocations during growth.
        self._input_buffers = None
        self._input_capacity = 0
        self._invalidate_loaded_inputs()

        buffers = tuple(
            self._context.create_buffer(required_size, dtype=argument.dtype)
            for argument in self._input_arguments
        )
        self._input_buffers = buffers
        self._input_capacity = required_size
        return buffers

    def _ensure_checksum_buffer(self, required_size: int) -> DeviceBuffer[Scalar]:
        if (
            self._checksum_buffer is not None
            and self._checksum_capacity >= required_size
        ):
            return self._checksum_buffer

        # Release the old checksum buffer before reallocating, keeping loaded
        # input buffers intact.
        self._checksum_buffer = None
        self._checksum_capacity = 0

        buffer = self._context.create_buffer(required_size, dtype=self._checksum_dtype)
        self._checksum_buffer = buffer
        self._checksum_capacity = required_size
        return buffer

    def _invalidate_loaded_inputs(self) -> None:
        self._loaded_domain = None
        self._loaded_batch_size = 0
        self._loaded_inputs_token = None

    def _require_loaded_inputs(self, *, domain: str, batch_size: int) -> None:
        if self._input_buffers is None or self._loaded_domain is None:
            raise RuntimeError(
                f"throughput inputs must be loaded before launching for domain "
                f"{domain!r}"
            )
        if self._loaded_domain != domain:
            raise ValueError(
                f"loaded throughput inputs belong to domain {self._loaded_domain!r}, "
                f"not {domain!r}"
            )
        if batch_size > self._loaded_batch_size:
            raise ValueError(
                f"requested batch_size ({batch_size}) exceeds loaded inputs "
                f"({self._loaded_batch_size}) for domain {domain!r}"
            )

    def _kernel_arguments(
        self,
        *,
        num_passes: int,
        batch_size: int,
        checksum_buffer: DeviceBuffer[Scalar],
    ) -> tuple[DeviceBuffer[Any] | Scalar, ...]:
        assert self._input_buffers is not None
        return (
            np.uint32(num_passes),
            np.uint32(0),
            np.uint64(batch_size),
            checksum_buffer,
            *self._input_buffers,
        )


def check_deadline(deadline: float, domain: str, *, detail: str | None = None) -> float:
    if not isfinite(deadline):
        raise ValueError(
            f"throughput deadline for domain {domain!r} must be finite (got {deadline})"
        )
    remaining_s = deadline - monotonic()
    if remaining_s <= 0.0:
        raise ThroughputDeadlineExceeded(domain, detail)
    return remaining_s


def parse_throughput_spec(
    spec: KernelSpec,
) -> tuple[np.dtype[Any], tuple[KernelArgument, ...]]:
    arguments = iter(spec.arguments)
    checksum_dtype: np.dtype[Any] | None = None

    for name, is_pointer, expected_dtype in _THROUGHPUT_ARGUMENTS:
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
                f"throughput protocol expects {name!r} as a {expected_kind} "
                f"(got {actual})"
            )

        actual_dtype = np.dtype(argument.dtype)
        if expected_dtype is not None and actual_dtype != np.dtype(expected_dtype):
            raise ValueError(
                f"{name} must have dtype {expected_dtype} (got {actual_dtype})"
            )
        if name == "checksums":
            checksum_dtype = actual_dtype

    assert checksum_dtype is not None
    if checksum_dtype.kind != "u" or checksum_dtype.itemsize not in (2, 4, 8):
        raise ValueError(
            "checksums must have dtype uint16, uint32, or uint64 "
            f"(got {checksum_dtype})"
        )

    input_arguments = tuple(arguments)
    if not input_arguments:
        raise ValueError("throughput kernel must declare at least one input argument")
    if not all(argument.is_pointer for argument in input_arguments):
        raise ValueError("throughput kernel input arguments must be pointers")

    return checksum_dtype, input_arguments


def _num_threads(launch_config: LaunchConfig) -> int:
    return prod(launch_config.grid_dim) * prod(launch_config.block_dim)


def _format_discard_summary(
    *, throttled_discards: int, unavailable_discards: int, min_clock_hz: float
) -> str | None:
    parts = []
    if throttled_discards:
        launches = "launch" if throttled_discards == 1 else "launches"
        parts.append(
            f"discarded {throttled_discards} {launches} with GPU clock "
            f"below {min_clock_hz / 1e9:g} GHz"
        )
    if unavailable_discards:
        launches = "launch" if unavailable_discards == 1 else "launches"
        parts.append(
            f"discarded {unavailable_discards} {launches} because the GPU clock "
            "was unavailable"
        )
    return ", ".join(parts) if parts else None
