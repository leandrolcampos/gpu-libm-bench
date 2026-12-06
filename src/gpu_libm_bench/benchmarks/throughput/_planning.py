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

"""Throughput launch planning."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import floor, isfinite

import numpy as np

from gpu_libm_bench.gpu import (
    DeviceInfo,
    DeviceKernel,
    KernelAttribute,
    LaunchConfig,
)

from ._runner import BATCH_SIZE_MAX, parse_throughput_spec

_GROUPS_MULTIPLE = 4


# ===----------------------------------------------------------------------=== #
# Launch plans
# ===----------------------------------------------------------------------=== #


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputLaunchPlan:
    unroll_factor: int
    block_size: int
    grid_size: int
    num_groups_per_thread: int

    def __post_init__(self) -> None:
        for name in (
            "unroll_factor",
            "block_size",
            "grid_size",
            "num_groups_per_thread",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer (got {value!r})")

        if self.num_groups_per_thread % _GROUPS_MULTIPLE != 0:
            raise ValueError(
                f"num_groups_per_thread must be a multiple of {_GROUPS_MULTIPLE} "
                f"(got {self.num_groups_per_thread})"
            )

    @property
    def num_threads(self) -> int:
        return self.grid_size * self.block_size

    @property
    def batch_size(self) -> int:
        return self.num_groups_per_thread * self.num_threads * self.unroll_factor

    @property
    def launch_config(self) -> LaunchConfig:
        return LaunchConfig(
            grid_dim=(self.grid_size, 1, 1),
            block_dim=(self.block_size, 1, 1),
            dynamic_shared_memory_bytes=0,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ThroughputSearchPlan:
    candidates: tuple[ThroughputLaunchPlan, ...]
    # One of the candidates, used for warmup and the initial pass-cost probe.
    probe_candidate: ThroughputLaunchPlan
    input_tuple_bytes: int
    checksum_bytes_per_thread: int
    memory_limit_bytes: int

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError(
                "throughput search plan must contain at least one candidate"
            )
        if self.probe_candidate not in self.candidates:
            raise ValueError(
                "probe_candidate must be one of the search plan candidates"
            )
        for name in (
            "input_tuple_bytes",
            "checksum_bytes_per_thread",
            "memory_limit_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer (got {value!r})")

        keys = [
            (candidate.unroll_factor, candidate.block_size, candidate.grid_size)
            for candidate in self.candidates
        ]
        if len(set(keys)) != len(keys):
            raise ValueError("throughput search plan cannot contain duplicate triples")

        for candidate in self.candidates:
            required_bytes = (
                2 * candidate.batch_size * self.input_tuple_bytes
                + 2 * candidate.num_threads * self.checksum_bytes_per_thread
            )
            if required_bytes > self.memory_limit_bytes:
                triple = (
                    candidate.unroll_factor,
                    candidate.block_size,
                    candidate.grid_size,
                )
                raise ValueError(
                    f"candidate launch plan {triple} requires {required_bytes} bytes, "
                    f"exceeding memory_limit_bytes ({self.memory_limit_bytes})"
                )

    @property
    def max_batch_size(self) -> int:
        return max(candidate.batch_size for candidate in self.candidates)


# ===----------------------------------------------------------------------=== #
# Geometry planning
# ===----------------------------------------------------------------------=== #


def plan_throughput_geometries(
    device_info: DeviceInfo,
    kernels: Mapping[int, DeviceKernel],
    *,
    unroll_factors: Sequence[int],
    block_sizes: Sequence[int],
    waves_per_grid: Sequence[int],
    min_batch_size: int,
    max_memory_ratio: float,
) -> ThroughputSearchPlan:
    _validate_planning_inputs(
        device_info,
        kernels,
        unroll_factors=unroll_factors,
        block_sizes=block_sizes,
        waves_per_grid=waves_per_grid,
        min_batch_size=min_batch_size,
        max_memory_ratio=max_memory_ratio,
    )

    # The probe uses the first candidate in canonical order to break a full tie.
    ordered_unrolls = sorted(unroll_factors)
    ordered_blocks = sorted(block_sizes, reverse=True)
    ordered_waves = sorted(waves_per_grid)

    first_spec = kernels[ordered_unrolls[0]].spec
    for factor in ordered_unrolls[1:]:
        if kernels[factor].spec != first_spec:
            raise ValueError(
                f"throughput kernels must share the same kernel spec (unroll factor "
                f"{factor} differs from {ordered_unrolls[0]})"
            )

    checksum_dtype, input_arguments = parse_throughput_spec(first_spec)
    input_tuple_bytes = sum(
        np.dtype(argument.dtype).itemsize for argument in input_arguments
    )
    checksum_bytes_per_thread = checksum_dtype.itemsize
    fallback_memory_limit_bytes = 256 << 20
    memory_limit_bytes = (
        floor(max_memory_ratio * device_info.total_memory_bytes)
        if device_info.total_memory_bytes > 0
        else fallback_memory_limit_bytes
    )

    candidates: list[ThroughputLaunchPlan] = []
    resident_threads_by_block: dict[tuple[int, int], int] = {}
    saw_viable_block = False

    for unroll_factor in ordered_unrolls:
        kernel = kernels[unroll_factor]
        viable_blocks = _find_viable_blocks(
            device_info, kernel, block_sizes=ordered_blocks
        )
        if not viable_blocks:
            continue
        saw_viable_block = True

        resident_threads_by_block.update(
            {
                (unroll_factor, block_size): resident_blocks * block_size
                for block_size, resident_blocks in viable_blocks
            }
        )
        candidates.extend(
            _plan_candidates_for_unroll(
                device_info,
                unroll_factor=unroll_factor,
                viable_blocks=viable_blocks,
                waves_per_grid=ordered_waves,
                min_batch_size=min_batch_size,
                input_tuple_bytes=input_tuple_bytes,
                checksum_bytes_per_thread=checksum_bytes_per_thread,
                memory_limit_bytes=memory_limit_bytes,
            )
        )

    if not candidates:
        if not saw_viable_block:
            raise RuntimeError(
                "throughput planning found no viable block size for any configured "
                f"unroll factor {ordered_unrolls}"
            )
        raise RuntimeError(
            "throughput planning discarded all candidate geometries under the "
            f"{memory_limit_bytes} byte memory limit for min_batch_size="
            f"{min_batch_size}. Increase metric.batch.max_memory_ratio, lower "
            "metric.batch.min_size, or reduce metric.geometry.waves_per_grid."
        )

    ordered_candidates = tuple(candidates)
    return ThroughputSearchPlan(
        candidates=ordered_candidates,
        probe_candidate=_select_probe_candidate(
            ordered_candidates, resident_threads_by_block=resident_threads_by_block
        ),
        input_tuple_bytes=input_tuple_bytes,
        checksum_bytes_per_thread=checksum_bytes_per_thread,
        memory_limit_bytes=memory_limit_bytes,
    )


# ===----------------------------------------------------------------------=== #
# Validation
# ===----------------------------------------------------------------------=== #


def validate_planning_parameters(
    *,
    unroll_factors: Sequence[int],
    block_sizes: Sequence[int],
    waves_per_grid: Sequence[int],
    min_batch_size: int,
    max_memory_ratio: float,
    diagnostic_names: Mapping[str, str] | None = None,
) -> None:
    names = {} if diagnostic_names is None else diagnostic_names
    for name, values in (
        ("unroll_factors", unroll_factors),
        ("block_sizes", block_sizes),
        ("waves_per_grid", waves_per_grid),
    ):
        if (
            not values
            or any(type(value) is not int or value <= 0 for value in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(
                f"{names.get(name, name)} must contain one or more distinct positive "
                f"integers (got {values!r})"
            )

    if type(min_batch_size) is not int or min_batch_size <= 0:
        raise ValueError(
            f"{names.get('min_batch_size', 'min_batch_size')} must be a positive "
            f"integer (got {min_batch_size!r})"
        )
    if (
        isinstance(max_memory_ratio, bool)
        or not isfinite(max_memory_ratio)
        or not (0.0 < max_memory_ratio <= 1.0)
    ):
        raise ValueError(
            f"{names.get('max_memory_ratio', 'max_memory_ratio')} must be in (0, 1] "
            f"(got {max_memory_ratio!r})"
        )


def validate_kernel_availability(
    kernels: Mapping[int, DeviceKernel], *, unroll_factors: Sequence[int]
) -> None:
    missing = [factor for factor in unroll_factors if factor not in kernels]
    if missing:
        raise ValueError(f"missing throughput kernels for unroll factors: {missing}")


def _validate_planning_inputs(
    device_info: DeviceInfo,
    kernels: Mapping[int, DeviceKernel],
    *,
    unroll_factors: Sequence[int],
    block_sizes: Sequence[int],
    waves_per_grid: Sequence[int],
    min_batch_size: int,
    max_memory_ratio: float,
) -> None:
    validate_planning_parameters(
        unroll_factors=unroll_factors,
        block_sizes=block_sizes,
        waves_per_grid=waves_per_grid,
        min_batch_size=min_batch_size,
        max_memory_ratio=max_memory_ratio,
    )
    validate_kernel_availability(kernels, unroll_factors=unroll_factors)

    if device_info.multiprocessor_count <= 0:
        raise ValueError("device_info.multiprocessor_count must be positive")
    if device_info.warp_size <= 0:
        raise ValueError("device_info.warp_size must be positive")
    limits = device_info.launch_limits
    if (
        limits.max_threads_per_block <= 0
        or limits.max_block_dim[0] <= 0
        or limits.max_grid_dim[0] <= 0
    ):
        raise ValueError("device_info.launch_limits must be positive")


# ===----------------------------------------------------------------------=== #
# Candidate generation
# ===----------------------------------------------------------------------=== #


def _find_viable_blocks(
    device_info: DeviceInfo,
    kernel: DeviceKernel,
    *,
    block_sizes: Sequence[int],
) -> list[tuple[int, int]]:
    limits = device_info.launch_limits
    warp_size = device_info.warp_size
    max_threads_per_block = min(
        limits.max_threads_per_block,
        limits.max_block_dim[0],
        kernel.get_attribute(KernelAttribute.MAX_THREADS_PER_BLOCK),
    )

    viable: list[tuple[int, int]] = []
    for block_size in block_sizes:
        if block_size > max_threads_per_block or block_size % warp_size != 0:
            continue
        resident_blocks = kernel.get_max_active_blocks_per_multiprocessor(
            threads_per_block=block_size
        )
        if resident_blocks > 0:
            viable.append((block_size, resident_blocks))

    if viable:
        return viable

    # Keep the variant eligible when none of the configured blocks can launch.
    tried = set(block_sizes)
    for warps in range(max_threads_per_block // warp_size, 0, -1):
        block_size = warps * warp_size
        if block_size in tried:
            continue
        resident_blocks = kernel.get_max_active_blocks_per_multiprocessor(
            threads_per_block=block_size
        )
        if resident_blocks > 0:
            return [(block_size, resident_blocks)]

    return []


def _plan_candidates_for_unroll(
    device_info: DeviceInfo,
    *,
    unroll_factor: int,
    viable_blocks: Sequence[tuple[int, int]],
    waves_per_grid: Sequence[int],
    min_batch_size: int,
    input_tuple_bytes: int,
    checksum_bytes_per_thread: int,
    memory_limit_bytes: int,
) -> list[ThroughputLaunchPlan]:
    candidates = []
    max_grid_size = device_info.launch_limits.max_grid_dim[0]
    for block_size, resident_blocks in viable_blocks:
        blocks_per_wave = device_info.multiprocessor_count * resident_blocks
        # Clamping can make different wave counts produce the same grid.
        grid_sizes = dict.fromkeys(
            min(waves * blocks_per_wave, max_grid_size) for waves in waves_per_grid
        )
        for grid_size in grid_sizes:
            candidate = _build_launch_plan(
                unroll_factor=unroll_factor,
                block_size=block_size,
                grid_size=grid_size,
                min_batch_size=min_batch_size,
                input_tuple_bytes=input_tuple_bytes,
                checksum_bytes_per_thread=checksum_bytes_per_thread,
                memory_limit_bytes=memory_limit_bytes,
            )
            if candidate is not None:
                candidates.append(candidate)

    return candidates


def _build_launch_plan(
    *,
    unroll_factor: int,
    block_size: int,
    grid_size: int,
    min_batch_size: int,
    input_tuple_bytes: int,
    checksum_bytes_per_thread: int,
    memory_limit_bytes: int,
) -> ThroughputLaunchPlan | None:
    num_threads = grid_size * block_size
    # Reserve 2x memory for the 2x_groups and 2x_grid contrasts so batch_size
    # stays invariant whether stationarity checks are enabled or disabled.
    available_input_bytes = (
        memory_limit_bytes - 2 * num_threads * checksum_bytes_per_thread
    )
    if available_input_bytes <= 0:
        return None

    max_batch_vram = min(
        available_input_bytes // (2 * input_tuple_bytes),
        BATCH_SIZE_MAX // 2,
    )
    step = num_threads * unroll_factor
    max_groups = _GROUPS_MULTIPLE * (max_batch_vram // (_GROUPS_MULTIPLE * step))
    groups_for_min_batch = (min_batch_size + step - 1) // step
    min_viable_groups = _GROUPS_MULTIPLE * (
        (groups_for_min_batch + _GROUPS_MULTIPLE - 1) // _GROUPS_MULTIPLE
    )
    if max_groups < min_viable_groups:
        return None

    target_groups_per_thread = 16
    base_groups = max(target_groups_per_thread, min_viable_groups)
    num_groups_per_thread = min(base_groups, max_groups)

    return ThroughputLaunchPlan(
        unroll_factor=unroll_factor,
        block_size=block_size,
        grid_size=grid_size,
        num_groups_per_thread=num_groups_per_thread,
    )


def _select_probe_candidate(
    candidates: tuple[ThroughputLaunchPlan, ...],
    *,
    resident_threads_by_block: Mapping[tuple[int, int], int],
) -> ThroughputLaunchPlan:
    preferred_unroll_factor = 4
    preferred_block_size = 256

    # A complete tie keeps the first candidate in canonical order.
    return min(
        candidates,
        key=lambda candidate: (
            candidate.unroll_factor > preferred_unroll_factor,
            abs(candidate.unroll_factor - preferred_unroll_factor),
            -resident_threads_by_block[candidate.unroll_factor, candidate.block_size],
            abs(candidate.block_size - preferred_block_size),
            candidate.grid_size,
        ),
    )
