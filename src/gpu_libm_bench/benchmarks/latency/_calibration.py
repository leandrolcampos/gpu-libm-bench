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

"""Selection of unroll factor, chain length, and batch size."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, floor, isfinite, log, sqrt

_UNROLL_TIE_TOLERANCE = 1.005


@dataclass(frozen=True, slots=True)
class LatencyCalibration:
    unroll_factor: int
    pass_count: int
    chain_length: int
    batch_size: int
    timer_quantum_ns: float
    chain_step_ns: float | None = None
    fixed_cost_ns: float | None = None

    def __post_init__(self) -> None:
        if self.pass_count <= 0:
            raise ValueError("pass_count must be positive")
        validate_chain_length(
            unroll_factor=self.unroll_factor, chain_length=self.chain_length
        )
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not isfinite(self.timer_quantum_ns) or self.timer_quantum_ns <= 0.0:
            raise ValueError("timer_quantum_ns must be finite and positive")
        if self.chain_step_ns is not None and (
            not isfinite(self.chain_step_ns) or self.chain_step_ns <= 0.0
        ):
            raise ValueError("chain_step_ns must be finite and positive")
        if self.fixed_cost_ns is not None and (
            not isfinite(self.fixed_cost_ns) or self.fixed_cost_ns < 0.0
        ):
            raise ValueError("fixed_cost_ns must be finite and nonnegative")


def validate_chain_length(*, unroll_factor: int, chain_length: int) -> None:
    if unroll_factor <= 0 or chain_length <= 0 or chain_length % unroll_factor != 0:
        raise ValueError(
            "chain length must be a positive multiple of the unroll factor"
        )


def select_unroll_factor(candidates: Sequence[int], scores: Mapping[int, float]) -> int:
    best_score = min(scores[factor] for factor in candidates)
    tied = [
        factor
        for factor in candidates
        if scores[factor] <= _UNROLL_TIE_TOLERANCE * best_score
    ]

    # Within a tie, maximize unrolling up to 4 to hide loop-control overhead on
    # fast branches without bloating the instruction cache.
    bounded = [factor for factor in tied if factor <= 4]
    if bounded:
        return max(bounded)
    return min(tied)


def select_chain_length(
    *,
    chain_step_low_ns: float,
    chain_step_high_ns: float,
    fixed_cost_high_ns: float,
    timer_quantum_ns: float,
    min_length: int,
    max_length: int,
    min_pass_duration_us: float,
    max_pass_duration_us: float,
    max_fixed_cost_ratio: float,
    max_quantization_error: float,
) -> int:
    min_duration_ns = 1e3 * min_pass_duration_us
    max_duration_ns = 1e3 * max_pass_duration_us

    quantization_length = ceil(
        timer_quantum_ns / (max_quantization_error * chain_step_low_ns)
    )
    fixed_cost_length = ceil(
        fixed_cost_high_ns
        * (1.0 - max_fixed_cost_ratio)
        / (max_fixed_cost_ratio * chain_step_low_ns)
    )
    min_duration_length = ceil(
        max(0.0, min_duration_ns - fixed_cost_high_ns) / chain_step_low_ns
    )
    max_duration_length = max(min_length, floor(max_duration_ns / chain_step_high_ns))

    raw_length = min(
        max(min_length, quantization_length, fixed_cost_length, min_duration_length),
        max_duration_length,
        max_length,
    )
    power_of_two = 1 << (raw_length - 1).bit_length()
    if (
        chain_step_high_ns * power_of_two > max_duration_ns
        and power_of_two // 2 >= min_length
    ):
        return min(power_of_two // 2, max_length)
    return min(power_of_two, max_length)


def select_batch_size(
    *,
    chain_step_ns: float,
    pass_count: int,
    chain_length: int,
    min_size: int,
    max_size: int,
    min_duration_ms: float,
    max_duration_ms: float,
) -> int:
    if max_size <= min_size:
        return min_size

    observation_ns = max(pass_count * chain_length * chain_step_ns, 1e-6)
    min_ns = 1e6 * min_duration_ms
    max_ns = 1e6 * max_duration_ms
    center_ns = sqrt(min_ns * max_ns)

    candidates: list[int] = []
    size = 1 << (min_size - 1).bit_length()
    while size <= max_size:
        candidates.append(size)
        size *= 2
    if not candidates:
        return min_size

    in_window = [
        candidate
        for candidate in candidates
        if min_ns <= candidate * observation_ns <= max_ns
    ]
    pool = in_window if in_window else candidates
    return min(
        pool, key=lambda candidate: abs(log((candidate * observation_ns) / center_ns))
    )
