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

"""Reading, validating, and preparing benchmark input batches."""

from collections.abc import Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

from gpu_libm_bench.inputs import InputBatch
from gpu_libm_bench.kernels import KernelArgument
from gpu_libm_bench.types import Scalar


def next_checked_batch(
    batches: Iterator[InputBatch],
    *,
    expected_domain: str,
    expected_size: int,
    metric_name: str,
) -> InputBatch:
    try:
        batch = next(batches)
    except StopIteration as error:
        raise RuntimeError(
            f"{metric_name} input generator for domain {expected_domain!r} ran out "
            f"of batches while requesting {expected_size} tuples"
        ) from error

    if batch.domain != expected_domain:
        raise ValueError(
            f"{metric_name} batch domain {batch.domain!r} does not match "
            f"expected domain {expected_domain!r}"
        )
    if batch.size != expected_size:
        raise ValueError(
            f"{metric_name} batch for domain {expected_domain!r} must contain "
            f"{expected_size} tuples (got {batch.size})"
        )
    return batch


def prepare_input_arrays(
    batch: InputBatch, *, input_specs: Sequence[KernelArgument], metric_name: str
) -> tuple[NDArray[Scalar], ...]:
    expected_names = {spec.name for spec in input_specs}
    actual_names = batch.inputs.keys()
    if actual_names != expected_names:
        raise ValueError(
            f"{metric_name} inputs for domain {batch.domain!r} must match the kernel "
            f"input names (missing {sorted(expected_names - actual_names)}, "
            f"unexpected {sorted(actual_names - expected_names)})"
        )
    if batch.size == 0:
        raise ValueError(
            f"{metric_name} inputs must be nonempty for domain {batch.domain!r}"
        )

    arrays: list[NDArray[Scalar]] = []
    for spec in input_specs:
        source = batch.inputs[spec.name]
        if source.dtype != np.dtype(spec.dtype):
            raise ValueError(
                f"{metric_name} input {spec.name!r} must have dtype {spec.dtype}"
            )
        arrays.append(np.ascontiguousarray(source))

    return tuple(arrays)
