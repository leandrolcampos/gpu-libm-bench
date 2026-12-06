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

"""Reading and validating benchmark input batches."""

from collections.abc import Iterator

from gpu_libm_bench.inputs import InputBatch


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
