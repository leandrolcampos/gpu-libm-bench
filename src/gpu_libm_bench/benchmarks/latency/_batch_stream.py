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

"""Reading and validating latency input batches."""

from collections.abc import Iterator

from gpu_libm_bench.inputs import InputBatch


def next_checked_batch(
    batches: Iterator[InputBatch], *, domain: str, expected_size: int
) -> InputBatch:
    try:
        batch = next(batches)
    except StopIteration as error:
        raise RuntimeError(
            f"latency input generator for domain {domain!r} ran out of batches "
            f"while requesting {expected_size} tuples"
        ) from error

    if batch.domain != domain:
        raise ValueError(
            f"latency batch domain {batch.domain!r} does not match "
            f"expected domain {domain!r}"
        )
    actual_size = batch.size if batch.inputs else 0
    if actual_size != expected_size:
        raise ValueError(
            f"latency batch for domain {domain!r} must contain {expected_size} tuples "
            f"(got {actual_size})"
        )
    return batch
