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

"""Tests for reproducible input generation, lazy batching, and stream spawning."""

from itertools import islice
from unittest.mock import Mock

import numpy as np
import pytest

from gpu_libm_bench import inputs
from gpu_libm_bench.configs import (
    ArgumentConfig,
    RandomGeneratorConfig,
    SignatureConfig,
)
from gpu_libm_bench.distributions import Uniform

SIGNATURE = SignatureConfig("float", [ArgumentConfig("x", "float", "input")])
INPUTS = {"x": {"distribution": "uniform", "low": -1, "high": 1}}
GENERATOR_CONFIG = RandomGeneratorConfig(name="random", inputs=INPUTS)


def test_input_batch_size_and_slicing() -> None:
    batch = inputs.InputBatch(
        domain="core",
        inputs={
            "x": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
            "y": np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64),
        },
    )

    assert batch.size == 4
    sliced = batch[1:3]
    assert sliced.domain == "core"
    assert sliced.size == 2
    np.testing.assert_array_equal(sliced.inputs["x"], [2.0, 3.0])
    np.testing.assert_array_equal(sliced.inputs["y"], [20.0, 30.0])

    with pytest.raises(TypeError, match="slices"):
        _ = batch[0]  # type: ignore[index]


def test_input_batch_validates_inputs() -> None:
    with pytest.raises(ValueError, match="at least one input"):
        inputs.InputBatch(domain="core", inputs={})

    with pytest.raises(TypeError, match="NumPy array"):
        inputs.InputBatch(
            domain="core",
            inputs={"x": [1.0, 2.0]},  # type: ignore[dict-item]
        )

    with pytest.raises(ValueError, match="one-dimensional"):
        inputs.InputBatch(
            domain="core",
            inputs={"x": np.zeros((2, 2), dtype=np.float32)},
        )

    with pytest.raises(ValueError, match="same length"):
        inputs.InputBatch(
            domain="core",
            inputs={
                "x": np.array([1.0, 2.0], dtype=np.float32),
                "y": np.array([1.0], dtype=np.float32),
            },
        )


def test_factory_rejects_unknown_arguments() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'unknown'"):
        inputs.InputGenerator.from_config(
            GENERATOR_CONFIG,
            SIGNATURE,
            domain="core",
            rng=np.random.default_rng(42),
            unknown=True,
        )


def test_random_generator_requires_numpy_rng() -> None:
    with pytest.raises(TypeError, match="rng must be a NumPy Generator"):
        inputs.InputGenerator.from_config(
            GENERATOR_CONFIG, SIGNATURE, domain="core", rng=None
        )


def test_random_generator_uses_distinct_input_streams() -> None:
    signature = SignatureConfig(
        "void",
        [
            ArgumentConfig("x", "float", "input"),
            ArgumentConfig("y", "float", "input"),
            ArgumentConfig("out", "double*", "output"),
        ],
    )
    generator = inputs.InputGenerator.from_config(
        RandomGeneratorConfig(
            name="random", inputs={"x": INPUTS["x"], "y": INPUTS["x"]}
        ),
        signature,
        domain="paired",
        rng=np.random.default_rng(42),
    )

    batch = generator.batch(32)

    assert generator.domain == "paired"
    assert batch.domain == "paired"
    assert batch.size == 32
    assert set(batch.inputs) == {"x", "y"}
    assert not np.array_equal(batch.inputs["x"], batch.inputs["y"])


def test_generator_description_preserves_input_order_without_consuming_rng() -> None:
    distributions = {
        "x": Uniform(low=-1, high=1, dtype=np.float32),
        "y": Uniform(low=2, high=3, dtype=np.float64),
    }
    generator = inputs.RandomGenerator(
        distributions, domain="paired", rng=np.random.default_rng(42)
    )
    reference = inputs.RandomGenerator(
        distributions, domain="paired", rng=np.random.default_rng(42)
    )

    description = str(generator)
    assert description == "x: uniform(-1, 1)\ny: uniform(2, 3)"

    actual = generator.batch(16)
    expected = reference.batch(16)

    for name in distributions:
        np.testing.assert_array_equal(actual.inputs[name], expected.inputs[name])


@pytest.mark.parametrize(
    ("batch_size", "error"), [(0, ValueError), (True, TypeError), (1.5, TypeError)]
)
def test_invalid_batch_size_is_rejected(
    batch_size: int | float, error: type[Exception]
) -> None:
    generator = inputs.InputGenerator.from_config(
        GENERATOR_CONFIG,
        SIGNATURE,
        domain="core",
        rng=np.random.default_rng(42),
    )

    with pytest.raises(error, match="batch_size"):
        generator.batches(batch_size)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("num_batches", "error"), [(0, ValueError), (True, TypeError), (1.5, TypeError)]
)
def test_invalid_num_batches_is_rejected(
    num_batches: int | float, error: type[Exception]
) -> None:
    generator = inputs.InputGenerator.from_config(
        GENERATOR_CONFIG,
        SIGNATURE,
        domain="core",
        rng=np.random.default_rng(42),
    )

    with pytest.raises(error, match="num_batches"):
        generator.batches(4, num_batches=num_batches)  # type: ignore[arg-type]


def test_batch_iteration_supports_finite_and_unbounded_streams() -> None:
    generator = inputs.InputGenerator.from_config(
        GENERATOR_CONFIG,
        SIGNATURE,
        domain="core",
        rng=np.random.default_rng(42),
    )

    first = list(generator.batches(3, num_batches=4))
    second = list(generator.batches(3, num_batches=4))
    unbounded = list(islice(generator.batches(3), 4))

    assert [batch.size for batch in first] == [3, 3, 3, 3]
    for left, right, stream in zip(first, second, unbounded, strict=True):
        np.testing.assert_array_equal(left.inputs["x"], right.inputs["x"])
        np.testing.assert_array_equal(left.inputs["x"], stream.inputs["x"])


def test_batch_stream_is_invariant_across_batch_sizes() -> None:
    generator = inputs.InputGenerator.from_config(
        GENERATOR_CONFIG,
        SIGNATURE,
        domain="core",
        rng=np.random.default_rng(42),
    )

    single = generator.batch(16).inputs["x"]
    chunked = np.concatenate(
        [batch.inputs["x"] for batch in generator.batches(4, num_batches=4)]
    )

    np.testing.assert_array_equal(single.view(np.uint32), chunked.view(np.uint32))


def test_batch_iterators_are_lazy_and_independent() -> None:
    distribution = Mock(wraps=Uniform(low=-1, high=1, dtype=np.float32))
    generator = inputs.RandomGenerator(
        {"x": distribution},
        domain="core",
        rng=np.random.default_rng(42),
    )
    left = generator.batches(2, num_batches=3)
    right = generator.batches(2, num_batches=3)
    distribution.assert_not_called()

    first = next(left)
    second = next(left)
    repeated = next(right)

    np.testing.assert_array_equal(first.inputs["x"], repeated.inputs["x"])
    assert not np.array_equal(first.inputs["x"], second.inputs["x"])
    assert [batch.size for batch in left] == [2]
    assert [batch.size for batch in right] == [2, 2]


@pytest.mark.parametrize(
    ("num_generators", "error"), [(0, ValueError), (True, TypeError), (1.5, TypeError)]
)
def test_spawn_rejects_invalid_num_generators(
    num_generators: int | float, error: type[Exception]
) -> None:
    generator = inputs.InputGenerator.from_config(
        GENERATOR_CONFIG,
        SIGNATURE,
        domain="core",
        rng=np.random.default_rng(42),
    )

    with pytest.raises(error, match="num_generators"):
        generator.spawn(num_generators)  # type: ignore[arg-type]


def test_spawn_is_pure_idempotent_and_produces_independent_streams() -> None:
    generator = inputs.InputGenerator.from_config(
        GENERATOR_CONFIG,
        SIGNATURE,
        domain="core",
        rng=np.random.default_rng(42),
    )
    parent_before = generator.batch(32).inputs["x"]

    first_triple = generator.spawn(3)
    second_triple = generator.spawn(3)
    parent_after = generator.batch(32).inputs["x"]

    assert [child.domain for child in first_triple] == ["core", "core", "core"]
    np.testing.assert_array_equal(parent_before, parent_after)

    samples = [child.batch(32).inputs["x"] for child in first_triple]
    repeated = [child.batch(32).inputs["x"] for child in second_triple]

    for left, right in zip(samples, repeated, strict=True):
        np.testing.assert_array_equal(left, right)

    assert not np.array_equal(samples[0], samples[1])
    assert not np.array_equal(samples[0], samples[2])
    assert not np.array_equal(samples[1], samples[2])
    assert not np.array_equal(samples[0], parent_before)
