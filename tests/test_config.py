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

"""Tests for loading and validation of build and experiment configurations."""

from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

from gpu_libm_bench.benchmarks.throughput import validate_throughput_config
from gpu_libm_bench.configs import (
    ArgumentConfig,
    LatencyConfig,
    MetricConfig,
    register_config_schema,
    validate_build_config,
    validate_experiment_config,
)
from gpu_libm_bench.inputs import InputGenerator


@pytest.fixture
def build_config() -> DictConfig:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        return compose(
            config_name="build_config",
            overrides=["backend=cuda", "+library=llvm-libm"],
        )


@pytest.fixture
def experiment_config() -> DictConfig:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        return compose(
            config_name="experiment_config",
            overrides=[
                "function=expf",
                "metric=latency",
                "backend=cuda",
                "run.libraries=[llvm-libm]",
            ],
        )


def test_library_function_uses_its_name_as_the_default_symbol(
    build_config: DictConfig,
    experiment_config: DictConfig,
) -> None:
    build_library = validate_build_config(build_config).library
    assert build_library is not None
    experiment_library = validate_experiment_config(experiment_config).libraries[
        "llvm-libm"
    ]

    for library in (build_library, experiment_library):
        assert library.symbol_for("expf") == "expf"
        with pytest.raises(KeyError, match="logf"):
            library.symbol_for("logf")


def test_library_function_resolves_an_alias(build_config: DictConfig) -> None:
    build_config.library.functions.expf.symbol = "__nv_expf"

    library = validate_build_config(build_config).library

    assert library is not None
    assert library.symbol_for("expf") == "__nv_expf"


def test_latency_metric_config_loads_packaged_defaults(
    experiment_config: DictConfig,
) -> None:
    metric = validate_experiment_config(experiment_config).metric

    assert isinstance(metric, LatencyConfig)
    assert metric.name == "latency"
    assert metric.unit == "ns/call"
    assert metric.case_timeout_s == 60.0
    assert metric.batch.min_size == 1
    assert metric.batch.max_size == 2048
    assert metric.chain.unroll_factors == [1, 2, 4, 8]
    assert metric.chain.num_passes == 2
    assert metric.chain.min_length == 64
    assert metric.chain.max_length == 16384
    assert metric.chain.discount_dependency_cost is True
    assert metric.collection.min_observations == 2048
    assert metric.collection.max_observations == 32768
    assert metric.collection.max_relative_error == pytest.approx(0.015)
    assert metric.stationarity_check.enabled is True
    assert metric.warmup.initial_launches == 4
    assert metric.warmup.between_kernel_launches == 1


@pytest.mark.parametrize(
    ("metric_overrides", "error"),
    [
        ((), None),
        (("metric.geometry.unroll_factors=[3]",), r"metric\.geometry\.unroll_factors"),
        (("metric.geometry.block_sizes=[128,128]",), r"metric\.geometry\.block_sizes"),
        (("metric.batch.min_size=0",), r"metric\.batch\.min_size"),
        (("metric.batch.max_memory_ratio=1.1",), r"metric\.batch\.max_memory_ratio"),
        (
            (
                "metric.passes.min_passes=4294967295",
                "metric.passes.max_passes=4294967295",
            ),
            r"metric\.passes\.min_passes must be an integer in \[1, 2147483647\]",
        ),
        (("metric.passes.max_passes=2147483648",), r"metric\.passes\.max_passes"),
        (
            ("metric.search.max_screening_duration_ms=0.1",),
            r"metric\.search\.max_screening_duration_ms",
        ),
        (
            ("metric.collection.min_observations=1",),
            r"metric\.collection\.min_observations",
        ),
    ],
)
def test_throughput_metric_loads_and_validates_its_schema(
    metric_overrides: tuple[str, ...], error: str | None
) -> None:
    from gpu_libm_bench.configs import ThroughputConfig

    register_config_schema()
    overrides = [
        "function=expf",
        "metric=throughput",
        "backend=cuda",
        *metric_overrides,
    ]
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        metric = validate_experiment_config(
            compose(config_name="experiment_config", overrides=overrides)
        ).metric

    assert isinstance(metric, ThroughputConfig)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            validate_throughput_config(metric)
    else:
        validate_throughput_config(metric)
        assert metric.case_timeout_s == 60.0
        assert metric.batch.min_size == 1 << 20
        assert metric.geometry.unroll_factors == [1, 2, 4, 8]
        assert metric.passes.max_passes == 65536
        assert metric.search.num_finalists == 4
        assert metric.collection.max_observations == 64


def test_other_metrics_use_their_own_schema() -> None:
    @dataclass
    class CustomMetricConfig(MetricConfig):
        batch_size: int

    register_config_schema()
    ConfigStore.instance().store(
        group="metric",
        name="_test_custom",
        node=CustomMetricConfig(name="custom", unit="calls", batch_size=32),
        replace=True,
    )

    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        config = compose(
            config_name="experiment_config",
            overrides=[
                "function=expf",
                "metric=_test_custom",
                "backend=cuda",
                "run.libraries=[llvm-libm]",
                "metric.batch_size=64",
            ],
        )

    metric = validate_experiment_config(config).metric
    assert isinstance(metric, CustomMetricConfig)
    assert metric.batch_size == 64


def test_nvvm_reflect_accepts_hydra_overrides() -> None:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        config = compose(
            config_name="build_config",
            overrides=[
                "backend=cuda",
                "+library=libdevice",
                "library.nvvm_reflect.cuda-prec-sqrt.value=false",
            ],
        )

    library = validate_build_config(config).library
    assert library is not None
    assert library.nvvm_reflect["cuda-prec-sqrt"].value is False


def test_build_configuration_allows_no_library() -> None:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        config = compose(config_name="build_config", overrides=["backend=cuda"])

    assert validate_build_config(config).library is None


@pytest.mark.parametrize("field", ["backend.name", "library.name"])
def test_build_rejects_empty_names(build_config: DictConfig, field: str) -> None:
    OmegaConf.update(build_config, field, " ")
    with pytest.raises(ValueError, match=f"{field} must not be empty"):
        validate_build_config(build_config)


@pytest.mark.parametrize("symbol", ["", " "])
def test_library_function_rejects_an_empty_symbol(
    build_config: DictConfig, symbol: str
) -> None:
    build_config.library.functions.expf.symbol = symbol

    with pytest.raises(ValueError, match="function 'expf'.*symbol must not be empty"):
        validate_build_config(build_config)


def test_build_library_availability_is_not_checked_during_config_validation(
    build_config: DictConfig,
) -> None:
    build_config.library.backends = {}

    config = validate_build_config(build_config)

    assert config.library is not None
    assert config.library.backends == {}


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("backend.name", "backend.name must not be empty"),
        ("libraries.llvm-libm.name", "library.name must not be empty"),
    ],
)
def test_experiment_rejects_empty_names(
    experiment_config: DictConfig, field: str, message: str
) -> None:
    OmegaConf.update(experiment_config, field, " ")
    with pytest.raises(ValueError, match=message):
        validate_experiment_config(experiment_config)


def test_experiment_requires_input_domains(experiment_config: DictConfig) -> None:
    experiment_config.function.domains = {}
    with pytest.raises(ValueError, match="function.domains"):
        validate_experiment_config(experiment_config)


@pytest.mark.parametrize("domains", [[], ["missing"], ["core", "core"]])
def test_invalid_domain_selection(
    experiment_config: DictConfig, domains: list[str]
) -> None:
    experiment_config.run.domains = domains
    with pytest.raises(ValueError, match="run.domains"):
        validate_experiment_config(experiment_config)


@pytest.mark.parametrize(
    ("argument", "message"),
    [
        (ArgumentConfig(name="x", type="float", role="input"), "unique"),
        (ArgumentConfig(name="y", type="float", role="inout"), "roles"),
    ],
)
def test_signature_arguments_must_have_unique_names_and_valid_roles(
    experiment_config: DictConfig, argument: ArgumentConfig, message: str
) -> None:
    experiment_config.function.signature.arguments.append(argument)
    with pytest.raises(ValueError, match=message):
        validate_experiment_config(experiment_config)


def test_signature_requires_an_input_argument(experiment_config: DictConfig) -> None:
    experiment_config.function.signature.arguments[0].role = "output"
    with pytest.raises(ValueError, match="at least one input"):
        validate_experiment_config(experiment_config)


@pytest.mark.parametrize(
    ("names", "valid"),
    [([], False), (["x", "out"], False), (["x"], True)],
)
def test_domain_inputs_must_match_only_signature_inputs(
    experiment_config: DictConfig, names: list[str], valid: bool
) -> None:
    experiment_config.function.signature.arguments.append(
        ArgumentConfig(name="out", type="float*", role="output")
    )

    experiment_config.function.domains.finite_output.generator.inputs = {
        name: {"distribution": "uniform", "low": -1, "high": 1} for name in names
    }

    if valid:
        validate_experiment_config(experiment_config)
    else:
        with pytest.raises(
            ValueError, match="domain 'finite_output'.*signature input arguments"
        ):
            validate_experiment_config(experiment_config)


@pytest.mark.parametrize(
    "function_name",
    sorted(
        resource.name.removesuffix(".yaml")
        for resource in files("gpu_libm_bench.configs.yaml")
        .joinpath("function")
        .iterdir()
        if resource.is_file() and resource.name.endswith(".yaml")
    ),
)
def test_function_catalog_generates_inputs_for_every_domain(function_name: str) -> None:
    register_config_schema()
    with initialize_config_module(config_module="gpu_libm_bench.configs.yaml"):
        config = compose(
            config_name="experiment_config",
            overrides=[f"function={function_name}", "metric=latency", "backend=cuda"],
        )

    function = validate_experiment_config(config).function
    input_dtypes = {"_Float16": np.float16, "float": np.float32, "double": np.float64}
    expected_dtypes = {
        argument.name: np.dtype(input_dtypes[argument.type])
        for argument in function.signature.arguments
        if argument.role == "input"
    }

    batch_size = 4
    for name, domain in function.domains.items():
        generator = InputGenerator.from_config(
            domain.generator,
            function.signature,
            domain=name,
            rng=np.random.default_rng(42),
        )
        batch = generator.batch(batch_size)
        assert batch.domain == name
        assert {
            input_name: values.dtype for input_name, values in batch.inputs.items()
        } == expected_dtypes, name
        assert all(values.shape == (batch_size,) for values in batch.inputs.values()), (
            name
        )


def test_library_catalog_names_must_be_consistent(
    experiment_config: DictConfig,
) -> None:
    experiment_config.libraries["llvm-libm"].name = "other"
    with pytest.raises(ValueError, match="catalog keys"):
        validate_experiment_config(experiment_config)


def test_library_availability_is_not_checked_during_config_validation(
    experiment_config: DictConfig,
) -> None:
    experiment_config.libraries["llvm-libm"].backends = {}

    config = validate_experiment_config(experiment_config)

    assert config.libraries["llvm-libm"].backends == {}


@pytest.mark.parametrize("selection", [[], ["missing"], ["llvm-libm", "llvm-libm"]])
def test_invalid_library_selection(
    experiment_config: DictConfig, selection: list[str]
) -> None:
    experiment_config.run.libraries = selection
    with pytest.raises(ValueError, match="run.libraries"):
        validate_experiment_config(experiment_config)
