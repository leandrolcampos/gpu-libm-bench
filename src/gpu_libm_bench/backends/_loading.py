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

"""Discovery of native backend artifacts."""

import sys
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from stat import S_ISREG
from types import ModuleType
from typing import TYPE_CHECKING, cast

from gpu_libm_bench.compiler import paths

from ._identity import Backend

if TYPE_CHECKING:
    from ._native import NativeBackendModule  # pyright: ignore[reportMissingModuleSource]


class BackendModuleNotFoundError(RuntimeError):
    pass


def get_backend_module(backend: Backend | str) -> "NativeBackendModule":
    backend = Backend(backend)
    if backend == Backend.HIP:
        raise NotImplementedError("hip backend is not implemented yet")

    module_name = f"gpu_libm_bench.backends._{backend}"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
    else:
        return cast("NativeBackendModule", module)

    try:
        extension_directory = paths.backend_build_directory(backend) / "python"
    except FileNotFoundError as error:
        raise BackendModuleNotFoundError(
            f"native backend {module_name!r} is not installed and no editable "
            "checkout is available to search for a local build"
        ) from error

    for suffix in EXTENSION_SUFFIXES:
        extension_path = extension_directory / f"_{backend}{suffix}"
        if extension_path.is_file():
            return cast(
                "NativeBackendModule",
                _load_backend_module(extension_path, module_name=module_name),
            )

    raise BackendModuleNotFoundError(
        f"native backend {module_name!r} was not found in {extension_directory}. "
        f"Build it with 'python -m gpu_libm_bench.compiler backend backend={backend}'."
    )


def resolve_profiling_image(*, backend: Backend | str, architecture: str) -> Path:
    backend = Backend(backend)
    if backend != Backend.CUDA:
        raise NotImplementedError(f"profiling image discovery for {backend!r}")

    filename = "support.cubin"
    installed_path = (
        paths.package_root() / "backends" / "images" / backend / architecture / filename
    )
    image_path = _find_profiling_image(installed_path)
    if image_path is not None:
        return image_path

    try:
        build_path = (
            paths.image_build_directory(
                "support", backend=backend, architecture=architecture
            )
            / filename
        )
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"{backend} profiling image for {architecture} was not found at "
            f"{installed_path} and no editable checkout is available; "
            "install a backend distribution with profiling support for this target"
        ) from error

    image_path = _find_profiling_image(build_path)
    if image_path is not None:
        return image_path

    raise FileNotFoundError(
        f"{backend} profiling image for {architecture} was not found at "
        f"{installed_path} or {build_path}. "
        "Build it in the default directory with "
        f"'python -m gpu_libm_bench.compiler kernels backend={backend} "
        f"backend.architecture={architecture}'."
    )


def _load_backend_module(extension_path: Path, *, module_name: str) -> ModuleType:
    extension_path = extension_path.resolve(strict=True)

    loaded_module = sys.modules.get(module_name)
    if loaded_module is not None:
        if (
            loaded_module.__file__ is not None
            and Path(loaded_module.__file__).resolve() == extension_path
        ):
            return loaded_module
        raise ValueError(f"backend {module_name!r} is already loaded from another path")

    spec = spec_from_file_location(module_name, extension_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load backend {module_name!r} from {extension_path}")

    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module

    return module


def _find_profiling_image(path: Path) -> Path | None:
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        return None

    if not S_ISREG(mode):
        raise ValueError(f"profiling image path is not a regular file: {path}")
    return path.resolve(strict=True)
