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

"""Discovery and loading of native backend extensions."""

import sys
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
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
        return _initialize_backend_module(module)

    try:
        directory = paths.backend_build_directory(backend) / "python"
    except FileNotFoundError as error:
        raise BackendModuleNotFoundError(
            f"native backend {module_name!r} is not installed and no editable "
            "checkout is available to search for a local build"
        ) from error

    for suffix in EXTENSION_SUFFIXES:
        path = directory / f"_{backend}{suffix}"
        if path.is_file():
            return _initialize_backend_module(
                _load_backend_module(path, module_name=module_name)
            )

    raise BackendModuleNotFoundError(
        f"native backend {module_name!r} was not found in {directory}. "
        f"Build it with 'python -m gpu_libm_bench.compiler backend backend={backend}'."
    )


def _load_backend_module(path: Path, *, module_name: str) -> ModuleType:
    path = path.resolve(strict=True)

    existing = sys.modules.get(module_name)
    if existing is not None:
        if existing.__file__ is not None and Path(existing.__file__).resolve() == path:
            return existing
        raise ValueError(f"backend {module_name!r} is already loaded from another path")

    spec = spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load backend {module_name!r} from {path}")

    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[module_name] = module

    return module


def _initialize_backend_module(module: ModuleType) -> "NativeBackendModule":
    backend_module = cast("NativeBackendModule", module)
    if not getattr(module, "_images_build_root_configured", False):
        try:
            images_root = paths.images_build_root()
        except FileNotFoundError:
            # Installed extensions can run without checkout-built support images.
            pass
        else:
            backend_module._set_images_build_root(str(images_root))
        module.__dict__["_images_build_root_configured"] = True
    return backend_module
