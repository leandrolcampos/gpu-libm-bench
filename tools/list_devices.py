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

"""GPU device inventory for supported backends."""

import argparse

from rich.console import Console
from rich.table import Table

from gpu_libm_bench.backends import BackendModuleNotFoundError
from gpu_libm_bench.gpu import (
    get_device,
    get_device_count,
    get_device_info,
    get_supported_backends,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="List visible devices across all supported GPU backends."
    )
    parser.parse_args()

    console = Console()
    errors = Console(stderr=True)
    table = Table(title="GPU devices")
    table.add_column("Backend")
    table.add_column("ID", justify="right")
    table.add_column("Name")
    table.add_column("Architecture")
    table.add_column("Memory (MiB)", justify="right")
    failed = False

    for backend in get_supported_backends():
        try:
            for device_id in range(get_device_count(backend=backend)):
                device_info = get_device_info(get_device(device_id, backend=backend))
                table.add_row(
                    device_info.backend,
                    str(device_info.device_id),
                    device_info.name,
                    device_info.architecture,
                    f"{device_info.total_memory_bytes / 2**20:,.2f}",
                )
        except BackendModuleNotFoundError:
            continue
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            errors.print(f"{backend}: {error}", style="red", markup=False)
            failed = True

    if table.row_count:
        console.print(table)
    elif not failed:
        console.print("No GPU devices found.")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
