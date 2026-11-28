# GPU Libm Bench

GPU Libm Bench is a benchmarking framework for evaluating GPU math libraries across functions, input domains, and hardware architectures. It aims to support reproducible comparisons, help researchers and developers understand trade-offs between numerical accuracy and performance, and guide optimization.

> [!WARNING]
> This project is being developed as part of PhD research and is still at an early stage. Its interfaces, supported configurations, and benchmarking methodologies are subject to change.

The current implementation measures latency and throughput of `exp2f` and `expf` on NVIDIA GPUs using `llvm-libm` from LLVM-libc and `libdevice` from the CUDA Toolkit.

## Environment Setup

The project currently targets Linux x86-64 and uses [Pixi](https://pixi.sh/) to manage its Python dependencies and native build tools.

1. Install and configure the SDK for your GPU following [Installing GPU SDKs](docs/InstallingSDKs.md). The current benchmark backend requires an NVIDIA GPU and CUDA.
2. Build and install the LLVM toolchain and LLVM-libc's math library for host and GPUs following [Building LLVM](docs/BuildingLLVM.md). Keep `LLVM_ROOT` set to the installation directory.
3. Install Pixi, clone this repository, and prepare the `native` environment:

```bash
git clone https://github.com/leandrolcampos/gpu-libm-bench.git
cd gpu-libm-bench
pixi install -e native
```

## Usage

Run both metrics from the repository root. This example selects CUDA libdevice's `exp2f`, enables flush-to-zero (FTZ), and samples the `core` domain uniformly over (−10, 10).

```bash
for metric in latency throughput; do
  pixi run -e native gpu-libm-bench --details \
    function=exp2f \
    metric="$metric" \
    backend=cuda \
    run.libraries=[libdevice] \
    run.domains=[core] \
    libraries.libdevice.nvvm_reflect.cuda-ftz.value=true
done
```

The command builds the backend and device images as needed. Omit `run.libraries` to benchmark all available libraries that provide the function. `--details` reports the configuration and build provenance.

### RTX 5070 results

With CUDA Toolkit 13.4.92 and FTZ enabled, libdevice's `exp2f` compiles to a single `MUFU.EX2` instruction on this GPU (`sm_120`, 48 SMs). Each conversion uses the mean SM clock measured during the corresponding run.

| Metric | Mean SM clock | Measured | Reference at measured clock |
| ------ | ------------: | -------: | --------------------------: |
| Latency | 2.865861 GHz | 6.2819 ns/call | ≈18 cycles ÷ 2.865861 GHz ≈ 6.3 ns/call |
| Throughput | 2.854875 GHz | 2,151.2 Gcall/s | 16 results/cycle/SM × 48 SMs × 2.854875 GHz = 2,192.5 Gcall/s |

After subtracting the estimated dependency-chain overhead, the measured latency was 18.003 cycles/call. A GB202 microbenchmark reports approximately 18 cycles for `MUFU.EX2`. [SM_120 instruction characterization, §5.2.5](https://zartbot.github.io/micro_arch/nvidia/sm_120/05_instruction_level_characterization.html#525-sfu-transcendental-functions-p2-pipe)

The throughput kernel includes input loads and output checksums. It reached 98.1% of the peak NVIDIA lists for approximate FP32 base-2 exponentiation on compute capability 12.0, the operation implemented here by `MUFU.EX2`. The throughput clock is weighted by launch duration to match the aggregate rate. [NVIDIA CUDA Best Practices Guide, Arithmetic Instructions](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#arithmetic-instructions)

## Contributing

This is currently a research project, and external contributions are not being accepted at this stage.

## License

This repository is licensed under the [Apache License 2.0](LICENSE).
