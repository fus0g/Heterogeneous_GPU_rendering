# Hybrid-GPU upscaling: D-GPU renders, I-GPU upscales

A Vulkan 1.2 prototype and benchmark harness. It tests whether moving FSR 1
spatial upscaling from the discrete GPU (D-GPU) to the integrated GPU (I-GPU)
pays for the cost of moving the frame between them.

Conditions (`--mode`):

| Mode | What happens |
|---|---|
| `native` | D-GPU renders at output resolution, no upscaling (reference) |
| `local` (A) | D-GPU renders small and upscales |
| `local-present` (A') | A, then the full frame is copied to the I-GPU (the panel is wired to the I-GPU) |
| `offload` | D-GPU renders small, copies the small frame to the I-GPU, which upscales |

`--inflight 1` is synchronous; `--inflight 2..8` is pipelined. The hand-off uses a
shared host pointer (`--transfer hostptr`, `VK_EXT_external_memory_host`) or a
staging copy (`--transfer staging`).

## Requirements

- Linux with one integrated and one discrete GPU, both with Vulkan 1.2 drivers.
  The results below were measured on an i7-12700H (Iris Xe) with an RTX 3050 Ti
  Laptop GPU, Pop!_OS 26.04, kernel 7.2.15, NVIDIA 595.104.02, Mesa 26.2.3.
- CMake 3.20 or newer, Ninja, a C++20 compiler, the Vulkan headers and loader,
  and `glslc` (shader compiler).
- GLFW 3.3 (optional; needed only for the live window and demo).
- For the scripts: Python 3 with `numpy` and `matplotlib`, and `nvidia-smi`
  (used for clock, power and temperature logging).

## Build

```sh
cmake -S prototype -B prototype/build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build prototype/build-release
```

Use a Release build: Debug builds distort the timings. The scripts expect the
binary at `prototype/build-release/hybrid_upscale`.

## Run

```sh
B=prototype/build-release/hybrid_upscale
$B --probe                         # which hand-off paths work on this driver pair
$B --mode local                    # A
$B --mode local-present            # A'
$B --mode offload                  # synchronous offload
$B --mode offload --inflight 3     # pipelined offload
$B --mode offload --inflight 3 --window   # live view presented by the I-GPU (Esc quits)
$B --help                          # all options
```

With no arguments (and GLFW available) it opens a guided on-screen demo that
compares D-GPU only, synchronous offload and pipelined offload.

`$B --test` (alias `--suite`) runs a smaller unattended study of about 20
setups and writes `hybrid_results_<id>/`. It does not gate on temperature or log
clocks, so it is meant for other people's computers, not for the controlled
results here.

Correctness checks (not for timing):

```sh
$B --probe                                   # 300 4K passes per sharing path
$B --verify --mode offload --frames 600      # every hand-off compared byte for byte
```

## How the paper's results were produced

Plug in, choose the performance power mode and close other programs. The harness
refuses to start on battery or under a power-saving profile. Then:

```sh
python3 prototype/scripts/run_experiments.py   # 93 configurations x 5 repetitions = 465 runs, about 1 h 50 min
python3 prototype/scripts/quality.py           # image quality (PSNR/SSIM) and pixel-integrity checks
python3 prototype/scripts/analyze.py           # summary.csv, LaTeX tables and figures
```

`run_experiments.py` was run with its default settings, recorded in
`results/raw/system.json`: 5 repetitions, 300 measured frames and 90 warm-up
frames per run, shuffle seed 516, a 2 s pause between runs, and each run starting
only when the D-GPU is at or below 50 C and the CPU package at or below 55 C.
Every repetition is a complete, separately shuffled pass over all configurations,
so slow drift is spread across conditions. All 465 runs finished with status `ok`.

`analyze.py` writes the paper's tables and figures into a `paper/` folder next to
`prototype/`; pass `--paper DIR` to send them elsewhere. The paper itself is not
part of this repository.

## Data in this repository

| Path | Contents |
|---|---|
| `results/raw/*.csv` | one per-frame log for each of the 465 runs (`frame, render_ms, copy_out_ms, copy_in_ms, upscale_igpu_ms, handoff_gap_ms, latency_ms, frame_time_ms, ...`) |
| `results/raw/runs.csv` | one row per run: configuration, repetition, run order, status, median D-GPU clock and power, D-GPU temperature, I-GPU clock, start temperatures, seconds waited, I-GPU activity before the run |
| `results/raw/system.json` | machine, OS, driver and harness settings |
| `results/run.log` | console log of the run |
| `results/summary.csv` | per-configuration statistics computed by `analyze.py` |
| `results/quality.csv`, `results/integrity.csv` | output of `quality.py` |

The unit of replication is the run, not the frame: each statistic is computed per
run and reported as the mean over runs with a Student-t 95% confidence interval.

## Scripts

| Script | Purpose |
|---|---|
| `prototype/scripts/run_experiments.py` | runs the 93-configuration matrix; its `ClockSampler` logs both GPUs' clocks (and D-GPU power and temperature) during each run |
| `prototype/scripts/common.py` | shared paths and configuration naming |
| `prototype/scripts/quality.py` | image quality against a 16-sample native reference, plus pixel-identity checks |
| `prototype/scripts/analyze.py` | raw logs to `summary.csv`, tables and figures |

## Notes

- The scene is ray traced in a compute shader, not rasterised.
- Cross-device synchronisation is done by the CPU (fence wait, then submit).
- dma-buf sharing is probe-only: exporting from the I-GPU failed on this machine.
- Energy is not measured at system level; only D-GPU board power is logged.

## Third-party code

`third_party/fsr1/` is AMD FidelityFX FSR 1 (MIT, see its `LICENSE.txt`);
`third_party/stb/` is stb (public domain).
