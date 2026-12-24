# MLCraft — Local Multi-Silicon ML Studio & Model Evaluation Arena

**MLCraft** is a Windows-only native desktop application designed for **teachers and students** to train genuinely strong, multi-day Machine Learning models across **all 5 ML paradigms** and **all data modalities** with zero coding, strict zero-raw-data privacy, complete visual explainability, and maximum utilization of local **NVIDIA, AMD, and Intel CPUs, dGPUs, and iGPUs**.

## Aligned December 2026 Version Pins

| Layer | Technology | Pinned Version |
| --- | --- | --- |
| Desktop Shell | Tauri + WebView2 | `2.13.1` (`@tauri-apps/api 2.13.0`, `tauri-bundler 2.11.1`) |
| Frontend | React 19 + TypeScript + Tailwind CSS v4 + Vite | `react 19.3.1`, `tailwindcss 4.3.5`, `vite 8.4.6` |
| Tabular Engine | Polars (out-of-core streaming + jemalloc OOC purging) | `2.2.0` (Python) / `0.55.2` (Rust) |
| Deep Learning Workers | PyTorch (CUDA 13.x / ROCm 10.2 / AMD Windows / native Intel `torch.xpu`) | `2.16.0` (no EOL IPEX) |
| Universal iGPU / Native Rust DL | Rust Burn (`CubeCL` Vulkan/WebGPU/CUDA/ROCm + `burn-flex` CPU) | `0.22.1` |
| Arena Inference | Windows ML + ONNX Runtime Plugin EPs | WinML `2.6.93` / ORT `1.30.1` |

## Monorepo Layout

```text
mlcraft/
├── src/                  # React 19 + TS + Tailwind v4 UI (Part 1 Studio, Part 2 Arena, Telemetry HUD, Provisioning, Settings)
├── src-tauri/            # Rust Core Engine (Tauri 2.13.1)
│   └── src/
│       ├── data_engine/      # Streaming profiler, virtualized previewer, diff engine, Polars 0.55.2 config
│       ├── privacy_api/      # <32 KB Privacy Firewall, 8 model-specific metadata profiles & prompts, BYOK client, offline heuristics
│       ├── hardware/         # DXGI IDXGIFactory6 enumeration, thermal throttle, TDR ≤450ms guard, sleep prevention, HIGH_PRIORITY_CLASS
│       ├── fl_coordinator/   # Weighted async Local FL (FedAvg/FedProx/FedAsync), disk preflight, atomic rolling checkpoints
│       ├── burn_worker/      # Rust Burn 0.22.1 runtime Device router (wgpu/cuda/rocm/flex)
│       ├── winml_arena/      # WinML 2.6.93 / ORT 1.30.1 model extension matrix & Job Object sandbox policy
│       ├── metrics_engine/   # Smart Model-Specific Metric Selector (Accuracy Paradox protection)
│       └── storage/          # SQLite WAL journal, crash recovery, LTTB downsampler, .mlbundle (zip+zstd)
├── workers/              # Python compute sidecars (managed via uv + python-build-standalone)
│   ├── common/               # Atomic rolling checkpoints, Arrow Shared Memory reader, PyTorch 2.16.0 backend detector
│   ├── train_pytorch/        # CUDA 13.x / ROCm 10.2 / native XPU worker + micro-benchmark + FedProx penalty
│   ├── train_tabular/        # Polars 2.2.0 streaming profiler + GBDT backend probes
│   ├── train_rl/             # Gymnasium SubprocVecEnv async actor-learner planner
│   ├── metrics_engine/       # Smart Metric Selector (Python mirror)
│   └── sandbox_eval/         # pickletools / fickling / picklescan static auditor + safe weights_only=True loader
├── shared/               # Shared JSON Schemas & Protobuf FL Coordinator contract
└── scripts/              # Offline classroom lab pack exporter
```

## Development & Verification

```powershell
# Frontend typecheck & production build
npm run build

# Rust core check & unit tests
cargo test --manifest-path src-tauri/Cargo.toml --lib

# Python worker checks
python -m compileall workers
```

Optional heavy Rust backends can be enabled with Cargo features:
`--features polars-streaming`, `--features burn-backend`, `--features nvml-telemetry`, `--features win-keyring`, `--features media-indexing`.
