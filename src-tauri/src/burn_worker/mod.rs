//! Rust Burn 0.22.1 Runtime Device Router.
//! Routes universal iGPU / secondary GPU / CPU compute shards across:
//! - CubeCL Vulkan/DX12 (`Device::wgpu`)
//! - CubeCL CUDA (`Device::cuda`)
//! - CubeCL ROCm (`Device::rocm`)
//! - CPU SIMD (`burn-flex`)

use crate::hardware::GpuAdapterInfo;
use serde::{Deserialize, Serialize};

pub const BURN_TARGET_VERSION: &str = "0.22.1";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BurnDeviceKind {
    Wgpu,
    Cuda,
    Rocm,
    FlexCpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BurnWorkerRoute {
    pub adapter_name: String,
    pub device_kind: BurnDeviceKind,
    pub burn_version: String,
    pub cubecl_backend: String,
    pub role: String,
}

/// Maps discovered Windows DXGI adapters into Burn 0.22.1 runtime device routes.
pub fn plan_burn_routes(adapters: &[GpuAdapterInfo]) -> Vec<BurnWorkerRoute> {
    let mut routes = Vec::new();
    for a in adapters {
        let (kind, cubecl, role) = if a.is_integrated {
            (
                BurnDeviceKind::Wgpu,
                "cubecl_wgpu_vulkan_dx12",
                "secondary_igpu_shard_worker",
            )
        } else if a.vendor == "nvidia" {
            (BurnDeviceKind::Cuda, "cubecl_cuda13", "primary_dgpu_worker")
        } else if a.vendor == "amd" {
            (BurnDeviceKind::Rocm, "cubecl_rocm10", "primary_dgpu_worker")
        } else {
            (BurnDeviceKind::Wgpu, "cubecl_wgpu_vulkan_dx12", "gpu_shard_worker")
        };

        routes.push(BurnWorkerRoute {
            adapter_name: a.name.clone(),
            device_kind: kind,
            burn_version: BURN_TARGET_VERSION.into(),
            cubecl_backend: cubecl.into(),
            role: role.into(),
        });
    }

    routes.push(BurnWorkerRoute {
        adapter_name: "Host CPU (burn-flex SIMD)".into(),
        device_kind: BurnDeviceKind::FlexCpu,
        burn_version: BURN_TARGET_VERSION.into(),
        cubecl_backend: "burn_flex_cpu".into(),
        role: "cpu_shard_worker".into(),
    });
    routes
}
