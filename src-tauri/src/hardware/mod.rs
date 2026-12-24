//! Windows Hardware Discovery, Telemetry & 100% Saturation Control.
//! - DXGI (`IDXGIFactory6`) GPU adapter enumeration (NVIDIA, AMD, Intel dGPUs & iGPUs)
//! - Win32 `SetPriorityClass(HIGH_PRIORITY_CLASS)` (NEVER REALTIME_PRIORITY_CLASS)
//! - Win32 `SetThreadExecutionState` multi-day sleep/hibernation prevention
//! - Thermal duty-cycle throttling & <500ms Windows TDR kernel slice guardrails

use serde::{Deserialize, Serialize};
use sysinfo::System;

pub const TDR_MAX_KERNEL_SLICE_MS: u32 = 450; // Strictly < 500ms (Windows TDR resets at 2000ms)
pub const THERMAL_SOFT_THROTTLE_C: f64 = 86.0;
pub const THERMAL_CRITICAL_C: f64 = 93.0;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SaturationTier {
    Balanced,   // 80%
    Aggressive, // 92%
    MaxTurbo,   // 98%
}

impl SaturationTier {
    pub fn ceiling_pct(&self) -> u32 {
        match self {
            Self::Balanced => 80,
            Self::Aggressive => 92,
            Self::MaxTurbo => 98,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuAdapterInfo {
    pub index: u32,
    pub name: String,
    pub vendor: String, // "nvidia" | "amd" | "intel" | "other"
    pub vendor_id: u32,
    pub luid: String,
    pub is_integrated: bool,
    pub dedicated_vram_mb: u64,
    pub shared_system_mem_mb: u64,
    pub recommended_backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HardwareInventory {
    pub cpu_brand: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub adapters: Vec<GpuAdapterInfo>,
    pub recommended_provisioning_pack: String,
    pub max_kernel_slice_ms: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LiveTelemetrySnapshot {
    pub cpu_usage_pct: f32,
    pub per_core_cpu_pct: Vec<f32>,
    pub ram_used_mb: u64,
    pub ram_total_mb: u64,
    pub ram_used_pct: f64,
    pub process_count: usize,
    pub sleep_prevention_active: bool,
    pub thermal_duty_cycle_pct: u32,
    pub tdr_guard_ms: u32,
}

fn classify_vendor(vendor_id: u32, name: &str) -> String {
    let lower = name.to_lowercase();
    match vendor_id {
        0x10DE => "nvidia".into(),
        0x1002 | 0x1022 => "amd".into(),
        0x8086 => "intel".into(),
        _ if lower.contains("nvidia") => "nvidia".into(),
        _ if lower.contains("amd") || lower.contains("radeon") => "amd".into(),
        _ if lower.contains("intel") => "intel".into(),
        _ => "other".into(),
    }
}

fn recommend_backend(vendor: &str, is_integrated: bool, dedicated_vram_mb: u64) -> String {
    match vendor {
        "nvidia" => "pytorch_cuda13".into(),
        "amd" if !is_integrated || dedicated_vram_mb >= 2048 => "pytorch_rocm10".into(),
        "amd" => "burn_wgpu".into(),
        "intel" if !is_integrated || dedicated_vram_mb >= 2048 => "pytorch_xpu".into(),
        "intel" => "burn_wgpu".into(),
        _ => "burn_flex_cpu".into(),
    }
}

/// Enumerates all physical GPUs via DXGI (`IDXGIFactory6`), skipping software adapters.
#[cfg(windows)]
pub fn enumerate_dxgi_adapters() -> Vec<GpuAdapterInfo> {
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory6, DXGI_ADAPTER_FLAG_SOFTWARE,
        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
    };

    let mut adapters = Vec::new();
    unsafe {
        let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory6>() else {
            return adapters;
        };
        let mut idx: u32 = 0;
        loop {
            let Ok(adapter) = factory.EnumAdapterByGpuPreference::<
                windows::Win32::Graphics::Dxgi::IDXGIAdapter1,
            >(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
            else {
                break;
            };
            if let Ok(desc) = adapter.GetDesc1() {
                if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 {
                    idx += 1;
                    continue;
                }
                let nul_pos = desc
                    .Description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.Description.len());
                let name = String::from_utf16_lossy(&desc.Description[..nul_pos]);
                let lower = name.to_lowercase();
                if lower.contains("virtual display") || lower.contains("microsoft basic") {
                    idx += 1;
                    continue;
                }
                let dedicated_mb = (desc.DedicatedVideoMemory / (1024 * 1024)) as u64;
                let shared_mb = (desc.SharedSystemMemory / (1024 * 1024)) as u64;
                let vendor = classify_vendor(desc.VendorId, &name);
                let is_integrated = dedicated_mb <= 1024;
                let luid = format!(
                    "{:08x}-{:08x}",
                    desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart
                );
                adapters.push(GpuAdapterInfo {
                    index: adapters.len() as u32,
                    recommended_backend: recommend_backend(&vendor, is_integrated, dedicated_mb),
                    name,
                    vendor,
                    vendor_id: desc.VendorId,
                    luid,
                    is_integrated,
                    dedicated_vram_mb: dedicated_mb,
                    shared_system_mem_mb: shared_mb,
                });
            }
            idx += 1;
        }
    }
    adapters
}

#[cfg(not(windows))]
pub fn enumerate_dxgi_adapters() -> Vec<GpuAdapterInfo> {
    Vec::new()
}

pub fn discover_hardware() -> HardwareInventory {
    let mut sys = System::new_all().expect("sysinfo System::new_all");
    sys.refresh_all();
    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().to_string())
        .unwrap_or_else(|| "Unknown CPU".into());
    let physical_cores = System::physical_core_count().unwrap_or_else(|_| sys.cpus().len());
    let logical_threads = sys.cpus().len();
    let total_ram_mb = sys.total_memory() / (1024 * 1024);
    let available_ram_mb = sys.available_memory() / (1024 * 1024);
    let adapters = enumerate_dxgi_adapters();

    let recommended_provisioning_pack = if adapters.iter().any(|a| a.vendor == "nvidia" && !a.is_integrated) {
        "nvidia_cuda13"
    } else if adapters.iter().any(|a| a.vendor == "amd" && !a.is_integrated) {
        "amd_rocm10_win"
    } else if adapters.iter().any(|a| a.vendor == "intel" && !a.is_integrated) {
        "intel_xpu_native"
    } else {
        "cpu_burn_wgpu"
    }
    .to_string();

    HardwareInventory {
        cpu_brand,
        physical_cores,
        logical_threads,
        total_ram_mb,
        available_ram_mb,
        adapters,
        recommended_provisioning_pack,
        max_kernel_slice_ms: TDR_MAX_KERNEL_SLICE_MS,
    }
}

pub fn collect_telemetry(sleep_prevention_active: bool, max_gpu_temp_c: Option<f64>) -> LiveTelemetrySnapshot {
    let mut sys = System::new().expect("sysinfo System::new");
    sys.refresh_cpu_usage();
    sys.refresh_memory();
    let per_core: Vec<f32> = sys.cpus().iter().map(|c| c.usage()).collect();
    let avg_cpu = if per_core.is_empty() {
        0.0
    } else {
        per_core.iter().sum::<f32>() / per_core.len() as f32
    };
    let ram_total_mb = sys.total_memory() / (1024 * 1024);
    let ram_used_mb = sys.used_memory() / (1024 * 1024);
    let ram_used_pct = if ram_total_mb > 0 {
        (ram_used_mb as f64 / ram_total_mb as f64) * 100.0
    } else {
        0.0
    };
    let duty = compute_thermal_duty_cycle(max_gpu_temp_c.unwrap_or(65.0));

    LiveTelemetrySnapshot {
        cpu_usage_pct: avg_cpu,
        per_core_cpu_pct: per_core,
        ram_used_mb,
        ram_total_mb,
        ram_used_pct,
        process_count: sys.processes().len(),
        sleep_prevention_active,
        thermal_duty_cycle_pct: duty,
        tdr_guard_ms: TDR_MAX_KERNEL_SLICE_MS,
    }
}

/// Softly throttles duty cycle near critical GPU temperatures instead of crashing multi-day runs.
pub fn compute_thermal_duty_cycle(gpu_temp_c: f64) -> u32 {
    if gpu_temp_c >= THERMAL_CRITICAL_C {
        50
    } else if gpu_temp_c >= THERMAL_SOFT_THROTTLE_C {
        let ratio = (gpu_temp_c - THERMAL_SOFT_THROTTLE_C)
            / (THERMAL_CRITICAL_C - THERMAL_SOFT_THROTTLE_C);
        (100.0 - ratio * 40.0).round() as u32
    } else {
        100
    }
}

/// Enables/releases Win32 `SetThreadExecutionState` to prevent sleep/hibernation during multi-day runs.
/// Display is intentionally allowed to sleep to protect OLED/LCD panels.
#[cfg(windows)]
pub fn set_sleep_prevention(active: bool) -> bool {
    use windows::Win32::System::Power::{
        SetThreadExecutionState, ES_AWAYMODE_REQUIRED, ES_CONTINUOUS, ES_SYSTEM_REQUIRED,
    };
    unsafe {
        let flags = if active {
            ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED
        } else {
            ES_CONTINUOUS
        };
        let prev = SetThreadExecutionState(flags);
        prev.0 != 0
    }
}

#[cfg(not(windows))]
pub fn set_sleep_prevention(_active: bool) -> bool {
    true
}

/// Sets process priority to HIGH_PRIORITY_CLASS (NEVER REALTIME_PRIORITY_CLASS).
#[cfg(windows)]
pub fn apply_high_priority_class() -> bool {
    use windows::Win32::System::Threading::{
        GetCurrentProcess, SetPriorityClass, HIGH_PRIORITY_CLASS,
    };
    unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS).is_ok() }
}

#[cfg(not(windows))]
pub fn apply_high_priority_class() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thermal_throttle_scales_smoothly() {
        assert_eq!(compute_thermal_duty_cycle(70.0), 100);
        assert!(compute_thermal_duty_cycle(89.5) < 100);
        assert_eq!(compute_thermal_duty_cycle(95.0), 50);
    }

    #[test]
    fn discovers_hardware_without_panic() {
        let inv = discover_hardware();
        assert!(inv.logical_threads >= 1);
        assert!(inv.max_kernel_slice_ms < 500);
    }
}
