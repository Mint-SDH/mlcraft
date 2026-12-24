//! Tauri 2.13.1 IPC command handlers bridging React UI to the Rust Core Engine.

use crate::burn_worker::{self, BurnWorkerRoute};
use crate::data_engine::{self, CleaningDiffReport, DataPreviewWindow};
use crate::fl_coordinator::{
    self, DeviceAllocation, DeviceBenchmark, DiskPreflightReport,
};
use crate::hardware::{self, HardwareInventory, LiveTelemetrySnapshot};
use crate::metrics_engine::{self, MetricSelectionRequest, MetricSuite};
use crate::privacy_api::client::{self, AdvisorRequest};
use crate::privacy_api::firewall::{self, FirewallInspection};
use crate::privacy_api::metadata_profiles::{MetadataProfile, ProfileFamily};
use crate::privacy_api::offline_heuristics::{self, ActionPlan};
use crate::storage::{AppStorage, MetricPoint, TrainingRunRecord};
use crate::winml_arena::{self, ModelFormatInspection};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use tauri::State;

pub struct AppState {
    pub storage: Mutex<AppStorage>,
    pub sleep_prevention: AtomicBool,
}

#[tauri::command]
pub fn get_hardware_inventory() -> HardwareInventory {
    hardware::discover_hardware()
}

#[tauri::command]
pub fn get_live_telemetry(state: State<'_, AppState>, max_gpu_temp_c: Option<f64>) -> LiveTelemetrySnapshot {
    let active = state.sleep_prevention.load(Ordering::Relaxed);
    hardware::collect_telemetry(active, max_gpu_temp_c)
}

#[tauri::command]
pub fn set_training_power_mode(state: State<'_, AppState>, active: bool) -> bool {
    let ok = hardware::set_sleep_prevention(active);
    if active {
        hardware::apply_high_priority_class();
    }
    state.sleep_prevention.store(active, Ordering::Relaxed);
    ok
}

#[tauri::command]
pub fn get_burn_routes() -> Vec<BurnWorkerRoute> {
    let inv = hardware::discover_hardware();
    burn_worker::plan_burn_routes(&inv.adapters)
}

#[tauri::command]
pub fn detect_interrupted_runs(state: State<'_, AppState>) -> Result<Vec<TrainingRunRecord>, String> {
    let guard = state.storage.lock().map_err(|e| e.to_string())?;
    guard.detect_interrupted_runs().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_run_metrics_lttb(
    state: State<'_, AppState>,
    run_id: String,
    series_name: String,
    threshold: usize,
) -> Result<Vec<MetricPoint>, String> {
    let guard = state.storage.lock().map_err(|e| e.to_string())?;
    guard
        .get_metrics_lttb(&run_id, &series_name, threshold)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn preview_csv_window(
    path: String,
    offset: usize,
    limit: usize,
) -> Result<DataPreviewWindow, String> {
    data_engine::fetch_csv_preview_window(Path::new(&path), offset, limit).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn profile_csv(
    path: String,
    paradigm: String,
    task: String,
    modality: String,
    model_id: String,
) -> Result<MetadataProfile, String> {
    data_engine::profile_csv_metadata(Path::new(&path), &paradigm, &task, &modality, &model_id, 50_000)
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn inspect_privacy_payload(
    profile: MetadataProfile,
    anonymize_columns: bool,
) -> Result<FirewallInspection, String> {
    firewall::inspect_and_prepare(&profile, anonymize_columns).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn get_profile_family_info(paradigm: String, modality: String, model_id: String) -> serde_json::Value {
    let fam = ProfileFamily::from_model(&paradigm, &modality, &model_id);
    serde_json::json!({
        "family": fam,
        "displayName": fam.display_name(),
        "trackedSignals": fam.tracked_signals(),
    })
}

#[tauri::command]
pub fn generate_offline_plan(profile: MetadataProfile, stage: String) -> ActionPlan {
    if stage == "cleaning" {
        offline_heuristics::generate_offline_cleaning_plan(&profile)
    } else {
        offline_heuristics::generate_offline_feature_plan(&profile)
    }
}

#[tauri::command]
pub async fn request_llm_plan(request: AdvisorRequest) -> Result<ActionPlan, String> {
    client::request_action_plan(request).await.map_err(|e| e.to_string())
}

#[tauri::command]
pub fn save_byok_api_key(provider: String, api_key: String) -> Result<(), String> {
    client::store_api_key(&provider, &api_key).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn preview_cleaning_diff(profile: MetadataProfile, plan: ActionPlan) -> CleaningDiffReport {
    data_engine::simulate_cleaning_diff(&profile, &plan)
}

#[tauri::command]
pub fn allocate_fl_shards(benchmarks: Vec<DeviceBenchmark>, total_clients: u32) -> Vec<DeviceAllocation> {
    fl_coordinator::compute_device_allocations(&benchmarks, total_clients)
}

#[tauri::command]
pub fn check_disk_preflight(
    dataset_gb: f64,
    estimated_model_mb: f64,
    keep_rolling: u32,
    available_gb: f64,
) -> DiskPreflightReport {
    fl_coordinator::estimate_disk_preflight(dataset_gb, estimated_model_mb, keep_rolling, available_gb)
}

#[tauri::command]
pub fn select_metric_suite(request: MetricSelectionRequest) -> MetricSuite {
    metrics_engine::select_metrics(&request)
}

#[tauri::command]
pub fn inspect_arena_model(path: String) -> ModelFormatInspection {
    winml_arena::inspect_model_extension(Path::new(&path))
}
