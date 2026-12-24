pub mod burn_worker;
pub mod commands;
pub mod data_engine;
pub mod fl_coordinator;
pub mod hardware;
pub mod metrics_engine;
pub mod privacy_api;
pub mod storage;
pub mod winml_arena;

use commands::AppState;
use std::sync::atomic::AtomicBool;
use std::sync::Mutex;
use storage::AppStorage;
use tauri::Manager;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .init();

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            let app_data_dir = app
                .path()
                .app_local_data_dir()
                .unwrap_or_else(|_| std::env::temp_dir().join("mlcraft"));
            let store = AppStorage::open(app_data_dir)
                .unwrap_or_else(|_| AppStorage::open_in_memory().expect("in-memory SQLite"));
            app.manage(AppState {
                storage: Mutex::new(store),
                sleep_prevention: AtomicBool::new(false),
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_hardware_inventory,
            commands::get_live_telemetry,
            commands::set_training_power_mode,
            commands::get_burn_routes,
            commands::detect_interrupted_runs,
            commands::get_run_metrics_lttb,
            commands::preview_csv_window,
            commands::profile_csv,
            commands::inspect_privacy_payload,
            commands::get_profile_family_info,
            commands::generate_offline_plan,
            commands::request_llm_plan,
            commands::save_byok_api_key,
            commands::preview_cleaning_diff,
            commands::allocate_fl_shards,
            commands::check_disk_preflight,
            commands::select_metric_suite,
            commands::inspect_arena_model,
        ])
        .run(tauri::generate_context!())
        .expect("error while running MLCraft desktop application");
}
