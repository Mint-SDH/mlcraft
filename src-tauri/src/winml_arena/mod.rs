//! Part 2 Evaluation & Comparison Arena:
//! Windows ML 2.6.93 + ONNX Runtime 1.30.1 Plugin EP routing, model extension matrix,
//! and strict Windows Job Object Sandbox policy for untrusted `.pkl` / `.joblib` artifacts.

use serde::{Deserialize, Serialize};
use std::path::Path;

pub const WINML_TARGET_VERSION: &str = "2.6.93";
pub const ORT_TARGET_VERSION: &str = "1.30.1";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelFormatInspection {
    pub file_name: String,
    pub extension: String,
    pub runtime: String,
    pub execution_providers: Vec<String>,
    pub requires_architecture_wizard: bool,
    pub requires_security_audit: bool,
    pub requires_job_object_sandbox: bool,
    pub weights_only_enforced: bool,
    pub security_note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct JobObjectSandboxPolicy {
    pub memory_limit_mb: u64,
    pub cpu_rate_pct: u32,
    pub timeout_secs: u64,
    pub network_disabled: bool,
    pub read_only_fs: bool,
    pub restricted_token: bool,
}

impl Default for JobObjectSandboxPolicy {
    fn default() -> Self {
        Self {
            memory_limit_mb: 4096,
            cpu_rate_pct: 50,
            timeout_secs: 120,
            network_disabled: true,
            read_only_fs: true,
            restricted_token: true,
        }
    }
}

pub fn inspect_model_extension(path: &Path) -> ModelFormatInspection {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    match ext.as_str() {
        "mlbundle" => ModelFormatInspection {
            file_name,
            extension: ext,
            runtime: format!("MLCraft Native + WinML {} / ORT {}", WINML_TARGET_VERSION, ORT_TARGET_VERSION),
            execution_providers: vec!["TensorRT-RTX".into(), "ROCm".into(), "OpenVINO".into(), "WebGPU".into(), "CPU".into()],
            requires_architecture_wizard: false,
            requires_security_audit: false,
            requires_job_object_sandbox: false,
            weights_only_enforced: false,
            security_note: "Self-contained native bundle with Polars preprocessing DAG & schema.".into(),
        },
        "onnx" => ModelFormatInspection {
            file_name,
            extension: ext,
            runtime: format!("Windows ML {} / ONNX Runtime {}", WINML_TARGET_VERSION, ORT_TARGET_VERSION),
            execution_providers: vec!["TensorRT-RTX".into(), "ROCm".into(), "OpenVINO".into(), "WebGPU".into(), "CPU".into()],
            requires_architecture_wizard: false,
            requires_security_audit: false,
            requires_job_object_sandbox: false,
            weights_only_enforced: false,
            security_note: "Safe declarative graph with OrtCompileApi caching & IOBinding zero-copy.".into(),
        },
        "pt" | "pth" => ModelFormatInspection {
            file_name,
            extension: ext,
            runtime: "PyTorch 2.16.0 Safe Loader".into(),
            execution_providers: vec!["CUDA13".into(), "ROCm10".into(), "XPU".into(), "CPU".into()],
            requires_architecture_wizard: true,
            requires_security_audit: false,
            requires_job_object_sandbox: false,
            weights_only_enforced: true,
            security_note: "Mandatory weights_only=True. Weight-only state_dicts launch the Architecture Config Wizard.".into(),
        },
        "safetensors" => ModelFormatInspection {
            file_name,
            extension: ext,
            runtime: "safetensors zero-copy".into(),
            execution_providers: vec!["CUDA13".into(), "ROCm10".into(), "XPU".into(), "CPU".into()],
            requires_architecture_wizard: true,
            requires_security_audit: false,
            requires_job_object_sandbox: false,
            weights_only_enforced: true,
            security_note: "Zero-copy safe tensor format. Select preset or supply config.json.".into(),
        },
        "keras" | "h5" | "pb" => ModelFormatInspection {
            file_name,
            extension: ext,
            runtime: "Isolated TF/Keras Worker (optional tf2onnx -> WinML)".into(),
            execution_providers: vec!["CPU".into(), "WinML-Converted".into()],
            requires_architecture_wizard: false,
            requires_security_audit: false,
            requires_job_object_sandbox: false,
            weights_only_enforced: false,
            security_note: "Runs in isolated worker process; optional one-time tf2onnx conversion.".into(),
        },
        "ubj" | "json" | "txt" | "cbm" | "pmml" => ModelFormatInspection {
            file_name,
            extension: ext,
            runtime: "Native GBDT / PMML Loader".into(),
            execution_providers: vec!["CUDA".into(), "OpenMP-CPU".into()],
            requires_architecture_wizard: false,
            requires_security_audit: false,
            requires_job_object_sandbox: false,
            weights_only_enforced: false,
            security_note: "Declarative tree/model definition; safe native deserialization.".into(),
        },
        "pkl" | "joblib" => ModelFormatInspection {
            file_name,
            extension: ext,
            runtime: "Sandboxed Pickle Runner (Windows Job Object + Restricted Token)".into(),
            execution_providers: vec!["Isolated-CPU".into()],
            requires_architecture_wizard: false,
            requires_security_audit: true,
            requires_job_object_sandbox: true,
            weights_only_enforced: false,
            security_note: "WARNING: Pickle files can execute arbitrary code. Mandatory fickling + picklescan static audit and isolated Windows Job Object sandbox (zero network, read-only FS, RAM/CPU/timeout caps).".into(),
        },
        _ => ModelFormatInspection {
            file_name,
            extension: ext,
            runtime: "Unsupported format".into(),
            execution_providers: vec![],
            requires_architecture_wizard: false,
            requires_security_audit: true,
            requires_job_object_sandbox: true,
            weights_only_enforced: false,
            security_note: "Unrecognized extension; cannot load safely.".into(),
        },
    }
}
