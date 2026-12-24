//! Local Simulated Federated Learning (FL) Coordinator & Multi-Day Atomic Checkpointer.
//! - 3-second startup throughput weighting across dGPU + iGPU + CPU
//! - `FedAvg`, `FedProx`, and staleness-aware `FedAsync`
//! - IID & Non-IID Dirichlet(alpha) virtual client partitioning
//! - Pre-flight disk-space estimator for multi-day runs
//! - Atomic rolling checkpoints (temp file -> sync_all -> rename)

use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum FlAlgorithm {
    FedAvg,
    FedProx,
    FedAsync,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceBenchmark {
    pub worker_id: String,
    pub device_name: String,
    pub backend: String,
    pub samples_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceAllocation {
    pub worker_id: String,
    pub device_name: String,
    pub backend: String,
    pub throughput_ratio: f64,
    pub assigned_clients: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DiskPreflightReport {
    pub estimated_checkpoint_gb: f64,
    pub estimated_cache_gb: f64,
    pub required_total_gb: f64,
    pub available_gb: f64,
    pub passed: bool,
    pub recommendation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CheckpointManifest {
    pub schema_version: String,
    pub run_id: String,
    pub checkpoint_id: String,
    pub tag: String, // "latest" | "best_validation" | "rolling"
    pub created_at_utc: String,
    pub paradigm: String,
    pub model_id: String,
    pub global_step: u64,
    pub fl_round: u64,
    pub epoch: u64,
    pub cumulative_elapsed_secs: f64,
    pub stream_byte_cursor: u64,
    pub stream_row_cursor: u64,
    pub prng_seed: u64,
    pub virtual_client_indices: Vec<u32>,
    pub sha256: String,
    pub artifact_path: String,
}

/// Computes throughput-weighted virtual client shards across heterogeneous silicon.
pub fn compute_device_allocations(
    benchmarks: &[DeviceBenchmark],
    total_clients: u32,
) -> Vec<DeviceAllocation> {
    let total_tps: f64 = benchmarks.iter().map(|b| b.samples_per_sec.max(0.0)).sum();
    if total_tps <= 0.0 || benchmarks.is_empty() {
        return Vec::new();
    }

    let mut assigned_sum = 0u32;
    let mut allocs: Vec<DeviceAllocation> = benchmarks
        .iter()
        .map(|b| {
            let ratio = b.samples_per_sec.max(0.0) / total_tps;
            let count = (ratio * total_clients as f64).floor() as u32;
            assigned_sum += count;
            DeviceAllocation {
                worker_id: b.worker_id.clone(),
                device_name: b.device_name.clone(),
                backend: b.backend.clone(),
                throughput_ratio: (ratio * 1000.0).round() / 1000.0,
                assigned_clients: count,
            }
        })
        .collect();

    // Assign remaining rounded clients to highest-throughput worker(s)
    let mut remainder = total_clients.saturating_sub(assigned_sum);
    let mut order: Vec<usize> = (0..allocs.len()).collect();
    order.sort_by(|&a, &b| allocs[b].throughput_ratio.total_cmp(&allocs[a].throughput_ratio));
    for idx in order {
        if remainder == 0 {
            break;
        }
        allocs[idx].assigned_clients += 1;
        remainder -= 1;
    }

    allocs
}

/// Staleness-aware FedAsync mixing weight: alpha_eff = alpha * (1 / (1 + staleness)^decay).
pub fn fedasync_staleness_weight(base_alpha: f64, current_round: u64, base_round: u64, decay: f64) -> f64 {
    let staleness = current_round.saturating_sub(base_round) as f64;
    base_alpha / (1.0 + staleness).powf(decay.max(0.0))
}

/// Pre-flight disk check before kicking off multi-day training runs.
pub fn estimate_disk_preflight(
    dataset_gb: f64,
    estimated_model_mb: f64,
    keep_rolling: u32,
    available_gb: f64,
) -> DiskPreflightReport {
    // latest + best_validation + rolling N checkpoints, ~3x weights for optimizer moments
    let single_ckpt_gb = (estimated_model_mb * 3.0) / 1024.0;
    let total_ckpt_gb = single_ckpt_gb * (2 + keep_rolling) as f64;
    let cache_gb = dataset_gb * 1.25;
    let required = (total_ckpt_gb + cache_gb) * 1.15; // 15% safety headroom
    let passed = available_gb >= required;
    let recommendation = if passed {
        format!("Sufficient free disk space ({:.1} GB free vs. {:.1} GB estimated).", available_gb, required)
    } else {
        format!("Warning: only {:.1} GB free, but {:.1} GB recommended for rolling checkpoints + Arrow cache.", available_gb, required)
    };
    DiskPreflightReport {
        estimated_checkpoint_gb: (total_ckpt_gb * 100.0).round() / 100.0,
        estimated_cache_gb: (cache_gb * 100.0).round() / 100.0,
        required_total_gb: (required * 100.0).round() / 100.0,
        available_gb: (available_gb * 100.0).round() / 100.0,
        passed,
        recommendation,
    }
}

/// Atomically persist checkpoint artifact & manifest (temp file -> fsync -> atomic rename).
pub fn write_atomic_checkpoint(
    dir: &Path,
    run_id: &str,
    checkpoint_id: &str,
    artifact_bytes: &[u8],
    manifest_template: CheckpointManifest,
) -> Result<CheckpointManifest> {
    fs::create_dir_all(dir)?;
    let target_ckpt = dir.join(format!("{}.ckpt", checkpoint_id));
    let tmp_ckpt = dir.join(format!(".{}.ckpt.tmp", checkpoint_id));

    {
        let mut f = File::create(&tmp_ckpt)?;
        f.write_all(artifact_bytes)?;
        f.flush()?;
        f.sync_all()?;
    }
    fs::rename(&tmp_ckpt, &target_ckpt)?;

    let mut hasher = Sha256::new();
    hasher.update(artifact_bytes);
    let digest = hasher.finalize();
    let sha256: String = digest.iter().map(|b| format!("{:02x}", b)).collect();

    let mut manifest = manifest_template;
    manifest.run_id = run_id.into();
    manifest.checkpoint_id = checkpoint_id.into();
    manifest.created_at_utc = Utc::now().to_rfc3339();
    manifest.sha256 = sha256;
    manifest.artifact_path = target_ckpt.to_string_lossy().to_string();

    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    let write_manifest = |name: &str| -> Result<()> {
        let target = dir.join(name);
        let tmp = dir.join(format!(".{}.tmp", name));
        {
            let mut f = File::create(&tmp)?;
            f.write_all(&manifest_bytes)?;
            f.flush()?;
            f.sync_all()?;
        }
        fs::rename(&tmp, &target)?;
        Ok(())
    };

    write_manifest(&format!("{}.manifest.json", checkpoint_id))?;
    write_manifest("latest.manifest.json")?;
    if manifest.tag == "best_validation" {
        write_manifest("best_validation.manifest.json")?;
    }

    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_heterogeneous_shards_proportionally() {
        let benches = vec![
            DeviceBenchmark {
                worker_id: "dgpu".into(),
                device_name: "RTX 3050 6GB".into(),
                backend: "pytorch_cuda13".into(),
                samples_per_sec: 700.0,
            },
            DeviceBenchmark {
                worker_id: "igpu".into(),
                device_name: "AMD Radeon iGPU".into(),
                backend: "burn_wgpu".into(),
                samples_per_sec: 150.0,
            },
            DeviceBenchmark {
                worker_id: "cpu".into(),
                device_name: "All Logical Cores".into(),
                backend: "burn_flex_cpu".into(),
                samples_per_sec: 150.0,
            },
        ];
        let allocs = compute_device_allocations(&benches, 20);
        assert_eq!(allocs.iter().map(|a| a.assigned_clients).sum::<u32>(), 20);
        assert_eq!(allocs[0].assigned_clients, 14);
        assert_eq!(allocs[1].assigned_clients, 3);
        assert_eq!(allocs[2].assigned_clients, 3);
    }

    #[test]
    fn fedasync_penalizes_stale_updates() {
        let fresh = fedasync_staleness_weight(0.5, 10, 10, 1.0);
        let stale = fedasync_staleness_weight(0.5, 14, 10, 1.0);
        assert!(fresh > stale);
        assert!((fresh - 0.5).abs() < 1e-9);
    }
}
