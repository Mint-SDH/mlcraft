//! Crash-safe SQLite WAL experiment journal, interrupted-run recovery detector,
//! LTTB (Largest-Triangle-Three-Buckets) downsampler for multi-day 72h+ charts,
//! and native `.mlbundle` (zip + zstd) packager.

use anyhow::{Context, Result};
use chrono::Utc;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainingRunRecord {
    pub run_id: String,
    pub display_name: String,
    pub paradigm: String,
    pub task: String,
    pub modality: String,
    pub model_id: String,
    pub status: String, // "running" | "paused" | "completed" | "interrupted" | "failed"
    pub global_step: u64,
    pub fl_round: u64,
    pub cumulative_elapsed_secs: f64,
    pub latest_checkpoint_path: Option<String>,
    pub updated_at_utc: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MetricPoint {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MlBundleManifest {
    pub format_version: String,
    pub model_id: String,
    pub display_name: String,
    pub paradigm: String,
    pub task: String,
    pub modality: String,
    pub created_at_utc: String,
    pub framework: String,
    pub weights_file: String,
    pub preprocessing_dag_file: Option<String>,
    pub input_schema: serde_json::Value,
    pub output_schema: serde_json::Value,
    pub training_metadata: serde_json::Value,
    pub primary_metrics: serde_json::Value,
}

pub struct AppStorage {
    conn: Connection,
    #[allow(dead_code)]
    base_dir: PathBuf,
}

impl AppStorage {
    pub fn open(base_dir: impl Into<PathBuf>) -> Result<Self> {
        let base_dir = base_dir.into();
        fs::create_dir_all(&base_dir)?;
        let db_path = base_dir.join("mlcraft.db");
        let conn = Connection::open(&db_path)
            .with_context(|| format!("Failed to open SQLite DB at {}", db_path.display()))?;

        // Enforce WAL mode for power-loss safety during 24h-168h+ runs
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;

        let storage = Self { conn, base_dir };
        storage.init_schema()?;
        Ok(storage)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let storage = Self {
            conn,
            base_dir: PathBuf::from("."),
        };
        storage.init_schema()?;
        Ok(storage)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS training_runs (
                run_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                paradigm TEXT NOT NULL,
                task TEXT NOT NULL,
                modality TEXT NOT NULL,
                model_id TEXT NOT NULL,
                status TEXT NOT NULL,
                global_step INTEGER NOT NULL DEFAULT 0,
                fl_round INTEGER NOT NULL DEFAULT 0,
                cumulative_elapsed_secs REAL NOT NULL DEFAULT 0.0,
                latest_checkpoint_path TEXT,
                updated_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS run_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                series_name TEXT NOT NULL,
                step REAL NOT NULL,
                value REAL NOT NULL,
                recorded_at_utc TEXT NOT NULL,
                FOREIGN KEY(run_id) REFERENCES training_runs(run_id) ON DELETE CASCADE
            );
            CREATE INDEX IF NOT EXISTS idx_run_metrics_lookup
                ON run_metrics(run_id, series_name, step);

            CREATE TABLE IF NOT EXISTS model_registry (
                registry_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                paradigm TEXT NOT NULL,
                task TEXT NOT NULL,
                modality TEXT NOT NULL,
                file_format TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS api_chat_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT,
                stage TEXT NOT NULL,
                role TEXT NOT NULL,
                content_json TEXT NOT NULL,
                created_at_utc TEXT NOT NULL
            );
            "#,
        )?;
        Ok(())
    }

    pub fn upsert_run(&self, run: &TrainingRunRecord) -> Result<()> {
        self.conn.execute(
            r#"
            INSERT INTO training_runs (
                run_id, display_name, paradigm, task, modality, model_id, status,
                global_step, fl_round, cumulative_elapsed_secs, latest_checkpoint_path, updated_at_utc
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)
            ON CONFLICT(run_id) DO UPDATE SET
                status=excluded.status,
                global_step=excluded.global_step,
                fl_round=excluded.fl_round,
                cumulative_elapsed_secs=excluded.cumulative_elapsed_secs,
                latest_checkpoint_path=excluded.latest_checkpoint_path,
                updated_at_utc=excluded.updated_at_utc
            "#,
            params![
                run.run_id,
                run.display_name,
                run.paradigm,
                run.task,
                run.modality,
                run.model_id,
                run.status,
                run.global_step as i64,
                run.fl_round as i64,
                run.cumulative_elapsed_secs,
                run.latest_checkpoint_path,
                run.updated_at_utc,
            ],
        )?;
        Ok(())
    }

    /// Detects runs left in `running` state after a crash or power outage so the UI
    /// can show the 1-click "Resume Interrupted Training Run" prompt on startup.
    pub fn detect_interrupted_runs(&self) -> Result<Vec<TrainingRunRecord>> {
        let mut stmt = self.conn.prepare(
            "SELECT run_id, display_name, paradigm, task, modality, model_id, status,
                    global_step, fl_round, cumulative_elapsed_secs, latest_checkpoint_path, updated_at_utc
             FROM training_runs WHERE status IN ('running', 'interrupted', 'paused')
             ORDER BY updated_at_utc DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(TrainingRunRecord {
                run_id: row.get(0)?,
                display_name: row.get(1)?,
                paradigm: row.get(2)?,
                task: row.get(3)?,
                modality: row.get(4)?,
                model_id: row.get(5)?,
                status: row.get(6)?,
                global_step: row.get::<_, i64>(7)? as u64,
                fl_round: row.get::<_, i64>(8)? as u64,
                cumulative_elapsed_secs: row.get(9)?,
                latest_checkpoint_path: row.get(10)?,
                updated_at_utc: row.get(11)?,
            })
        })?;

        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn append_metric(&self, run_id: &str, series_name: &str, step: f64, value: f64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO run_metrics (run_id, series_name, step, value, recorded_at_utc)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![run_id, series_name, step, value, Utc::now().to_rfc3339()],
        )?;
        Ok(())
    }

    /// Streams metrics directly from SQLite and serves an LTTB-downsampled series so UI
    /// memory stays strictly bounded even across 72h–168h+ continuous training runs.
    pub fn get_metrics_lttb(
        &self,
        run_id: &str,
        series_name: &str,
        threshold: usize,
    ) -> Result<Vec<MetricPoint>> {
        let mut stmt = self.conn.prepare(
            "SELECT step, value FROM run_metrics
             WHERE run_id = ?1 AND series_name = ?2
             ORDER BY step ASC",
        )?;
        let raw: Vec<MetricPoint> = stmt
            .query_map(params![run_id, series_name], |row| {
                Ok(MetricPoint {
                    x: row.get(0)?,
                    y: row.get(1)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(lttb_downsample(&raw, threshold))
    }
}

/// Largest-Triangle-Three-Buckets (LTTB) downsampling for preserving visual peaks/troughs
/// while capping rendered chart points.
pub fn lttb_downsample(data: &[MetricPoint], threshold: usize) -> Vec<MetricPoint> {
    let n = data.len();
    if threshold >= n || threshold == 0 {
        return data.to_vec();
    }
    if threshold <= 2 {
        return if n >= 2 {
            vec![data[0], data[n - 1]]
        } else {
            data.to_vec()
        };
    }

    let mut sampled = Vec::with_capacity(threshold);
    sampled.push(data[0]);

    let bucket_size = (n - 2) as f64 / (threshold - 2) as f64;
    let mut a_idx = 0usize;

    for i in 0..(threshold - 2) {
        let avg_start = ((i + 1) as f64 * bucket_size).floor() as usize + 1;
        let avg_end = (((i + 2) as f64 * bucket_size).floor() as usize + 1).min(n);

        let (mut avg_x, mut avg_y) = (0.0, 0.0);
        let avg_len = (avg_end - avg_start).max(1) as f64;
        for pt in &data[avg_start..avg_end] {
            avg_x += pt.x;
            avg_y += pt.y;
        }
        avg_x /= avg_len;
        avg_y /= avg_len;

        let range_start = (i as f64 * bucket_size).floor() as usize + 1;
        let range_end = (((i + 1) as f64 * bucket_size).floor() as usize + 1).min(n);

        let point_a = data[a_idx];
        let mut max_area = -1.0_f64;
        let mut next_idx = range_start;

        for (offset, pt) in data[range_start..range_end].iter().enumerate() {
            let area = ((point_a.x - avg_x) * (pt.y - point_a.y)
                - (point_a.x - pt.x) * (avg_y - point_a.y))
                .abs()
                * 0.5;
            if area > max_area {
                max_area = area;
                next_idx = range_start + offset;
            }
        }

        sampled.push(data[next_idx]);
        a_idx = next_idx;
    }

    sampled.push(data[n - 1]);
    sampled
}

/// Package weights + preprocessing DAG + manifest into a self-contained `.mlbundle` (zip + zstd).
pub fn write_mlbundle(
    output_path: &Path,
    manifest: &MlBundleManifest,
    weights_bytes: &[u8],
    preprocessing_dag_json: Option<&str>,
) -> Result<String> {
    let tmp_path = output_path.with_extension("mlbundle.tmp");
    let file = File::create(&tmp_path)?;
    let mut zip = ZipWriter::new(file);
    let options = SimpleFileOptions::default().compression_method(CompressionMethod::Zstd);

    zip.start_file("manifest.json", options)?;
    let manifest_bytes = serde_json::to_vec_pretty(manifest)?;
    zip.write_all(&manifest_bytes)?;

    zip.start_file(&manifest.weights_file, options)?;
    zip.write_all(weights_bytes)?;

    if let (Some(dag_file), Some(dag_json)) = (&manifest.preprocessing_dag_file, preprocessing_dag_json) {
        zip.start_file(dag_file, options)?;
        zip.write_all(dag_json.as_bytes())?;
    }

    let mut finished = zip.finish()?;
    finished.flush()?;
    finished.sync_all()?;
    drop(finished);

    fs::rename(&tmp_path, output_path)?;

    let mut hasher = Sha256::new();
    let mut buf = Vec::new();
    File::open(output_path)?.read_to_end(&mut buf)?;
    hasher.update(&buf);
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{:02x}", b)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lttb_bounds_multi_day_series() {
        let pts: Vec<MetricPoint> = (0..10_000)
            .map(|i| MetricPoint {
                x: i as f64,
                y: (i as f64 * 0.01).sin() + if i == 5_123 { 5.0 } else { 0.0 },
            })
            .collect();
        let down = lttb_downsample(&pts, 200);
        assert_eq!(down.len(), 200);
        assert_eq!(down.first().unwrap().x, 0.0);
        assert_eq!(down.last().unwrap().x, 9_999.0);
        // Peak at 5123 should be preserved by triangle area heuristic
        assert!(down.iter().any(|p| p.y > 4.0));
    }

    #[test]
    fn detects_interrupted_run_and_lttb_metrics() {
        let store = AppStorage::open_in_memory().unwrap();
        let run = TrainingRunRecord {
            run_id: "run-1".into(),
            display_name: "ViT-MAE 72h".into(),
            paradigm: "self_supervised".into(),
            task: "masked_autoencoder".into(),
            modality: "vision".into(),
            model_id: "mae_vit_base".into(),
            status: "running".into(),
            global_step: 42_000,
            fl_round: 14,
            cumulative_elapsed_secs: 18_420.0,
            latest_checkpoint_path: Some("checkpoints/latest.ckpt".into()),
            updated_at_utc: Utc::now().to_rfc3339(),
        };
        store.upsert_run(&run).unwrap();
        for i in 0..50 {
            store.append_metric("run-1", "loss", i as f64, 1.0 / (i as f64 + 1.0)).unwrap();
        }
        let interrupted = store.detect_interrupted_runs().unwrap();
        assert_eq!(interrupted.len(), 1);
        assert_eq!(interrupted[0].run_id, "run-1");

        let down = store.get_metrics_lttb("run-1", "loss", 10).unwrap();
        assert_eq!(down.len(), 10);
    }
}
