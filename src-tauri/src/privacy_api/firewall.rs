//! Hard-coded Zero-Raw-Data Privacy Firewall.
//! Structurally enforces:
//! 1. Payload size cap (max 32 KB).
//! 2. Deep recursive scan rejecting any forbidden raw-data field names.
//! 3. Optional column-name anonymization (`col_01`, `col_02`, ...) with reversible map.
//! 4. Exact JSON transparency preview for the UI before any outbound network call.

use super::metadata_profiles::MetadataProfile;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const MAX_OUTBOUND_PAYLOAD_BYTES: usize = 32 * 1024;

const FORBIDDEN_RAW_KEYS: &[&str] = &[
    "rows", "raw_rows", "samples", "raw_data", "records", "values",
    "image_bytes", "pixels", "base64", "audio_bytes", "waveform",
    "raw_text", "documents", "email", "ssn", "phone", "password", "api_key",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnonymizationMap {
    pub forward: BTreeMap<String, String>,
    pub reverse: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FirewallInspection {
    pub approved: bool,
    pub payload_bytes: usize,
    pub max_bytes: usize,
    pub anonymized: bool,
    pub violations: Vec<String>,
    pub exact_json_preview: String,
    pub anonymization_map: Option<AnonymizationMap>,
}

/// Sanitize and inspect a MetadataProfile before any external LLM transmission.
pub fn inspect_and_prepare(profile: &MetadataProfile, anonymize_columns: bool) -> Result<FirewallInspection> {
    let mut sanitized = profile.clone();
    let mut anon_map = None;

    if anonymize_columns {
        let mut forward = BTreeMap::new();
        let mut reverse = BTreeMap::new();
        for (idx, col) in sanitized.column_stats.iter_mut().enumerate() {
            let alias = format!("col_{:02}", idx + 1);
            forward.insert(col.name.clone(), alias.clone());
            reverse.insert(alias.clone(), col.name.clone());
            col.name = alias;
        }
        if let Some(target) = sanitized.target_info.as_mut() {
            if let Some(alias) = forward.get(&target.column) {
                target.column = alias.clone();
            }
        }
        sanitized.anonymized = true;
        anon_map = Some(AnonymizationMap { forward, reverse });
    }

    let json_val = serde_json::to_value(&sanitized)?;
    let mut violations = Vec::new();
    scan_value_for_forbidden_keys(&json_val, "$", &mut violations);

    let pretty = serde_json::to_string_pretty(&json_val)?;
    let byte_len = pretty.len();
    if byte_len > MAX_OUTBOUND_PAYLOAD_BYTES {
        violations.push(format!(
            "Payload size {} bytes exceeds hard 32 KB limit ({} bytes).",
            byte_len, MAX_OUTBOUND_PAYLOAD_BYTES
        ));
    }

    Ok(FirewallInspection {
        approved: violations.is_empty(),
        payload_bytes: byte_len,
        max_bytes: MAX_OUTBOUND_PAYLOAD_BYTES,
        anonymized: anonymize_columns,
        violations,
        exact_json_preview: pretty,
        anonymization_map: anon_map,
    })
}

fn scan_value_for_forbidden_keys(val: &Value, path: &str, violations: &mut Vec<String>) {
    match val {
        Value::Object(map) => {
            for (k, v) in map {
                let lower = k.to_lowercase();
                if FORBIDDEN_RAW_KEYS.contains(&lower.as_str()) {
                    violations.push(format!("Forbidden raw-data key '{}' detected at {}", k, path));
                }
                scan_value_for_forbidden_keys(v, &format!("{}.{}", path, k), violations);
            }
        }
        Value::Array(arr) => {
            for (i, item) in arr.iter().enumerate() {
                scan_value_for_forbidden_keys(item, &format!("{}[{}]", path, i), violations);
            }
        }
        _ => {}
    }
}

/// Restores original column names locally after receiving an anonymized LLM ActionPlan.
pub fn deanonymize_target(target: &str, map: &Option<AnonymizationMap>) -> String {
    if let Some(m) = map {
        if let Some(orig) = m.reverse.get(target) {
            return orig.clone();
        }
    }
    target.to_string()
}

pub fn enforce_approved(inspection: &FirewallInspection) -> Result<()> {
    if !inspection.approved {
        bail!(
            "Privacy Firewall blocked outbound request: {}",
            inspection.violations.join(" | ")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::privacy_api::metadata_profiles::{ColumnMetadata, ProfileFamily};

    #[test]
    fn anonymizes_and_approves_clean_metadata() {
        let profile = MetadataProfile {
            schema_version: "1.0.0".into(),
            profile_family: ProfileFamily::TreeEnsembles,
            paradigm: "supervised".into(),
            task: "binary_classification".into(),
            modality: "tabular".into(),
            model_id: "xgboost".into(),
            anonymized: false,
            row_or_item_count: 500_000,
            summary_stats: BTreeMap::new(),
            column_stats: vec![ColumnMetadata {
                name: "student_income_usd".into(),
                dtype: "Float64".into(),
                missing_pct: 4.2,
                cardinality: Some(12000),
                zero_variance: Some(false),
                duplicate_pct: None,
                skewness: Some(2.3),
                kurtosis: None,
                iqr_outlier_pct: Some(1.8),
                zscore_outlier_pct: None,
                min: Some(0.0),
                max: Some(250_000.0),
                mean: Some(42_000.0),
                std: Some(18_500.0),
                vif: None,
                mutual_info: Some(0.41),
                single_feature_auc: Some(0.76),
                missing_target_corr: Some(0.11),
                ks_shift: None,
                psi_shift: None,
                monotonic_id_suspected: Some(false),
                leakage_suspected: Some(false),
            }],
            target_info: None,
            warnings: vec![],
        };

        let insp = inspect_and_prepare(&profile, true).unwrap();
        assert!(insp.approved);
        assert!(!insp.exact_json_preview.contains("student_income_usd"));
        assert!(insp.exact_json_preview.contains("col_01"));
        assert_eq!(
            deanonymize_target("col_01", &insp.anonymization_map),
            "student_income_usd"
        );
    }

    #[test]
    fn blocks_forbidden_raw_data_keys() {
        let mut bad_summary = BTreeMap::new();
        bad_summary.insert("rows".into(), serde_json::json!([["alice", "secret"]]));
        let profile = MetadataProfile {
            schema_version: "1.0.0".into(),
            profile_family: ProfileFamily::LinearDistanceMlp,
            paradigm: "supervised".into(),
            task: "regression".into(),
            modality: "tabular".into(),
            model_id: "ridge".into(),
            anonymized: false,
            row_or_item_count: 10,
            summary_stats: bad_summary,
            column_stats: vec![],
            target_info: None,
            warnings: vec![],
        };

        let insp = inspect_and_prepare(&profile, false).unwrap();
        assert!(!insp.approved);
        assert!(insp.violations.iter().any(|v| v.contains("rows")));
    }
}
