//! 100% Offline Statistical Heuristic Advisor.
//! Works with zero API keys and zero internet access for air-gapped schools or manual mode.

use super::metadata_profiles::{MetadataProfile, ProfileFamily};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActionItem {
    pub id: String,
    pub action: String,
    pub target: String,
    pub params: serde_json::Value,
    pub enabled: bool,
    pub priority: String, // "critical" | "recommended" | "optional"
    pub explanation: String,
    pub origin: String, // "api" | "heuristic" | "user"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActionPlan {
    pub schema_version: String,
    pub stage: String, // "cleaning" | "feature_selection" | "modality_policy" | "rl_state_policy"
    pub model_id: String,
    pub source: String,
    pub summary: String,
    pub items: Vec<ActionItem>,
}

pub fn generate_offline_cleaning_plan(profile: &MetadataProfile) -> ActionPlan {
    let mut items = Vec::new();
    let family = profile.profile_family;

    if family == ProfileFamily::TreeEnsembles {
        items.push(ActionItem {
            id: "skip-scaling-trees".into(),
            action: "skip_scaling".into(),
            target: "*".into(),
            params: serde_json::json!({ "reason": "monotonic_invariant" }),
            enabled: true,
            priority: "recommended".into(),
            explanation: "Tree ensembles (XGBoost/LightGBM/CatBoost/Random Forest) split on value order rather than distance, so scaling numeric columns does not improve accuracy and makes trees harder for students to interpret.".into(),
            origin: "heuristic".into(),
        });
    }

    for col in &profile.column_stats {
        if col.zero_variance.unwrap_or(false) {
            items.push(ActionItem {
                id: format!("drop-const-{}", col.name),
                action: "drop_column".into(),
                target: col.name.clone(),
                params: serde_json::json!({ "reason": "zero_variance" }),
                enabled: true,
                priority: "critical".into(),
                explanation: format!("Column '{}' has zero variance (same value everywhere), so it carries no predictive signal and wastes memory and compute.", col.name),
                origin: "heuristic".into(),
            });
            continue;
        }

        if col.leakage_suspected.unwrap_or(false) || col.single_feature_auc.unwrap_or(0.0) > 0.98 {
            items.push(ActionItem {
                id: format!("drop-leak-{}", col.name),
                action: "drop_column".into(),
                target: col.name.clone(),
                params: serde_json::json!({ "reason": "target_leakage" }),
                enabled: true,
                priority: "critical".into(),
                explanation: format!("Column '{}' has single-feature AUC > 0.98, strongly indicating future/target leakage. Keeping it would inflate validation scores and fail completely on real-world data.", col.name),
                origin: "heuristic".into(),
            });
            continue;
        }

        if col.monotonic_id_suspected.unwrap_or(false) && family == ProfileFamily::TreeEnsembles {
            items.push(ActionItem {
                id: format!("drop-id-{}", col.name),
                action: "drop_column".into(),
                target: col.name.clone(),
                params: serde_json::json!({ "reason": "monotonic_id" }),
                enabled: true,
                priority: "critical".into(),
                explanation: format!("Column '{}' behaves like a monotonic row ID. Trees easily memorize ID ranges, hurting generalization to unseen rows.", col.name),
                origin: "heuristic".into(),
            });
        }

        if col.missing_pct > 0.0 {
            if family == ProfileFamily::TreeEnsembles && col.missing_target_corr.unwrap_or(0.0).abs() > 0.05 {
                items.push(ActionItem {
                    id: format!("preserve-na-{}", col.name),
                    action: "preserve_missing_indicator".into(),
                    target: col.name.clone(),
                    params: serde_json::json!({ "missingPct": col.missing_pct }),
                    enabled: true,
                    priority: "recommended".into(),
                    explanation: format!("Missingness in '{}' ({:.1}%) correlates with the target. Adding a binary missing indicator (or using native NaN splits) preserves this useful clue.", col.name, col.missing_pct),
                    origin: "heuristic".into(),
                });
            } else {
                let strategy = if col.skewness.unwrap_or(0.0).abs() > 1.0 { "median" } else { "mean" };
                items.push(ActionItem {
                    id: format!("impute-{}", col.name),
                    action: "impute_missing".into(),
                    target: col.name.clone(),
                    params: serde_json::json!({ "strategy": strategy, "missingPct": col.missing_pct }),
                    enabled: true,
                    priority: if col.missing_pct > 15.0 { "critical".into() } else { "recommended".into() },
                    explanation: format!("Column '{}' is missing {:.1}% of values. Imputing with the {} avoids dropping rows and resists skew.", col.name, col.missing_pct, strategy),
                    origin: "heuristic".into(),
                });
            }
        }

        if matches!(family, ProfileFamily::LinearDistanceMlp | ProfileFamily::Unsupervised) {
            if col.skewness.unwrap_or(0.0).abs() > 1.2 && col.min.unwrap_or(0.0) >= 0.0 {
                items.push(ActionItem {
                    id: format!("log1p-{}", col.name),
                    action: "transform_log1p".into(),
                    target: col.name.clone(),
                    params: serde_json::json!({ "skewness": col.skewness }),
                    enabled: true,
                    priority: "recommended".into(),
                    explanation: format!("Column '{}' is heavily skewed ({:.2}). A log1p transform stabilizes variance and helps distance/linear models converge cleanly.", col.name, col.skewness.unwrap_or(0.0)),
                    origin: "heuristic".into(),
                });
            }
            if col.iqr_outlier_pct.unwrap_or(0.0) > 2.5 {
                items.push(ActionItem {
                    id: format!("cap-iqr-{}", col.name),
                    action: "winsorize_iqr".into(),
                    target: col.name.clone(),
                    params: serde_json::json!({ "factor": 1.5 }),
                    enabled: true,
                    priority: "recommended".into(),
                    explanation: format!("Column '{}' has {:.1}% IQR outliers. Capping extreme tails prevents gradient/margin distortion in {} models.", col.name, col.iqr_outlier_pct.unwrap_or(0.0), family.display_name()),
                    origin: "heuristic".into(),
                });
            }
            if col.dtype.to_lowercase().contains("float") || col.dtype.to_lowercase().contains("int") {
                items.push(ActionItem {
                    id: format!("scale-{}", col.name),
                    action: "scale_standard".into(),
                    target: col.name.clone(),
                    params: serde_json::json!({ "method": if col.iqr_outlier_pct.unwrap_or(0.0) > 2.5 { "robust" } else { "standard" } }),
                    enabled: true,
                    priority: "critical".into(),
                    explanation: format!("Scaling '{}' puts all numeric dimensions on a comparable unit scale so large-magnitude columns do not dominate distances or weights.", col.name),
                    origin: "heuristic".into(),
                });
            }
            if col.vif.unwrap_or(0.0) > 10.0 {
                items.push(ActionItem {
                    id: format!("vif-warn-{}", col.name),
                    action: "flag_multicollinear".into(),
                    target: col.name.clone(),
                    params: serde_json::json!({ "vif": col.vif }),
                    enabled: false,
                    priority: "optional".into(),
                    explanation: format!("Column '{}' has high VIF ({:.1} > 10), meaning it is strongly predictable from other features. Consider dropping it or enabling L2/Ridge regularization.", col.name, col.vif.unwrap_or(0.0)),
                    origin: "heuristic".into(),
                });
            }
        }
    }

    ActionPlan {
        schema_version: "1.0.0".into(),
        stage: "cleaning".into(),
        model_id: profile.model_id.clone(),
        source: "offline_heuristic".into(),
        summary: format!(
            "Generated {} offline statistical cleaning rules tailored for {} ({} columns analyzed, zero data left this PC).",
            items.len(),
            family.display_name(),
            profile.column_stats.len()
        ),
        items,
    }
}

pub fn generate_offline_feature_plan(profile: &MetadataProfile) -> ActionPlan {
    let mut items = Vec::new();
    let stage = match profile.profile_family {
        ProfileFamily::Vision | ProfileFamily::NlpText | ProfileFamily::Audio => "modality_policy",
        ProfileFamily::ReinforcementLearning => "rl_state_policy",
        _ => "feature_selection",
    };

    match profile.profile_family {
        ProfileFamily::Vision => {
            items.push(ActionItem {
                id: "safe-aug-no-flip-check".into(),
                action: "augmentation_policy".into(),
                target: "image_pipeline".into(),
                params: serde_json::json!({ "horizontalFlip": false, "randomResizedCrop": true, "colorJitter": 0.2 }),
                enabled: true,
                priority: "recommended".into(),
                explanation: "Horizontal flip is disabled by default until you confirm your labels are symmetric (flipping digits like 6/9 or text signs destroys label meaning).".into(),
                origin: "heuristic".into(),
            });
        }
        ProfileFamily::NlpText => {
            items.push(ActionItem {
                id: "seq-len-p95".into(),
                action: "tokenization_policy".into(),
                target: "text_pipeline".into(),
                params: serde_json::json!({ "truncationPercentile": 95, "dynamicPadding": true }),
                enabled: true,
                priority: "recommended".into(),
                explanation: "Truncating at the p95 token length captures almost all context while avoiding quadratic attention VRAM spikes on rare ultra-long documents.".into(),
                origin: "heuristic".into(),
            });
        }
        ProfileFamily::Audio => {
            items.push(ActionItem {
                id: "mel-spec-default".into(),
                action: "spectrogram_policy".into(),
                target: "audio_pipeline".into(),
                params: serde_json::json!({ "sampleRate": 16000, "nMels": 80, "mono": true }),
                enabled: true,
                priority: "recommended".into(),
                explanation: "Resampling to 16 kHz mono with 80 log-mel bins preserves speech/environmental harmonics while keeping GPU memory compact.".into(),
                origin: "heuristic".into(),
            });
        }
        ProfileFamily::ReinforcementLearning => {
            items.push(ActionItem {
                id: "vec-normalize-obs".into(),
                action: "observation_normalization".into(),
                target: "env_wrapper".into(),
                params: serde_json::json!({ "normObs": true, "normReward": true, "clipObs": 10.0 }),
                enabled: true,
                priority: "critical".into(),
                explanation: "Running observation normalization keeps policy neural network activations well-conditioned across varying sensor scales.".into(),
                origin: "heuristic".into(),
            });
        }
        _ => {
            for col in &profile.column_stats {
                let keep = !col.zero_variance.unwrap_or(false)
                    && !col.leakage_suspected.unwrap_or(false)
                    && !col.monotonic_id_suspected.unwrap_or(false);
                items.push(ActionItem {
                    id: format!("feat-{}", col.name),
                    action: if keep { "keep_feature".into() } else { "drop_feature".into() },
                    target: col.name.clone(),
                    params: serde_json::json!({
                        "mutualInfo": col.mutual_info,
                        "vif": col.vif,
                        "ksShift": col.ks_shift,
                    }),
                    enabled: keep,
                    priority: if keep { "recommended".into() } else { "critical".into() },
                    explanation: if keep {
                        format!("Retained '{}' based on non-zero variance and absence of leakage indicators (MI: {:?}).", col.name, col.mutual_info)
                    } else {
                        format!("Dropped '{}' because offline diagnostics flagged constant values, row-ID behavior, or severe target leakage.", col.name)
                    },
                    origin: "heuristic".into(),
                });
            }
        }
    }

    ActionPlan {
        schema_version: "1.0.0".into(),
        stage: stage.into(),
        model_id: profile.model_id.clone(),
        source: "offline_heuristic".into(),
        summary: format!(
            "Generated {} offline {} decisions for {}.",
            items.len(),
            stage.replace('_', " "),
            profile.model_id
        ),
        items,
    }
}
