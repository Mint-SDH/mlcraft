//! Model-specific metadata-only extraction schemas covering all 8 required model families.
//! Raw rows, raw images, raw audio, raw text documents, and PII are structurally excluded.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileFamily {
    LinearDistanceMlp,
    TreeEnsembles,
    Unsupervised,
    SemiSupervised,
    Vision,
    NlpText,
    Audio,
    ReinforcementLearning,
}

impl ProfileFamily {
    /// Deterministically maps a model ID / paradigm / modality to its metadata profile family.
    pub fn from_model(paradigm: &str, modality: &str, model_id: &str) -> Self {
        let p = paradigm.to_lowercase();
        let m = modality.to_lowercase();
        let id = model_id.to_lowercase();

        if p == "reinforcement_learning" || m == "rl_environment" {
            return Self::ReinforcementLearning;
        }
        if m == "vision" {
            return Self::Vision;
        }
        if m == "text" {
            return Self::NlpText;
        }
        if m == "audio" {
            return Self::Audio;
        }
        if p == "semi_supervised" {
            return Self::SemiSupervised;
        }
        if p == "unsupervised" {
            return Self::Unsupervised;
        }
        if id.contains("xgb")
            || id.contains("lightgbm")
            || id.contains("lgbm")
            || id.contains("catboost")
            || id.contains("random_forest")
            || id.contains("forest")
            || id.contains("gbdt")
        {
            return Self::TreeEnsembles;
        }
        Self::LinearDistanceMlp
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::LinearDistanceMlp => "Linear / Logistic / SVM / kNN / MLP",
            Self::TreeEnsembles => "Tree Ensembles (XGBoost / LightGBM / RF / CatBoost)",
            Self::Unsupervised => "Unsupervised (K-Means / HDBSCAN / Isolation Forest / PCA / UMAP)",
            Self::SemiSupervised => "Semi-Supervised (FixMatch / Self-Training / Label Propagation)",
            Self::Vision => "Vision (CNN / ViT / MAE / SimCLR)",
            Self::NlpText => "NLP / Text (DistilBERT / DeBERTa / MLM)",
            Self::Audio => "Audio (Spectrogram CNN / Audio Transformer)",
            Self::ReinforcementLearning => "Reinforcement Learning (DQN / PPO / SAC / Offline RL)",
        }
    }

    /// Required statistical signals surfaced for each family.
    pub fn tracked_signals(&self) -> &'static [&'static str] {
        match self {
            Self::LinearDistanceMlp => &[
                "missing_pct", "cardinality", "skewness", "kurtosis", "iqr_outlier_pct",
                "zscore_outlier_pct", "min_max_mean_std", "vif_multicollinearity",
                "pearson_spearman_corr", "class_balance",
            ],
            Self::TreeEnsembles => &[
                "missing_pct", "missing_target_corr", "categorical_cardinality",
                "mutual_information", "zero_variance", "duplicate_pct",
                "single_feature_auc_leakage", "monotonic_id_columns",
            ],
            Self::Unsupervised => &[
                "per_feature_variance", "hopkins_clusterability", "pairwise_correlation",
                "scale_disparity_ratio", "distance_percentiles", "sparsity_pct",
            ],
            Self::SemiSupervised => &[
                "labeled_vs_unlabeled_counts", "ks_test_covariate_shift", "psi_shift",
                "labeled_class_balance", "graph_density",
            ],
            Self::Vision => &[
                "image_count", "resolution_histogram", "aspect_ratios", "color_channels",
                "corrupt_file_count", "perceptual_phash_duplicates", "channel_mean_std",
                "class_balance",
            ],
            Self::NlpText => &[
                "doc_count", "token_length_p50_p95_p99", "vocab_size", "empty_duplicate_pct",
                "language_distribution", "html_url_boilerplate_hit_rates",
            ],
            Self::Audio => &[
                "sample_rates", "duration_percentiles", "channel_counts",
                "silent_clipped_pct", "snr_estimates",
            ],
            Self::ReinforcementLearning => &[
                "obs_shape_bounds", "obs_nan_inf_counts", "action_space_type",
                "reward_distribution", "reward_sparsity_pct", "episode_length_percentiles",
            ],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ColumnMetadata {
    pub name: String,
    pub dtype: String,
    pub missing_pct: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cardinality: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zero_variance: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duplicate_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skewness: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kurtosis: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub iqr_outlier_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zscore_outlier_pct: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub std: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vif: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mutual_info: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub single_feature_auc: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub missing_target_corr: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ks_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub psi_shift: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub monotonic_id_suspected: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub leakage_suspected: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TargetInfo {
    pub column: String,
    pub kind: String, // "binary" | "multiclass" | "continuous" | "none"
    pub class_ratios: BTreeMap<String, f64>,
    pub minority_class_pct: Option<f64>,
    pub skewness: Option<f64>,
    pub has_zeros: bool,
    pub outlier_ratio: Option<f64>,
}

/// Strictly metadata-only profile transmitted to external LLM APIs (after Firewall inspection).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetadataProfile {
    pub schema_version: String,
    pub profile_family: ProfileFamily,
    pub paradigm: String,
    pub task: String,
    pub modality: String,
    pub model_id: String,
    pub anonymized: bool,
    pub row_or_item_count: u64,
    pub summary_stats: BTreeMap<String, serde_json::Value>,
    pub column_stats: Vec<ColumnMetadata>,
    pub target_info: Option<TargetInfo>,
    pub warnings: Vec<String>,
}
