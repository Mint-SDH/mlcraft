//! Smart Model-Specific Metric Selector Engine.
//! Prevents blindly defaulting to Accuracy on imbalanced binary classification or anomaly detection.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricRecommendation {
    pub id: String,
    pub label: String,
    pub role: String, // "primary" | "secondary" | "suppressed"
    pub higher_is_better: Option<bool>,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricSuite {
    pub suite_key: String,
    pub headline: String,
    pub primary: Vec<MetricRecommendation>,
    pub secondary: Vec<MetricRecommendation>,
    pub suppressed: Vec<MetricRecommendation>,
    pub visuals: Vec<String>,
    pub accuracy_paradox_warning: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetricSelectionRequest {
    pub paradigm: String,
    pub task: String,
    pub minority_class_pct: Option<f64>,
    pub num_classes: Option<u32>,
    #[serde(default)]
    pub heavy_outliers: bool,
    #[serde(default)]
    pub target_has_zeros: bool,
    #[serde(default)]
    pub has_ground_truth_labels: bool,
}

pub fn select_metrics(req: &MetricSelectionRequest) -> MetricSuite {
    let p = req.paradigm.to_lowercase();
    let t = req.task.to_lowercase();

    match p.as_str() {
        "supervised" if t.contains("binary") => {
            if let Some(min_pct) = req.minority_class_pct {
                if min_pct < 15.0 {
                    return MetricSuite {
                        suite_key: "binary_imbalanced".into(),
                        headline: "Imbalanced Binary Classification Suite".into(),
                        primary: vec![
                            m("pr_auc", "PR-AUC (Avg Precision)", "primary", Some(true), "Focuses on minority-class precision and recall without inflation from true negatives."),
                            m("mcc", "Matthews Correlation (MCC)", "primary", Some(true), "Balanced correlation across all four confusion matrix quadrants."),
                            m("f1", "F1-Score", "primary", Some(true), "Harmonic mean of precision and recall on the rare class."),
                            m("recall_at_precision", "Recall @ Fixed Precision", "primary", Some(true), "Rare positive capture rate at an acceptable false-alarm budget."),
                        ],
                        secondary: vec![m("roc_auc", "ROC-AUC", "secondary", Some(true), "Threshold-independent ranking quality.")],
                        suppressed: vec![m(
                            "accuracy",
                            "Raw Accuracy",
                            "suppressed",
                            Some(true),
                            &format!(
                                "Hidden because minority class is {:.1}% (<15%). Always predicting majority yields {:.1}% accuracy with zero real skill (Accuracy Paradox).",
                                min_pct, 100.0 - min_pct
                            ),
                        )],
                        visuals: vec!["pr_curve".into(), "normalized_confusion_matrix".into(), "threshold_slider".into()],
                        accuracy_paradox_warning: Some(format!("Minority class is {:.1}%. Raw Accuracy is hidden from hero cards.", min_pct)),
                    };
                }
            }
            MetricSuite {
                suite_key: "binary_balanced".into(),
                headline: "Balanced Binary Classification Suite".into(),
                primary: vec![
                    m("f1", "F1-Score", "primary", Some(true), "Balances precision and recall."),
                    m("roc_auc", "ROC-AUC", "primary", Some(true), "Separability across thresholds."),
                    m("accuracy", "Accuracy", "primary", Some(true), "Appropriate because classes are balanced."),
                    m("log_loss", "Log-Loss", "primary", Some(false), "Probability calibration quality."),
                ],
                secondary: vec![],
                suppressed: vec![],
                visuals: vec!["confusion_matrix".into(), "roc_curve".into(), "calibration_plot".into()],
                accuracy_paradox_warning: None,
            }
        }
        "supervised" if t.contains("multi") => {
            let mut primary = vec![
                m("macro_f1", "Macro-F1", "primary", Some(true), "Equal weight per class regardless of support."),
                m("weighted_f1", "Weighted-F1", "primary", Some(true), "Support-weighted F1 score."),
                m("balanced_accuracy", "Balanced Accuracy", "primary", Some(true), "Mean recall across classes."),
                m("cross_entropy", "Cross-Entropy", "primary", Some(false), "Multi-class probability calibration."),
            ];
            if req.num_classes.unwrap_or(0) > 10 {
                primary.push(m("top_k", "Top-5 Accuracy", "primary", Some(true), "Essential when discriminating >10 classes."));
            }
            MetricSuite {
                suite_key: "multiclass".into(),
                headline: "Multi-Class Classification Suite".into(),
                primary,
                secondary: vec![],
                suppressed: vec![],
                visuals: vec!["per_class_confusion_heatmap".into(), "per_class_pr_breakdown".into()],
                accuracy_paradox_warning: None,
            }
        }
        "supervised" if t.contains("regress") => {
            if req.heavy_outliers {
                MetricSuite {
                    suite_key: "regression_robust".into(),
                    headline: "Robust Regression Suite (Heavy Outliers / Skewed)".into(),
                    primary: vec![
                        m("mae", "MAE", "primary", Some(false), "Resistant to extreme outlier errors."),
                        m("huber", "Huber Loss", "primary", Some(false), "Smooth near zero, linear in tails."),
                        m("medae", "Median Absolute Error", "primary", Some(false), "Typical error ignoring extreme tails."),
                        m("rmsle", "RMSLE", "primary", Some(false), "Relative error on skewed targets."),
                    ],
                    secondary: vec![
                        m("rmse", "RMSE", "secondary", Some(false), "Demoted because squaring amplifies outliers."),
                        m("r2", "Adjusted R²", "secondary", Some(true), "Demoted because outliers distort variance explained."),
                    ],
                    suppressed: vec![],
                    visuals: vec!["residual_qq_plot".into(), "error_percentiles".into()],
                    accuracy_paradox_warning: None,
                }
            } else {
                let mut primary = vec![
                    m("adj_r2", "Adjusted R²", "primary", Some(true), "Explained variance adjusted for predictor count."),
                    m("rmse", "RMSE", "primary", Some(false), "Root mean squared error in target units."),
                    m("mae", "MAE", "primary", Some(false), "Mean absolute error."),
                ];
                let mut suppressed = vec![];
                if !req.target_has_zeros {
                    primary.push(m("mape", "MAPE (%)", "primary", Some(false), "Percentage error (safe: no zeros in target)."));
                } else {
                    suppressed.push(m("mape", "MAPE", "suppressed", Some(false), "Hidden because target contains zeros."));
                }
                MetricSuite {
                    suite_key: "regression_normal".into(),
                    headline: "Standard Regression Suite".into(),
                    primary,
                    secondary: vec![],
                    suppressed,
                    visuals: vec!["predicted_vs_actual".into(), "residual_distribution".into()],
                    accuracy_paradox_warning: None,
                }
            }
        }
        "unsupervised" if t.contains("anomaly") => MetricSuite {
            suite_key: if req.has_ground_truth_labels { "anomaly_labeled" } else { "anomaly_unlabeled" }.into(),
            headline: "Anomaly Detection Suite".into(),
            primary: if req.has_ground_truth_labels {
                vec![
                    m("pr_auc", "PR-AUC", "primary", Some(true), "Standard metric for rare anomalies."),
                    m("f1_top_k", "F1 @ Top-K%", "primary", Some(true), "Detection F1 at expected contamination rate."),
                ]
            } else {
                vec![
                    m("score_separation", "Score Separation", "primary", Some(true), "Tail separation vs. normal cluster."),
                    m("score_stability", "Stability Index", "primary", Some(true), "Outlier rank stability across subsamples."),
                ]
            },
            secondary: vec![],
            suppressed: vec![m("accuracy", "Raw Accuracy", "suppressed", Some(true), "Never show raw Accuracy for anomaly detection.")],
            visuals: vec!["anomaly_score_distribution".into(), "top_anomalous_samples".into()],
            accuracy_paradox_warning: Some("Raw Accuracy is suppressed on anomaly detection tasks.".into()),
        },
        "unsupervised" if t.contains("dim") || t.contains("pca") || t.contains("umap") => MetricSuite {
            suite_key: "dim_reduction".into(),
            headline: "Dimensionality Reduction Suite".into(),
            primary: vec![
                m("explained_variance", "Explained Variance Ratio", "primary", Some(true), "Retained global variance."),
                m("trustworthiness", "Trustworthiness", "primary", Some(true), "Preserved local neighborhoods."),
                m("continuity", "Continuity", "primary", Some(true), "Absence of torn neighborhoods."),
                m("reconstruction_error", "Reconstruction Error", "primary", Some(false), "Inverse projection fidelity."),
            ],
            secondary: vec![],
            suppressed: vec![],
            visuals: vec!["scree_plot".into(), "embedding_2d_map".into()],
            accuracy_paradox_warning: None,
        },
        "unsupervised" => {
            let mut primary = vec![
                m("silhouette", "Silhouette Score", "primary", Some(true), "Cluster cohesion vs. separation (-1 to +1)."),
                m("davies_bouldin", "Davies-Bouldin Index", "primary", Some(false), "Lower indicates tighter, better-separated clusters."),
                m("calinski_harabasz", "Calinski-Harabasz Index", "primary", Some(true), "Between-cluster / within-cluster variance ratio."),
                m("noise_ratio", "Noise Ratio", "primary", Some(false), "Unclustered outlier percentage (HDBSCAN/DBSCAN)."),
            ];
            if req.has_ground_truth_labels {
                primary.push(m("ari", "ARI", "primary", Some(true), "Adjusted Rand Index against optional labels."));
                primary.push(m("nmi", "NMI", "primary", Some(true), "Normalized Mutual Information against optional labels."));
            }
            MetricSuite {
                suite_key: "clustering".into(),
                headline: "Unsupervised Clustering Suite".into(),
                primary,
                secondary: vec![],
                suppressed: vec![],
                visuals: vec!["umap_cluster_plot".into(), "cluster_size_bar".into()],
                accuracy_paradox_warning: None,
            }
        }
        "semi_supervised" => {
            let mut base = select_metrics(&MetricSelectionRequest {
                paradigm: "supervised".into(),
                ..req.clone()
            });
            base.suite_key = format!("semi_{}", base.suite_key);
            base.headline = format!("Semi-Supervised ({})", base.headline);
            base.primary.push(m("semi_lift", "Semi-Supervised Lift", "primary", Some(true), "Gain over labeled-only baseline."));
            base.primary.push(m("pseudo_retention", "Pseudo-Label Retention", "primary", Some(true), "Unlabeled pool accepted above threshold."));
            base.visuals.push("pseudo_label_confidence_curve".into());
            base
        }
        "self_supervised" => MetricSuite {
            suite_key: "self_supervised".into(),
            headline: "Self-Supervised Representation Suite".into(),
            primary: vec![
                m("linear_probe", "Linear-Probe F1 / Top-1", "primary", Some(true), "Frozen representation linear separability."),
                m("knn_acc", "kNN Retrieval Accuracy", "primary", Some(true), "Non-parametric embedding quality."),
                m("alignment_uniformity", "Alignment & Uniformity", "primary", Some(true), "Dimensional collapse detector."),
                m("pretext_loss", "Pretext Loss", "primary", Some(false), "Self-supervised objective loss."),
            ],
            secondary: vec![],
            suppressed: vec![],
            visuals: vec!["embedding_umap".into(), "singular_value_collapse_spectrum".into()],
            accuracy_paradox_warning: None,
        },
        _ => MetricSuite {
            suite_key: "reinforcement_learning".into(),
            headline: "Reinforcement Learning Policy Suite".into(),
            primary: vec![
                m("mean_return", "Mean Episodic Return (± Std)", "primary", Some(true), "Cumulative reward across unseen eval seeds."),
                m("success_rate", "Success / Goal Rate", "primary", Some(true), "Fraction of eval episodes solving the goal."),
                m("sample_efficiency", "Sample Efficiency", "primary", Some(true), "Return vs. environment steps."),
                m("policy_entropy", "Policy Entropy", "primary", None, "Exploration-to-exploitation balance."),
            ],
            secondary: vec![],
            suppressed: vec![],
            visuals: vec!["rolling_return_curve".into(), "action_distribution".into(), "rollout_replay_player".into()],
            accuracy_paradox_warning: None,
        },
    }
}

fn m(id: &str, label: &str, role: &str, higher: Option<bool>, reason: &str) -> MetricRecommendation {
    MetricRecommendation {
        id: id.into(),
        label: label.into(),
        role: role.into(),
        higher_is_better: higher,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hides_accuracy_on_imbalanced_binary() {
        let suite = select_metrics(&MetricSelectionRequest {
            paradigm: "supervised".into(),
            task: "binary_classification".into(),
            minority_class_pct: Some(3.2),
            num_classes: Some(2),
            heavy_outliers: false,
            target_has_zeros: false,
            has_ground_truth_labels: true,
        });
        assert_eq!(suite.suite_key, "binary_imbalanced");
        assert!(suite.suppressed.iter().any(|x| x.id == "accuracy"));
        assert!(suite.primary.iter().all(|x| x.id != "accuracy"));
        assert!(suite.accuracy_paradox_warning.is_some());
    }
}
