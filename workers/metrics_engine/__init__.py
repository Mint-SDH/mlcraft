"""Smart Model-Specific Metric Selector Engine (Python worker implementation).
Mirrors the Rust `metric_selector` contract so Part 1 Step 7 and Part 2 Arena
NEVER blindly default to raw Accuracy on imbalanced or anomaly tasks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional


@dataclass
class MetricRecommendation:
    id: str
    label: str
    role: str  # "primary" | "secondary" | "suppressed"
    higherIsBetter: Optional[bool]
    reason: str


@dataclass
class MetricSuite:
    suiteKey: str
    headline: str
    primary: list[MetricRecommendation]
    secondary: list[MetricRecommendation]
    suppressed: list[MetricRecommendation]
    visuals: list[str]
    accuracyParadoxWarning: Optional[str] = None


def select_metric_suite(
    paradigm: str,
    task: str,
    minority_class_pct: Optional[float] = None,
    num_classes: Optional[int] = None,
    heavy_outliers: bool = False,
    target_has_zeros: bool = False,
    has_ground_truth_labels: bool = False,
) -> MetricSuite:
    """Deterministically select scientifically optimal metrics and plots."""
    p = paradigm.lower()
    t = task.lower()

    if p == "supervised":
        if "binary" in t:
            if minority_class_pct is not None and minority_class_pct < 15.0:
                return MetricSuite(
                    suiteKey="binary_imbalanced",
                    headline="Imbalanced Binary Classification Suite",
                    primary=[
                        MetricRecommendation("pr_auc", "PR-AUC (Avg Precision)", "primary", True, "Focuses on minority-class precision and recall without being inflated by true negatives."),
                        MetricRecommendation("mcc", "Matthews Correlation (MCC)", "primary", True, "Balanced correlation coefficient across all four confusion matrix quadrants."),
                        MetricRecommendation("f1", "F1-Score", "primary", True, "Harmonic mean of precision and recall on the positive minority class."),
                        MetricRecommendation("recall_at_precision", "Recall @ Fixed Precision", "primary", True, "Measures how many rare positive cases are caught at an acceptable false-alarm rate."),
                    ],
                    secondary=[
                        MetricRecommendation("roc_auc", "ROC-AUC", "secondary", True, "Threshold-independent ranking quality."),
                    ],
                    suppressed=[
                        MetricRecommendation("accuracy", "Raw Accuracy", "suppressed", True, f"Hidden because minority class is {minority_class_pct:.1f}% (<15%). Predicting only the majority class achieves {100.0 - minority_class_pct:.1f}% accuracy with zero real skill (Accuracy Paradox)."),
                    ],
                    visuals=["pr_curve", "normalized_confusion_matrix", "threshold_slider"],
                    accuracyParadoxWarning=f"Minority class is {minority_class_pct:.1f}%. Raw Accuracy is suppressed to prevent misleading scores.",
                )
            return MetricSuite(
                suiteKey="binary_balanced",
                headline="Balanced Binary Classification Suite",
                primary=[
                    MetricRecommendation("f1", "F1-Score", "primary", True, "Balances false positives and false negatives."),
                    MetricRecommendation("roc_auc", "ROC-AUC", "primary", True, "Measures class separability across all thresholds."),
                    MetricRecommendation("accuracy", "Accuracy", "primary", True, "Reliable because classes are reasonably balanced."),
                    MetricRecommendation("log_loss", "Log-Loss", "primary", False, "Evaluates predicted probability calibration."),
                ],
                secondary=[MetricRecommendation("mcc", "MCC", "secondary", True, "Robust overall correlation score.")],
                suppressed=[],
                visuals=["confusion_matrix", "roc_curve", "calibration_plot"],
            )

        if "multiclass" in t or "multi_class" in t:
            primary = [
                MetricRecommendation("macro_f1", "Macro-F1", "primary", True, "Treats every class equally regardless of frequency."),
                MetricRecommendation("weighted_f1", "Weighted-F1", "primary", True, "Reflects overall performance weighted by class support."),
                MetricRecommendation("balanced_accuracy", "Balanced Accuracy", "primary", True, "Average recall across all classes."),
                MetricRecommendation("cross_entropy", "Cross-Entropy", "primary", False, "Proper scoring rule for multi-class probability quality."),
            ]
            if (num_classes or 0) > 10:
                primary.append(MetricRecommendation("top_k_accuracy", "Top-5 Accuracy", "primary", True, "Useful when distinguishing among >10 fine-grained classes."))
            return MetricSuite(
                suiteKey="multiclass",
                headline="Multi-Class Classification Suite",
                primary=primary,
                secondary=[],
                suppressed=[],
                visuals=["per_class_confusion_heatmap", "per_class_pr_breakdown"],
            )

        if "regress" in t:
            if heavy_outliers:
                return MetricSuite(
                    suiteKey="regression_robust",
                    headline="Robust Regression Suite (Outlier / Skewed Target)",
                    primary=[
                        MetricRecommendation("mae", "MAE", "primary", False, "Linearly weights errors so extreme outliers do not dominate."),
                        MetricRecommendation("huber", "Huber Loss", "primary", False, "Combines quadratic smoothness near zero with outlier robustness."),
                        MetricRecommendation("medae", "Median Absolute Error", "primary", False, "Captures typical prediction error unaffected by extreme tails."),
                        MetricRecommendation("rmsle", "RMSLE", "primary", False, "Focuses on relative/percentage error on skewed positive targets."),
                    ],
                    secondary=[
                        MetricRecommendation("rmse", "RMSE", "secondary", False, "Demoted because squared errors amplify extreme outliers."),
                        MetricRecommendation("r2", "Adjusted R²", "secondary", True, "Demoted because heavy outliers severely distort variance explained."),
                    ],
                    suppressed=[],
                    visuals=["residual_qq_plot", "error_percentiles"],
                )
            primary = [
                MetricRecommendation("adj_r2", "Adjusted R²", "primary", True, "Explained variance adjusted for number of predictors."),
                MetricRecommendation("rmse", "RMSE", "primary", False, "Root mean squared error in original target units."),
                MetricRecommendation("mae", "MAE", "primary", False, "Average absolute deviation from ground truth."),
            ]
            if not target_has_zeros:
                primary.append(MetricRecommendation("mape", "MAPE (%)", "primary", False, "Interpretable percentage error (safe because target contains no zeros)."))
            return MetricSuite(
                suiteKey="regression_normal",
                headline="Standard Regression Suite",
                primary=primary,
                secondary=[],
                suppressed=[] if not target_has_zeros else [
                    MetricRecommendation("mape", "MAPE", "suppressed", False, "Hidden because target contains zeros, which cause division-by-zero blow-ups."),
                ],
                visuals=["predicted_vs_actual", "residual_distribution"],
            )

    if p == "unsupervised":
        if "anomaly" in t:
            if has_ground_truth_labels:
                return MetricSuite(
                    suiteKey="anomaly_labeled",
                    headline="Anomaly Detection Suite (Labeled Eval Set)",
                    primary=[
                        MetricRecommendation("pr_auc", "PR-AUC", "primary", True, "Standard metric for rare anomaly detection."),
                        MetricRecommendation("f1_top_k", "F1 @ Top-K%", "primary", True, "F1 score at the expected anomaly contamination rate."),
                    ],
                    secondary=[],
                    suppressed=[MetricRecommendation("accuracy", "Raw Accuracy", "suppressed", True, "Never meaningful for anomaly detection because normal points dominate.")],
                    visuals=["anomaly_score_distribution", "top_anomalous_samples"],
                    accuracyParadoxWarning="Raw Accuracy is never displayed for anomaly detection.",
                )
            return MetricSuite(
                suiteKey="anomaly_unlabeled",
                headline="Unsupervised Anomaly Detection Suite",
                primary=[
                    MetricRecommendation("score_separation", "Score Separation", "primary", True, "Measures margin between tail anomalies and dense normal points."),
                    MetricRecommendation("score_stability", "Stability Index", "primary", True, "Consistency of flagged outliers across subsamples."),
                ],
                secondary=[],
                suppressed=[MetricRecommendation("accuracy", "Raw Accuracy", "suppressed", True, "Unavailable and misleading without labeled anomalies.")],
                visuals=["anomaly_score_distribution", "top_anomalous_samples"],
            )
        if "dim" in t or "pca" in t or "umap" in t:
            return MetricSuite(
                suiteKey="dim_reduction",
                headline="Dimensionality Reduction Suite",
                primary=[
                    MetricRecommendation("explained_variance", "Explained Variance Ratio", "primary", True, "Fraction of original variance preserved."),
                    MetricRecommendation("trustworthiness", "Trustworthiness", "primary", True, "Preservation of true local neighborhoods."),
                    MetricRecommendation("continuity", "Continuity", "primary", True, "Absence of false neighbors introduced by projection."),
                    MetricRecommendation("reconstruction_error", "Reconstruction Error", "primary", False, "Information loss when inverting back to original space."),
                ],
                secondary=[],
                suppressed=[],
                visuals=["scree_plot", "embedding_2d_map"],
            )
        primary = [
            MetricRecommendation("silhouette", "Silhouette Score", "primary", True, "Cohesion vs. separation between clusters (-1 to +1)."),
            MetricRecommendation("davies_bouldin", "Davies-Bouldin Index", "primary", False, "Average similarity ratio of each cluster with its most similar neighbor."),
            MetricRecommendation("calinski_harabasz", "Calinski-Harabasz Index", "primary", True, "Ratio of between-cluster to within-cluster dispersion."),
            MetricRecommendation("noise_ratio", "Noise Ratio", "primary", False, "Fraction of unclustered outlier points (key for HDBSCAN/DBSCAN)."),
        ]
        if has_ground_truth_labels:
            primary.extend([
                MetricRecommendation("ari", "Adjusted Rand Index (ARI)", "primary", True, "Chance-adjusted agreement with optional ground-truth labels."),
                MetricRecommendation("nmi", "Normalized Mutual Info (NMI)", "primary", True, "Information-theoretic agreement with optional labels."),
            ])
        return MetricSuite(
            suiteKey="clustering",
            headline="Unsupervised Clustering Suite",
            primary=primary,
            secondary=[],
            suppressed=[],
            visuals=["umap_cluster_plot", "cluster_size_bar"],
        )

    if p == "semi_supervised":
        base = select_metric_suite("supervised", t, minority_class_pct, num_classes, heavy_outliers, target_has_zeros)
        extra = [
            MetricRecommendation("semi_supervised_lift", "Semi-Supervised Lift", "primary", True, "Gain achieved over training strictly on the labeled subset."),
            MetricRecommendation("pseudo_label_retention", "Pseudo-Label Retention", "primary", True, "Fraction of unlabeled pool accepted above confidence threshold."),
        ]
        return MetricSuite(
            suiteKey=f"semi_{base.suiteKey}",
            headline=f"Semi-Supervised ({base.headline})",
            primary=base.primary + extra,
            secondary=base.secondary,
            suppressed=base.suppressed,
            visuals=base.visuals + ["pseudo_label_confidence_curve"],
            accuracyParadoxWarning=base.accuracyParadoxWarning,
        )

    if p == "self_supervised":
        return MetricSuite(
            suiteKey="self_supervised",
            headline="Self-Supervised Representation Suite",
            primary=[
                MetricRecommendation("linear_probe_f1", "Linear-Probe F1 / Top-1", "primary", True, "Downstream quality of frozen representations."),
                MetricRecommendation("knn_accuracy", "kNN Retrieval Accuracy", "primary", True, "Non-parametric neighborhood quality in embedding space."),
                MetricRecommendation("alignment_uniformity", "Alignment & Uniformity", "primary", True, "Detects dimensional collapse across representations."),
                MetricRecommendation("pretext_loss", "Pretext Loss", "primary", False, "Contrastive or masked reconstruction objective loss."),
            ],
            secondary=[],
            suppressed=[],
            visuals=["embedding_umap", "singular_value_collapse_spectrum"],
        )

    # Reinforcement Learning
    return MetricSuite(
        suiteKey="reinforcement_learning",
        headline="Reinforcement Learning Policy Suite",
        primary=[
            MetricRecommendation("mean_episodic_return", "Mean Episodic Return (± Std)", "primary", True, "Expected cumulative reward across unseen evaluation seeds."),
            MetricRecommendation("success_rate", "Success / Goal Rate", "primary", True, "Percentage of eval episodes reaching the goal state."),
            MetricRecommendation("sample_efficiency", "Sample Efficiency", "primary", True, "Return achieved per thousand environment steps."),
            MetricRecommendation("policy_entropy", "Policy Entropy", "primary", None, "Tracks exploration-to-exploitation balance over training."),
        ],
        secondary=[],
        suppressed=[],
        visuals=["rolling_return_curve", "action_distribution", "rollout_replay_player"],
    )


def metric_suite_to_dict(suite: MetricSuite) -> dict[str, Any]:
    return asdict(suite)
