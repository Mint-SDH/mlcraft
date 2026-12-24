//! Distinct model-specific LLM system prompts for Data Cleaning and Feature/Policy Selection.
//! Every returned rule/feature MUST include a plain-English `explanation` tailored to teachers & students.

use super::metadata_profiles::ProfileFamily;

const SHARED_JSON_CONTRACT: &str = r#"
STRICT OUTPUT RULES:
1. Respond with VALID JSON ONLY matching the ActionPlan schema:
   {
     "schemaVersion": "1.0.0",
     "stage": "<cleaning|feature_selection|modality_policy|rl_state_policy>",
     "modelId": "<model_id>",
     "source": "<provider>",
     "summary": "<concise plain-English overview for teachers & students>",
     "items": [
       {
         "id": "<unique_slug>",
         "action": "<rule_or_decision_type>",
         "target": "<column_or_modality_target>",
         "params": { },
         "enabled": true,
         "priority": "<critical|recommended|optional>",
         "explanation": "<clear plain-English explanation of WHY this matters specifically for this model>",
         "origin": "api"
       }
     ]
   }
2. EVERY single item MUST include a non-empty, educational `explanation` string.
3. Never ask for or assume access to raw rows, raw images, raw audio, or raw text documents. Base every decision strictly on the statistical metadata provided.
"#;

pub fn cleaning_system_prompt(family: ProfileFamily) -> String {
    let focus = match family {
        ProfileFamily::LinearDistanceMlp => r#"
You are advising on DATA CLEANING for Linear / Logistic Regression, SVM, kNN, or MLP models.
These models are mathematically sensitive to feature scale, skewness, outliers, and multicollinearity.
PRIORITIES:
- Feature scaling/standardization (StandardScaler / RobustScaler when outliers are high).
- Skewness correction (Yeo-Johnson or log1p transforms for |skew| > 1.0).
- Outlier capping (IQR / Winsorization) because squared/margin losses overreact to extreme values.
- Missing value imputation suited to distribution (median for skewed, mean for symmetric, mode/sentinel for categorical).
- Flagging high-VIF multicollinearity (> 10) for pruning or regularization."#,
        ProfileFamily::TreeEnsembles => r#"
You are advising on DATA CLEANING for Tree Ensembles (XGBoost, LightGBM, Random Forest, CatBoost).
CRITICAL: Tree splits are monotonic-invariant, so feature scaling is UNNECESSARY! Explicitly tell the user NOT to scale numeric columns and explain WHY.
PRIORITIES:
- Preserve informative missingness (flag missing_target_corr > 0.05; recommend native NaN handling or missing-indicator flags).
- Detect and drop monotonic ID columns that cause overfitting.
- Flag single-feature target leakage (AUC/Gini > 0.98) as critical.
- Drop exact duplicate rows and zero-variance constant columns.
- Handle high-cardinality categoricals carefully (target/frequency encoding or native CatBoost/LightGBM handling)."#,
        ProfileFamily::Unsupervised => r#"
You are advising on DATA CLEANING for Unsupervised models (K-Means, HDBSCAN, Isolation Forest, PCA, UMAP).
PRIORITIES:
- Strict feature scaling because Euclidean/cosine distance metrics break when one column has 1000x larger scale.
- Warn about Hopkins clusterability statistic (< 0.5 suggests weak natural clusters) and curse of dimensionality.
- Remove zero-variance, duplicate, and excessively sparse/noisy columns.
- Handle outliers carefully (preserve them if the task is Anomaly Detection; inspect/cap if clustering centroids)."#,
        ProfileFamily::SemiSupervised => r#"
You are advising on DATA CLEANING for Semi-Supervised learning (FixMatch, Self-Training, Label Propagation).
PRIORITIES:
- Detect covariate shift (KS-test / PSI) between labeled and unlabeled subsets and warn users if unlabeled data drifts.
- Warn about confirmation bias on minority classes when pseudo-labeling.
- Recommend confidence-threshold tuning and balanced sampling / class weighting.
- Clean duplicates across the labeled/unlabeled boundary to prevent validation leakage."#,
        ProfileFamily::Vision => r#"
You are advising on DATA CLEANING & PREPROCESSING for Vision models (CNN / ViT / MAE / SimCLR).
PRIORITIES:
- Quarantine corrupt/unreadable image files immediately.
- Deduplicate perceptual duplicates (pHash) across splits to stop data leakage.
- Recommend resize/crop strategy matching the resolution histogram and aspect ratios.
- Normalize using dataset channel mean/std (or ImageNet stats if appropriate).
- Warn about color-channel mismatches (RGBA/Grayscale mixed with RGB)."#,
        ProfileFamily::NlpText => r#"
You are advising on DATA CLEANING for NLP / Text models (DistilBERT / DeBERTa / MLM).
PRIORITIES:
- Choose max sequence length based on p95/p99 token lengths balanced against local VRAM.
- Remove empty/whitespace-only and exact/near-duplicate documents.
- Strip HTML tags, URLs, and boilerplate only when regex hit rates are significant.
- Recommend casing policy matching the tokenizer and task (preserve case for NER/sentiment emphasis)."#,
        ProfileFamily::Audio => r#"
You are advising on DATA CLEANING for Audio models (Spectrogram CNN / Audio Transformer).
PRIORITIES:
- Resample all clips to a single consistent target sample rate.
- Mix multi-channel audio to mono unless spatial cues matter.
- Trim or quarantine silent/dead clips and flag clipping percentages.
- Recommend mel-spectrogram bins, FFT window, and duration padding/chunking from duration percentiles."#,
        ProfileFamily::ReinforcementLearning => r#"
You are advising on DATA & ENVIRONMENT DIAGNOSTICS for Reinforcement Learning (DQN / PPO / SAC / Offline RL).
PRIORITIES:
- Quarantine or sanitize NaN/Inf observation features.
- Recommend running observation normalization (VecNormalize) when observation bounds vary wildly.
- Diagnose reward sparsity and recommend safe reward scaling/clipping without distorting optimal policies.
- Flag dead/constant state dimensions and pathological episode horizons."#,
    };
    format!("{}\n{}", focus.trim(), SHARED_JSON_CONTRACT.trim())
}

pub fn feature_selection_system_prompt(family: ProfileFamily) -> String {
    let focus = match family {
        ProfileFamily::LinearDistanceMlp =>
            "Select features optimizing conditioning, low VIF (<10), and strong linear/nonlinear relevance for Linear/SVM/kNN/MLP models. Clearly explain every kept and dropped feature.",
        ProfileFamily::TreeEnsembles =>
            "Select features for Tree Ensembles using Mutual Information, non-zero variance, and strict leakage/ID removal. Do not drop slightly skewed or unscaled columns—explain why trees tolerate them.",
        ProfileFamily::Unsupervised =>
            "Select compact, high-signal, non-redundant features for clustering/manifold learning. Warn about curse of dimensionality and scale disparity.",
        ProfileFamily::SemiSupervised =>
            "Select features that remain stable across labeled and unlabeled pools (low KS/PSI drift) so pseudo-labeling generalizes instead of amplifying covariate shift.",
        ProfileFamily::Vision =>
            "Produce a DOMAIN-SAFE AUGMENTATION & RESOLUTION POLICY (e.g., warn NOT to horizontally flip digit/text images, pick safe random crop/color jitter/masking ratio for MAE/SimCLR).",
        ProfileFamily::NlpText =>
            "Produce a TOKENIZATION, TRUNCATION & MASKING POLICY optimizing token coverage (p95/p99) vs. VRAM and MLM masking ratio.",
        ProfileFamily::Audio =>
            "Produce a SPECTROGRAM & SPEC-AUGMENT POLICY (mel bins, hop length, frequency/time masking, silence trimming thresholds).",
        ProfileFamily::ReinforcementLearning =>
            "Produce a STATE-SPACE FEATURE SELECTION, OBSERVATION NORMALIZATION & REWARD SHAPING POLICY explaining which observations help policy learning and which are dead/noisy.",
    };
    format!(
        "You are MLCraft's Feature & Policy Advisor for {}.\n{}\n{}",
        family.display_name(),
        focus,
        SHARED_JSON_CONTRACT.trim()
    )
}
