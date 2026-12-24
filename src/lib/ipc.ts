import { invoke } from "@tauri-apps/api/core";
import type {
  ActionPlan,
  CleaningDiffReport,
  DeviceAllocation,
  DeviceBenchmark,
  FirewallInspection,
  HardwareInventory,
  LiveTelemetrySnapshot,
  MetadataProfile,
  MetricSuite,
  ModelFormatInspection,
  TrainingRunRecord,
} from "./types";

export const isTauriRuntime = () =>
  typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

async function call<T>(cmd: string, args: Record<string, unknown>, fallback: () => T): Promise<T> {
  if (isTauriRuntime()) {
    return invoke<T>(cmd, args);
  }
  return fallback();
}

export async function getHardwareInventory(): Promise<HardwareInventory> {
  return call("get_hardware_inventory", {}, () => ({
    cpuBrand: "Preview Mode Host CPU (run inside Tauri for live DXGI)",
    physicalCores: 8,
    logicalThreads: 16,
    totalRamMb: 16384,
    availableRamMb: 11200,
    adapters: [
      {
        index: 0,
        name: "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
        vendor: "nvidia",
        vendorId: 0x10de,
        luid: "00000000-00010a2b",
        isIntegrated: false,
        dedicatedVramMb: 6144,
        sharedSystemMemMb: 8192,
        recommendedBackend: "pytorch_cuda13",
      },
      {
        index: 1,
        name: "AMD Radeon(TM) Graphics (iGPU)",
        vendor: "amd",
        vendorId: 0x1002,
        luid: "00000000-00010c4d",
        isIntegrated: true,
        dedicatedVramMb: 512,
        sharedSystemMemMb: 8192,
        recommendedBackend: "burn_wgpu",
      },
    ],
    recommendedProvisioningPack: "nvidia_cuda13",
    maxKernelSliceMs: 450,
  }));
}

export async function getLiveTelemetry(maxGpuTempC?: number): Promise<LiveTelemetrySnapshot> {
  return call("get_live_telemetry", { maxGpuTempC }, () => ({
    cpuUsagePct: 24 + Math.random() * 14,
    perCoreCpuPct: Array.from({ length: 16 }, () => 10 + Math.random() * 45),
    ramUsedMb: 5400 + Math.random() * 400,
    ramTotalMb: 16384,
    ramUsedPct: 33 + Math.random() * 3,
    processCount: 192,
    sleepPreventionActive: false,
    thermalDutyCyclePct: 100,
    tdrGuardMs: 450,
  }));
}

export async function setTrainingPowerMode(active: boolean): Promise<boolean> {
  return call("set_training_power_mode", { active }, () => true);
}

export async function detectInterruptedRuns(): Promise<TrainingRunRecord[]> {
  return call("detect_interrupted_runs", {}, () => []);
}

export async function inspectPrivacyPayload(
  profile: MetadataProfile,
  anonymizeColumns: boolean
): Promise<FirewallInspection> {
  return call("inspect_privacy_payload", { profile, anonymizeColumns }, () => {
    const cloned = structuredClone(profile);
    if (anonymizeColumns) {
      cloned.columnStats = cloned.columnStats.map((c, i) => ({
        ...c,
        name: `col_${String(i + 1).padStart(2, "0")}`,
      }));
      cloned.anonymized = true;
    }
    const json = JSON.stringify(cloned, null, 2);
    return {
      approved: json.length <= 32 * 1024,
      payloadBytes: json.length,
      maxBytes: 32 * 1024,
      anonymized: anonymizeColumns,
      violations: [],
      exactJsonPreview: json,
    };
  });
}

export async function generateOfflinePlan(
  profile: MetadataProfile,
  stage: "cleaning" | "feature_selection"
): Promise<ActionPlan> {
  return call("generate_offline_plan", { profile, stage }, () => ({
    schemaVersion: "1.0.0",
    stage,
    modelId: profile.modelId,
    source: "offline_heuristic",
    summary:
      stage === "cleaning"
        ? `Offline heuristic cleaning rules generated for ${profile.modelId} (zero raw data leaves your PC).`
        : `Offline feature/policy decisions generated for ${profile.modelId}.`,
    items:
      stage === "cleaning"
        ? [
            ...(profile.profileFamily === "tree_ensembles"
              ? [
                  {
                    id: "skip-scaling-trees",
                    action: "skip_scaling",
                    target: "*",
                    params: { reason: "monotonic_invariant" },
                    enabled: true,
                    priority: "recommended" as const,
                    explanation:
                      "Tree ensembles split on rank order rather than distance, so scaling numeric columns is unnecessary and makes thresholds less readable for students.",
                    origin: "heuristic" as const,
                  },
                ]
              : [
                  {
                    id: "scale-std",
                    action: "scale_standard",
                    target: "numeric_columns",
                    params: { method: "robust" },
                    enabled: true,
                    priority: "critical" as const,
                    explanation:
                      "Linear, distance, and neural models break down when features span wildly different numeric ranges.",
                    origin: "heuristic" as const,
                  },
                ]),
            ...profile.columnStats
              .filter((c) => c.leakageSuspected || (c.singleFeatureAuc ?? 0) > 0.98)
              .map((c) => ({
                id: `drop-leak-${c.name}`,
                action: "drop_column",
                target: c.name,
                params: { reason: "target_leakage" },
                enabled: true,
                priority: "critical" as const,
                explanation: `Column '${c.name}' has single-feature AUC > 0.98, strongly indicating target leakage that would break real-world generalization.`,
                origin: "heuristic" as const,
              })),
            ...profile.columnStats
              .filter((c) => c.missingPct > 0)
              .map((c) => ({
                id: `impute-${c.name}`,
                action: profile.profileFamily === "tree_ensembles" && Math.abs(c.missingTargetCorr ?? 0) > 0.05
                  ? "preserve_missing_indicator"
                  : "impute_missing",
                target: c.name,
                params: { strategy: "median", missingPct: c.missingPct },
                enabled: true,
                priority: c.missingPct > 15 ? ("critical" as const) : ("recommended" as const),
                explanation:
                  profile.profileFamily === "tree_ensembles" && Math.abs(c.missingTargetCorr ?? 0) > 0.05
                    ? `Missingness in '${c.name}' (${c.missingPct.toFixed(1)}%) correlates with the target — preserving a missing indicator captures this signal.`
                    : `Column '${c.name}' has ${c.missingPct.toFixed(1)}% missing entries. Median imputation resists outliers without discarding rows.`,
                origin: "heuristic" as const,
              })),
          ]
        : profile.columnStats.map((c) => ({
            id: `feat-${c.name}`,
            action: c.leakageSuspected || c.zeroVariance ? "drop_feature" : "keep_feature",
            target: c.name,
            params: { mutualInfo: c.mutualInfo, vif: c.vif },
            enabled: !(c.leakageSuspected || c.zeroVariance),
            priority: c.leakageSuspected || c.zeroVariance ? ("critical" as const) : ("recommended" as const),
            explanation: c.leakageSuspected
              ? `Dropped '${c.name}' to prevent target leakage.`
              : c.zeroVariance
                ? `Dropped '${c.name}' because it is constant (zero variance).`
                : `Kept '${c.name}' for informative signal (MI: ${c.mutualInfo ?? "n/a"}).`,
            origin: "heuristic" as const,
          })),
  }));
}

export async function previewCleaningDiff(
  profile: MetadataProfile,
  plan: ActionPlan
): Promise<CleaningDiffReport> {
  return call("preview_cleaning_diff", { profile, plan }, () => {
    const enabled = plan.items.filter((i) => i.enabled);
    const dropped = enabled.filter((i) => i.action === "drop_column" || i.action === "drop_feature").length;
    return {
      rowsBefore: profile.rowOrItemCount,
      rowsAfter: profile.rowOrItemCount,
      columnsBefore: profile.columnStats.length,
      columnsAfter: Math.max(0, profile.columnStats.length - dropped),
      appliedRules: enabled.length,
      skippedRules: plan.items.length - enabled.length,
      entries: enabled.map((item) => ({
        ruleId: item.id,
        action: item.action,
        target: item.target,
        before: item.action === "drop_column" ? "Present" : "Unprocessed",
        after: item.action === "drop_column" ? "Dropped from DAG" : `Applied (${item.action})`,
        rowsAffected: item.action === "skip_scaling" ? 0 : profile.rowOrItemCount,
      })),
    };
  });
}

export async function allocateFlShards(
  benchmarks: DeviceBenchmark[],
  totalClients: number
): Promise<DeviceAllocation[]> {
  return call("allocate_fl_shards", { benchmarks, totalClients }, () => {
    const sum = benchmarks.reduce((a, b) => a + b.samplesPerSec, 0) || 1;
    let used = 0;
    const allocs = benchmarks.map((b) => {
      const ratio = b.samplesPerSec / sum;
      const count = Math.floor(ratio * totalClients);
      used += count;
      return {
        workerId: b.workerId,
        deviceName: b.deviceName,
        backend: b.backend,
        throughputRatio: Number(ratio.toFixed(3)),
        assignedClients: count,
      };
    });
    if (allocs.length > 0) allocs[0].assignedClients += totalClients - used;
    return allocs;
  });
}

export async function selectMetricSuite(request: {
  paradigm: string;
  task: string;
  minorityClassPct: number | null;
  numClasses: number | null;
  heavyOutliers: boolean;
  targetHasZeros: boolean;
  hasGroundTruthLabels: boolean;
}): Promise<MetricSuite> {
  return call("select_metric_suite", { request }, () => {
    if (
      request.paradigm === "supervised" &&
      request.task.includes("binary") &&
      request.minorityClassPct !== null &&
      request.minorityClassPct < 15
    ) {
      return {
        suiteKey: "binary_imbalanced",
        headline: "Imbalanced Binary Classification Suite",
        primary: [
          { id: "pr_auc", label: "PR-AUC (Avg Precision)", role: "primary", higherIsBetter: true, reason: "Focuses on minority precision and recall without true-negative inflation." },
          { id: "mcc", label: "Matthews Correlation (MCC)", role: "primary", higherIsBetter: true, reason: "Balanced score across all four confusion matrix quadrants." },
          { id: "f1", label: "F1-Score", role: "primary", higherIsBetter: true, reason: "Harmonic mean of precision and recall." },
          { id: "recall_at_precision", label: "Recall @ 90% Precision", role: "primary", higherIsBetter: true, reason: "Rare positive recall at controlled false-alarm budget." },
        ],
        secondary: [{ id: "roc_auc", label: "ROC-AUC", role: "secondary", higherIsBetter: true, reason: "Ranking quality." }],
        suppressed: [
          {
            id: "accuracy",
            label: "Raw Accuracy",
            role: "suppressed",
            higherIsBetter: true,
            reason: `Hidden because minority class is ${request.minorityClassPct.toFixed(1)}% (<15%). Predicting only the majority yields ${(100 - request.minorityClassPct).toFixed(1)}% accuracy with zero real skill (Accuracy Paradox).`,
          },
        ],
        visuals: ["pr_curve", "normalized_confusion_matrix", "threshold_slider"],
        accuracyParadoxWarning: `Minority class is ${request.minorityClassPct.toFixed(1)}%. Raw Accuracy is hidden from hero cards.`,
      };
    }
    if (request.paradigm === "unsupervised") {
      return {
        suiteKey: "clustering",
        headline: "Unsupervised Clustering Suite",
        primary: [
          { id: "silhouette", label: "Silhouette Score", role: "primary", higherIsBetter: true, reason: "Cluster cohesion vs. separation (-1 to +1)." },
          { id: "davies_bouldin", label: "Davies-Bouldin Index", role: "primary", higherIsBetter: false, reason: "Lower indicates tighter, well-separated clusters." },
          { id: "calinski_harabasz", label: "Calinski-Harabasz", role: "primary", higherIsBetter: true, reason: "Between-cluster to within-cluster dispersion." },
          { id: "noise_ratio", label: "Noise Ratio", role: "primary", higherIsBetter: false, reason: "Fraction of unclustered outlier points." },
        ],
        secondary: [],
        suppressed: [],
        visuals: ["umap_cluster_plot", "cluster_size_bar"],
        accuracyParadoxWarning: null,
      };
    }
    if (request.paradigm === "self_supervised") {
      return {
        suiteKey: "self_supervised",
        headline: "Self-Supervised Representation Suite",
        primary: [
          { id: "linear_probe", label: "Linear-Probe F1 / Top-1", role: "primary", higherIsBetter: true, reason: "Downstream frozen-feature separability." },
          { id: "knn_acc", label: "kNN Retrieval Accuracy", role: "primary", higherIsBetter: true, reason: "Non-parametric embedding quality." },
          { id: "alignment_uniformity", label: "Alignment & Uniformity", role: "primary", higherIsBetter: true, reason: "Detects dimensional collapse." },
          { id: "pretext_loss", label: "Pretext Loss", role: "primary", higherIsBetter: false, reason: "Masked/contrastive objective loss." },
        ],
        secondary: [],
        suppressed: [],
        visuals: ["embedding_umap", "singular_value_collapse_spectrum"],
        accuracyParadoxWarning: null,
      };
    }
    if (request.paradigm === "reinforcement_learning") {
      return {
        suiteKey: "reinforcement_learning",
        headline: "Reinforcement Learning Policy Suite",
        primary: [
          { id: "mean_return", label: "Mean Episodic Return (± Std)", role: "primary", higherIsBetter: true, reason: "Expected reward across unseen eval seeds." },
          { id: "success_rate", label: "Success / Goal Rate", role: "primary", higherIsBetter: true, reason: "Episodes completing the task objective." },
          { id: "sample_efficiency", label: "Sample Efficiency", role: "primary", higherIsBetter: true, reason: "Return per 1k environment steps." },
          { id: "policy_entropy", label: "Policy Entropy", role: "primary", higherIsBetter: null, reason: "Exploration-exploitation balance." },
        ],
        secondary: [],
        suppressed: [],
        visuals: ["rolling_return_curve", "action_distribution", "rollout_replay_player"],
        accuracyParadoxWarning: null,
      };
    }
    return {
      suiteKey: "binary_balanced",
      headline: "Balanced Supervised Evaluation Suite",
      primary: [
        { id: "f1", label: "F1-Score", role: "primary", higherIsBetter: true, reason: "Balanced precision and recall." },
        { id: "roc_auc", label: "ROC-AUC", role: "primary", higherIsBetter: true, reason: "Threshold-independent separability." },
        { id: "accuracy", label: "Accuracy", role: "primary", higherIsBetter: true, reason: "Reliable on balanced class distributions." },
        { id: "log_loss", label: "Log-Loss", role: "primary", higherIsBetter: false, reason: "Probability calibration quality." },
      ],
      secondary: [],
      suppressed: [],
      visuals: ["confusion_matrix", "roc_curve", "calibration_plot"],
      accuracyParadoxWarning: null,
    };
  });
}

export async function inspectArenaModel(path: string): Promise<ModelFormatInspection> {
  return call("inspect_arena_model", { path }, () => {
    const fileName = path.split(/[/\\]/).pop() ?? path;
    const ext = (fileName.split(".").pop() ?? "").toLowerCase();
    const isPickle = ext === "pkl" || ext === "joblib";
    const isWeights = ext === "pt" || ext === "pth" || ext === "safetensors";
    return {
      fileName,
      extension: ext,
      runtime: isPickle
        ? "Sandboxed Pickle Runner (Windows Job Object)"
        : isWeights
          ? "PyTorch 2.16.0 / safetensors (weights_only=True)"
          : "Windows ML 2.6.93 / ONNX Runtime 1.30.1 Plugin EPs",
      executionProviders: isPickle ? ["Isolated-CPU"] : ["TensorRT-RTX", "ROCm", "OpenVINO", "WebGPU", "CPU"],
      requiresArchitectureWizard: isWeights,
      requiresSecurityAudit: isPickle,
      requiresJobObjectSandbox: isPickle,
      weightsOnlyEnforced: isWeights,
      securityNote: isPickle
        ? "WARNING: Static fickling + picklescan audit required before isolated Windows Job Object execution (zero network, read-only FS, RAM/CPU/timeout caps)."
        : isWeights
          ? "Mandatory weights_only=True enforced. Configure architecture preset or supply config.json."
          : "Declarative safe model graph ready for WinML 2.6.93 Plugin EP inference.",
    };
  });
}
