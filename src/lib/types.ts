export type Paradigm =
  | "supervised"
  | "unsupervised"
  | "semi_supervised"
  | "self_supervised"
  | "reinforcement_learning";

export type Modality = "tabular" | "vision" | "text" | "audio" | "rl_environment";

export type ProfileFamily =
  | "linear_distance_mlp"
  | "tree_ensembles"
  | "unsupervised"
  | "semi_supervised"
  | "vision"
  | "nlp_text"
  | "audio"
  | "reinforcement_learning";

export interface ModelSpec {
  id: string;
  name: string;
  paradigm: Paradigm;
  task: string;
  modality: Modality;
  profileFamily: ProfileFamily;
  description: string;
  estimatedTimeProfile: string;
  preferredHardware: string;
}

export interface GpuAdapterInfo {
  index: number;
  name: string;
  vendor: string;
  vendorId: number;
  luid: string;
  isIntegrated: boolean;
  dedicatedVramMb: number;
  sharedSystemMemMb: number;
  recommendedBackend: string;
}

export interface HardwareInventory {
  cpuBrand: string;
  physicalCores: number;
  logicalThreads: number;
  totalRamMb: number;
  availableRamMb: number;
  adapters: GpuAdapterInfo[];
  recommendedProvisioningPack: string;
  maxKernelSliceMs: number;
}

export interface LiveTelemetrySnapshot {
  cpuUsagePct: number;
  perCoreCpuPct: number[];
  ramUsedMb: number;
  ramTotalMb: number;
  ramUsedPct: number;
  processCount: number;
  sleepPreventionActive: boolean;
  thermalDutyCyclePct: number;
  tdrGuardMs: number;
}

export interface ColumnMetadata {
  name: string;
  dtype: string;
  missingPct: number;
  cardinality?: number;
  zeroVariance?: boolean;
  skewness?: number | null;
  iqrOutlierPct?: number | null;
  min?: number | null;
  max?: number | null;
  mean?: number | null;
  std?: number | null;
  vif?: number | null;
  mutualInfo?: number | null;
  singleFeatureAuc?: number | null;
  missingTargetCorr?: number | null;
  ksShift?: number | null;
  monotonicIdSuspected?: boolean;
  leakageSuspected?: boolean;
}

export interface MetadataProfile {
  schemaVersion: string;
  profileFamily: ProfileFamily;
  paradigm: Paradigm;
  task: string;
  modality: Modality;
  modelId: string;
  anonymized: boolean;
  rowOrItemCount: number;
  summaryStats: Record<string, unknown>;
  columnStats: ColumnMetadata[];
  targetInfo: {
    column: string;
    kind: "binary" | "multiclass" | "continuous" | "none";
    classRatios: Record<string, number>;
    minorityClassPct: number | null;
    skewness: number | null;
    hasZeros: boolean;
    outlierRatio: number | null;
  } | null;
  warnings: string[];
}

export interface FirewallInspection {
  approved: boolean;
  payloadBytes: number;
  maxBytes: number;
  anonymized: boolean;
  violations: string[];
  exactJsonPreview: string;
}

export interface ActionItem {
  id: string;
  action: string;
  target: string;
  params: Record<string, unknown>;
  enabled: boolean;
  priority: "critical" | "recommended" | "optional";
  explanation: string;
  origin: "api" | "heuristic" | "user";
}

export interface ActionPlan {
  schemaVersion: string;
  stage: "cleaning" | "feature_selection" | "modality_policy" | "rl_state_policy";
  modelId: string;
  source: string;
  summary: string;
  items: ActionItem[];
}

export interface CleaningDiffReport {
  rowsBefore: number;
  rowsAfter: number;
  columnsBefore: number;
  columnsAfter: number;
  appliedRules: number;
  skippedRules: number;
  entries: Array<{
    ruleId: string;
    action: string;
    target: string;
    before: string;
    after: string;
    rowsAffected: number;
  }>;
}

export interface DeviceBenchmark {
  workerId: string;
  deviceName: string;
  backend: string;
  samplesPerSec: number;
}

export interface DeviceAllocation {
  workerId: string;
  deviceName: string;
  backend: string;
  throughputRatio: number;
  assignedClients: number;
}

export interface MetricRecommendation {
  id: string;
  label: string;
  role: "primary" | "secondary" | "suppressed";
  higherIsBetter: boolean | null;
  reason: string;
}

export interface MetricSuite {
  suiteKey: string;
  headline: string;
  primary: MetricRecommendation[];
  secondary: MetricRecommendation[];
  suppressed: MetricRecommendation[];
  visuals: string[];
  accuracyParadoxWarning: string | null;
}

export interface ModelFormatInspection {
  fileName: string;
  extension: string;
  runtime: string;
  executionProviders: string[];
  requiresArchitectureWizard: boolean;
  requiresSecurityAudit: boolean;
  requiresJobObjectSandbox: boolean;
  weightsOnlyEnforced: boolean;
  securityNote: string;
}

export interface TrainingRunRecord {
  runId: string;
  displayName: string;
  paradigm: string;
  task: string;
  modality: string;
  modelId: string;
  status: string;
  globalStep: number;
  flRound: number;
  cumulativeElapsedSecs: number;
  latestCheckpointPath: string | null;
  updatedAtUtc: string;
}

export interface ArenaSlot {
  slotLabel: "A" | "B" | "C";
  modelPath: string | null;
  displayName: string | null;
  inspection: ModelFormatInspection | null;
  schemaMapped: boolean;
  latencyP50Ms?: number;
  latencyP95Ms?: number;
  throughputSps?: number;
  sizeMb?: number;
  metrics?: Record<string, number>;
}
