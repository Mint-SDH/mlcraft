import { create } from "zustand";
import { MODEL_CATALOG } from "./catalog";
import type {
  ActionPlan,
  ArenaSlot,
  CleaningDiffReport,
  HardwareInventory,
  MetadataProfile,
  ModelSpec,
  Paradigm,
} from "./types";

export type AppRoute = "studio" | "arena" | "telemetry" | "provisioning" | "settings";
export type StudioStep = 1 | 2 | 3 | 4 | 5 | 6 | 7;
export type SaturationTier = "balanced" | "aggressive" | "max_turbo";
export type FlAlgorithm = "fedavg" | "fedprox" | "fedasync";

export function createSampleProfile(model: ModelSpec): MetadataProfile {
  const isImbalanced = model.task === "binary_classification";
  return {
    schemaVersion: "1.0.0",
    profileFamily: model.profileFamily,
    paradigm: model.paradigm,
    task: model.task,
    modality: model.modality,
    modelId: model.id,
    anonymized: false,
    rowOrItemCount: 1_240_500,
    summaryStats: {
      polarsEngine: "polars_0.55.2_streaming",
      oocSpillThreshold: 0.8,
      jemallocOocPurge: true,
      datasetSizeGb: 2.4,
    },
    columnStats: [
      { name: "student_row_id", dtype: "Int64", missingPct: 0, cardinality: 1240500, zeroVariance: false, monotonicIdSuspected: true, leakageSuspected: false, mutualInfo: 0.01 },
      { name: "attendance_rate", dtype: "Float64", missingPct: 6.4, cardinality: 420, zeroVariance: false, skewness: -1.42, iqrOutlierPct: 3.1, missingTargetCorr: 0.14, vif: 2.1, mutualInfo: 0.44, singleFeatureAuc: 0.78 },
      { name: "exam_score_avg", dtype: "Float64", missingPct: 1.8, cardinality: 890, zeroVariance: false, skewness: 0.25, iqrOutlierPct: 1.2, missingTargetCorr: 0.02, vif: 4.8, mutualInfo: 0.59, singleFeatureAuc: 0.86 },
      { name: "final_outcome_flag", dtype: "Int8", missingPct: 0, cardinality: 2, zeroVariance: false, leakageSuspected: true, singleFeatureAuc: 0.996, mutualInfo: 0.98 },
      { name: "campus_code", dtype: "Utf8", missingPct: 0, cardinality: 1, zeroVariance: true, mutualInfo: 0.0 },
    ],
    targetInfo:
      model.paradigm === "unsupervised" || model.paradigm === "reinforcement_learning"
        ? null
        : {
            column: "target_pass_rare",
            kind: isImbalanced ? "binary" : "multiclass",
            classRatios: isImbalanced ? { "0": 0.922, "1": 0.078 } : { "0": 0.34, "1": 0.33, "2": 0.33 },
            minorityClassPct: isImbalanced ? 7.8 : 33.0,
            skewness: null,
            hasZeros: false,
            outlierRatio: null,
          },
    warnings: isImbalanced
      ? ["Minority class is 7.8% (<15%) — Smart Metric Selector will hide raw Accuracy and highlight PR-AUC & MCC."]
      : [],
  };
}

interface AppStore {
  route: AppRoute;
  setRoute: (r: AppRoute) => void;

  // Part 1 Studio
  studioStep: StudioStep;
  setStudioStep: (s: StudioStep) => void;
  selectedModel: ModelSpec;
  setSelectedModel: (m: ModelSpec) => void;
  datasetPath: string;
  setDatasetPath: (p: string) => void;
  profile: MetadataProfile;
  setProfile: (p: MetadataProfile) => void;
  anonymizeColumns: boolean;
  setAnonymizeColumns: (v: boolean) => void;
  cleaningPlan: ActionPlan | null;
  setCleaningPlan: (p: ActionPlan | null) => void;
  featurePlan: ActionPlan | null;
  setFeaturePlan: (p: ActionPlan | null) => void;
  diffReport: CleaningDiffReport | null;
  setDiffReport: (d: CleaningDiffReport | null) => void;

  // FL & Multi-day settings
  flAlgorithm: FlAlgorithm;
  setFlAlgorithm: (a: FlAlgorithm) => void;
  flClients: number;
  setFlClients: (n: number) => void;
  nonIidAlpha: number;
  setNonIidAlpha: (a: number) => void;
  saturationTier: SaturationTier;
  setSaturationTier: (t: SaturationTier) => void;
  checkpointIntervalMins: number;
  setCheckpointIntervalMins: (m: number) => void;
  trainingStatus: "idle" | "running" | "paused" | "completed";
  setTrainingStatus: (s: "idle" | "running" | "paused" | "completed") => void;

  // Hardware
  hardware: HardwareInventory | null;
  setHardware: (h: HardwareInventory) => void;

  // Part 2 Arena
  arenaParadigm: Paradigm;
  setArenaParadigm: (p: Paradigm) => void;
  arenaTask: string;
  setArenaTask: (t: string) => void;
  arenaSlots: [ArenaSlot, ArenaSlot, ArenaSlot];
  updateArenaSlot: (idx: 0 | 1 | 2, patch: Partial<ArenaSlot>) => void;
}

const initialModel = MODEL_CATALOG[0];

export const useAppStore = create<AppStore>((set) => ({
  route: "studio",
  setRoute: (route) => set({ route }),

  studioStep: 1,
  setStudioStep: (studioStep) => set({ studioStep }),
  selectedModel: initialModel,
  setSelectedModel: (selectedModel) =>
    set({
      selectedModel,
      profile: createSampleProfile(selectedModel),
      cleaningPlan: null,
      featurePlan: null,
      diffReport: null,
    }),
  datasetPath: "C:\\Datasets\\student_outcomes_2.4gb.parquet",
  setDatasetPath: (datasetPath) => set({ datasetPath }),
  profile: createSampleProfile(initialModel),
  setProfile: (profile) => set({ profile }),
  anonymizeColumns: true,
  setAnonymizeColumns: (anonymizeColumns) => set({ anonymizeColumns }),
  cleaningPlan: null,
  setCleaningPlan: (cleaningPlan) => set({ cleaningPlan }),
  featurePlan: null,
  setFeaturePlan: (featurePlan) => set({ featurePlan }),
  diffReport: null,
  setDiffReport: (diffReport) => set({ diffReport }),

  flAlgorithm: "fedasync",
  setFlAlgorithm: (flAlgorithm) => set({ flAlgorithm }),
  flClients: 20,
  setFlClients: (flClients) => set({ flClients }),
  nonIidAlpha: 0.5,
  setNonIidAlpha: (nonIidAlpha) => set({ nonIidAlpha }),
  saturationTier: "aggressive",
  setSaturationTier: (saturationTier) => set({ saturationTier }),
  checkpointIntervalMins: 15,
  setCheckpointIntervalMins: (checkpointIntervalMins) => set({ checkpointIntervalMins }),
  trainingStatus: "idle",
  setTrainingStatus: (trainingStatus) => set({ trainingStatus }),

  hardware: null,
  setHardware: (hardware) => set({ hardware }),

  arenaParadigm: "supervised",
  setArenaParadigm: (arenaParadigm) => set({ arenaParadigm }),
  arenaTask: "binary_classification",
  setArenaTask: (arenaTask) => set({ arenaTask }),
  arenaSlots: [
    { slotLabel: "A", modelPath: null, displayName: null, inspection: null, schemaMapped: false },
    { slotLabel: "B", modelPath: null, displayName: null, inspection: null, schemaMapped: false },
    { slotLabel: "C", modelPath: null, displayName: null, inspection: null, schemaMapped: false },
  ],
  updateArenaSlot: (idx, patch) =>
    set((state) => {
      const next = [...state.arenaSlots] as [ArenaSlot, ArenaSlot, ArenaSlot];
      next[idx] = { ...next[idx], ...patch };
      return { arenaSlots: next };
    }),
}));
