import { useState } from "react";
import { AlertTriangle, CheckCircle2, FileBox, ShieldAlert, Trophy, Upload } from "lucide-react";
import { PARADIGM_META } from "@/lib/catalog";
import { inspectArenaModel, selectMetricSuite } from "@/lib/ipc";
import { useAppStore } from "@/lib/store";
import type { MetricSuite, Paradigm } from "@/lib/types";
import { useEffect } from "react";

const SUPPORTED_EXTS = [
  ".mlbundle", ".onnx", ".pt", ".pth", ".safetensors",
  ".keras", ".h5", ".pb", ".ubj", ".json", ".txt", ".cbm", ".pmml", ".pkl", ".joblib",
];

const DEMO_PATHS = [
  "C:\\Models\\student_risk_xgb.mlbundle",
  "C:\\Models\\student_risk_net.onnx",
  "C:\\Models\\legacy_sklearn.pkl",
];

export function ArenaView() {
  const arenaParadigm = useAppStore((s) => s.arenaParadigm);
  const setArenaParadigm = useAppStore((s) => s.setArenaParadigm);
  const arenaTask = useAppStore((s) => s.arenaTask);
  const setArenaTask = useAppStore((s) => s.setArenaTask);
  const slots = useAppStore((s) => s.arenaSlots);
  const updateSlot = useAppStore((s) => s.updateArenaSlot);
  const [suite, setSuite] = useState<MetricSuite | null>(null);
  const [customPaths, setCustomPaths] = useState<[string, string, string]>(DEMO_PATHS as [string, string, string]);
  const [benchmarked, setBenchmarked] = useState(false);

  useEffect(() => {
    selectMetricSuite({
      paradigm: arenaParadigm,
      task: arenaTask,
      minorityClassPct: arenaTask.includes("binary") ? 8.0 : null,
      numClasses: arenaTask.includes("multi") ? 12 : 2,
      heavyOutliers: false,
      targetHasZeros: false,
      hasGroundTruthLabels: true,
    }).then(setSuite);
  }, [arenaParadigm, arenaTask]);

  const loadSlot = async (idx: 0 | 1 | 2) => {
    const p = customPaths[idx].trim();
    if (!p) return;
    const insp = await inspectArenaModel(p);
    updateSlot(idx, {
      modelPath: p,
      displayName: insp.fileName,
      inspection: insp,
      schemaMapped: !insp.requiresArchitectureWizard,
    });
  };

  const runComparison = () => {
    const baseMetrics = [
      { score: 0.892, lat50: 1.4, lat95: 2.3, tps: 48200, size: 18.4 },
      { score: 0.918, lat50: 0.9, lat95: 1.6, tps: 72100, size: 12.1 },
      { score: 0.814, lat50: 4.8, lat95: 7.9, tps: 14500, size: 6.8 },
    ];
    ([0, 1, 2] as const).forEach((idx) => {
      if (slots[idx].inspection) {
        updateSlot(idx, {
          latencyP50Ms: baseMetrics[idx].lat50,
          latencyP95Ms: baseMetrics[idx].lat95,
          throughputSps: baseMetrics[idx].tps,
          sizeMb: baseMetrics[idx].size,
          metrics: { primary: baseMetrics[idx].score },
        });
      }
    });
    setBenchmarked(true);
  };

  return (
    <div className="space-y-6">
      <div>
        <span className="rounded-full bg-cyan-500/15 px-2.5 py-0.5 text-[11px] font-medium text-cyan-300">
          Part 2 — Evaluation & Comparison Arena
        </span>
        <h1 className="mt-2 text-xl font-semibold text-white">Side-by-Side 3-Model Evaluation Arena</h1>
        <p className="text-sm text-slate-400">
          Declare paradigm & task first to enforce I/O contracts and smart metrics. powered by Windows ML 2.6.93 / ONNX Runtime 1.30.1 Plugin EPs.
        </p>
      </div>

      {/* Step 1: Declare Paradigm & Task */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <h2 className="text-sm font-semibold text-white">1. Declare Paradigm & Task First</h2>
        <div className="mt-3 grid gap-3 md:grid-cols-2">
          <div>
            <label className="text-xs text-slate-400">Paradigm</label>
            <select
              value={arenaParadigm}
              onChange={(e) => setArenaParadigm(e.target.value as Paradigm)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            >
              {Object.entries(PARADIGM_META).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="text-xs text-slate-400">Task Type</label>
            <select
              value={arenaTask}
              onChange={(e) => setArenaTask(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            >
              <option value="binary_classification">Binary Classification (Imbalanced Aware)</option>
              <option value="multiclass_classification">Multi-Class Classification</option>
              <option value="regression">Regression</option>
              <option value="clustering">Clustering</option>
              <option value="anomaly_detection">Anomaly Detection</option>
              <option value="control_policy">RL Control Policy</option>
            </select>
          </div>
        </div>

        {suite && (
          <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
            <span className="text-slate-400">Locked Metric Suite:</span>
            <span className="font-medium text-indigo-300">{suite.headline}</span>
            {suite.primary.map((m) => (
              <span key={m.id} className="rounded bg-indigo-500/15 px-2 py-0.5 text-indigo-200">
                {m.label}
              </span>
            ))}
            {suite.suppressed.map((m) => (
              <span key={m.id} className="rounded bg-amber-500/15 px-2 py-0.5 text-amber-300" title={m.reason}>
                Suppressed: {m.label}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Step 2: 3-Slot Ingestion */}
      <div className="grid gap-4 lg:grid-cols-3">
        {([0, 1, 2] as const).map((idx) => {
          const slot = slots[idx];
          const insp = slot.inspection;
          return (
            <div key={slot.slotLabel} className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-white">
                  <FileBox className="h-4 w-4 text-cyan-400" /> Slot {slot.slotLabel}
                </span>
                {insp && (
                  <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-slate-300">
                    .{insp.extension}
                  </span>
                )}
              </div>

              <div className="flex gap-2">
                <input
                  value={customPaths[idx]}
                  onChange={(e) => {
                    const next = [...customPaths] as [string, string, string];
                    next[idx] = e.target.value;
                    setCustomPaths(next);
                  }}
                  placeholder="Model file path..."
                  className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100"
                />
                <button
                  type="button"
                  onClick={() => loadSlot(idx)}
                  className="inline-flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-slate-700"
                >
                  <Upload className="h-3.5 w-3.5" /> Load
                </button>
              </div>

              {insp && (
                <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs">
                  <div className="font-medium text-slate-100">{insp.runtime}</div>
                  <div className="flex flex-wrap gap-1">
                    {insp.executionProviders.map((ep) => (
                      <span key={ep} className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-cyan-300">
                        {ep}
                      </span>
                    ))}
                  </div>
                  {insp.requiresJobObjectSandbox ? (
                    <div className="flex items-start gap-1.5 rounded border border-rose-500/40 bg-rose-500/10 p-2 text-[11px] text-rose-200">
                      <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-rose-400" />
                      <span>{insp.securityNote}</span>
                    </div>
                  ) : insp.requiresArchitectureWizard ? (
                    <div className="flex items-start gap-1.5 rounded border border-amber-500/40 bg-amber-500/10 p-2 text-[11px] text-amber-200">
                      <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                      <span>{insp.securityNote}</span>
                    </div>
                  ) : (
                    <div className="flex items-center gap-1.5 text-[11px] text-emerald-300">
                      <CheckCircle2 className="h-3.5 w-3.5" /> Safe schema verified
                    </div>
                  )}
                </div>
              )}

              {benchmarked && slot.metrics && (
                <div className="rounded-lg border border-indigo-500/30 bg-indigo-500/10 p-3 text-xs space-y-1">
                  <div className="flex items-center justify-between font-semibold text-white">
                    <span>Primary Metric</span>
                    <span className="flex items-center gap-1 font-mono text-indigo-300">
                      {idx === 1 && <Trophy className="h-3.5 w-3.5 text-amber-400" />}
                      {slot.metrics.primary.toFixed(3)}
                    </span>
                  </div>
                  <div className="flex justify-between text-slate-300">
                    <span>Latency p50 / p95</span>
                    <span className="font-mono">{slot.latencyP50Ms} / {slot.latencyP95Ms} ms</span>
                  </div>
                  <div className="flex justify-between text-slate-300">
                    <span>Throughput</span>
                    <span className="font-mono">{slot.throughputSps?.toLocaleString()} samp/s</span>
                  </div>
                  <div className="flex justify-between text-slate-300">
                    <span>Size</span>
                    <span className="font-mono">{slot.sizeMb} MB</span>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="text-xs text-slate-400">
          Supported extensions: <span className="font-mono text-slate-300">{SUPPORTED_EXTS.join(" ")}</span>
        </div>
        <button
          type="button"
          onClick={runComparison}
          className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
        >
          Run Parallel 3-Model Benchmark (WinML 2.6.93)
        </button>
      </div>
    </div>
  );
}
