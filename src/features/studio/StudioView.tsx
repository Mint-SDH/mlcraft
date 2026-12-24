import { useEffect, useRef, useState } from "react";
import * as echarts from "echarts";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Cpu,
  Download,
  Eye,
  Lock,
  MessageSquare,
  Pause,
  Play,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { MODEL_CATALOG, PARADIGM_META } from "@/lib/catalog";
import {
  allocateFlShards,
  generateOfflinePlan,
  inspectPrivacyPayload,
  previewCleaningDiff,
  selectMetricSuite,
  setTrainingPowerMode,
} from "@/lib/ipc";
import { lttbDownsample } from "@/lib/lttb";
import { useAppStore, type FlAlgorithm, type SaturationTier, type StudioStep } from "@/lib/store";
import type {
  DeviceAllocation,
  FirewallInspection,
  MetricSuite,
  Paradigm,
} from "@/lib/types";

const STEP_LABELS: Record<StudioStep, string> = {
  1: "Model Select",
  2: "Multi-GB Ingest",
  3: "API Cleaning",
  4: "API Features",
  5: "Split Preview",
  6: "FL Training",
  7: "Metrics & Export",
};

export function StudioView() {
  const step = useAppStore((s) => s.studioStep);
  const setStep = useAppStore((s) => s.setStudioStep);
  const selectedModel = useAppStore((s) => s.selectedModel);
  const setSelectedModel = useAppStore((s) => s.setSelectedModel);
  const datasetPath = useAppStore((s) => s.datasetPath);
  const setDatasetPath = useAppStore((s) => s.setDatasetPath);
  const profile = useAppStore((s) => s.profile);
  const anonymizeColumns = useAppStore((s) => s.anonymizeColumns);
  const setAnonymizeColumns = useAppStore((s) => s.setAnonymizeColumns);
  const cleaningPlan = useAppStore((s) => s.cleaningPlan);
  const setCleaningPlan = useAppStore((s) => s.setCleaningPlan);
  const featurePlan = useAppStore((s) => s.featurePlan);
  const setFeaturePlan = useAppStore((s) => s.setFeaturePlan);
  const diffReport = useAppStore((s) => s.diffReport);
  const setDiffReport = useAppStore((s) => s.setDiffReport);
  const flAlgorithm = useAppStore((s) => s.flAlgorithm);
  const setFlAlgorithm = useAppStore((s) => s.setFlAlgorithm);
  const flClients = useAppStore((s) => s.flClients);
  const setFlClients = useAppStore((s) => s.setFlClients);
  const nonIidAlpha = useAppStore((s) => s.nonIidAlpha);
  const setNonIidAlpha = useAppStore((s) => s.setNonIidAlpha);
  const saturationTier = useAppStore((s) => s.saturationTier);
  const setSaturationTier = useAppStore((s) => s.setSaturationTier);
  const checkpointIntervalMins = useAppStore((s) => s.checkpointIntervalMins);
  const setCheckpointIntervalMins = useAppStore((s) => s.setCheckpointIntervalMins);
  const trainingStatus = useAppStore((s) => s.trainingStatus);
  const setTrainingStatus = useAppStore((s) => s.setTrainingStatus);

  const [paradigmFilter, setParadigmFilter] = useState<Paradigm>(selectedModel.paradigm);
  const [firewallPreview, setFirewallPreview] = useState<FirewallInspection | null>(null);
  const [showJsonModal, setShowJsonModal] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [allocations, setAllocations] = useState<DeviceAllocation[]>([]);
  const [metricSuite, setMetricSuite] = useState<MetricSuite | null>(null);
  const lossChartRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    inspectPrivacyPayload(profile, anonymizeColumns).then(setFirewallPreview);
  }, [profile, anonymizeColumns]);

  useEffect(() => {
    allocateFlShards(
      [
        { workerId: "dgpu-0", deviceName: "NVIDIA RTX 3050 6GB", backend: "pytorch_cuda13", samplesPerSec: 700 },
        { workerId: "igpu-1", deviceName: "AMD Radeon iGPU", backend: "burn_wgpu", samplesPerSec: 150 },
        { workerId: "cpu-all", deviceName: "All Logical CPU Cores", backend: "burn_flex_cpu", samplesPerSec: 150 },
      ],
      flClients
    ).then(setAllocations);
  }, [flClients]);

  useEffect(() => {
    selectMetricSuite({
      paradigm: selectedModel.paradigm,
      task: selectedModel.task,
      minorityClassPct: profile.targetInfo?.minorityClassPct ?? null,
      numClasses: 2,
      heavyOutliers: false,
      targetHasZeros: false,
      hasGroundTruthLabels: true,
    }).then(setMetricSuite);
  }, [selectedModel, profile]);

  useEffect(() => {
    if (step !== 6 || !lossChartRef.current) return;
    const chart = echarts.init(lossChartRef.current);
    const rawPts = Array.from({ length: 1200 }, (_, i) => ({
      x: i,
      y: 1.45 * Math.exp(-i / 320) + 0.14 + Math.sin(i * 0.08) * 0.03,
    }));
    const downsampled = lttbDownsample(rawPts, 140);
    chart.setOption({
      backgroundColor: "transparent",
      tooltip: { trigger: "axis" },
      grid: { left: 48, right: 20, top: 24, bottom: 30 },
      xAxis: { type: "category", data: downsampled.map((p) => p.x), axisLabel: { color: "#64748b" }, name: "FL Round", nameTextStyle: { color: "#94a3b8" } },
      yAxis: { type: "value", axisLabel: { color: "#64748b" }, splitLine: { lineStyle: { color: "#1e293b" } } },
      series: [
        {
          name: "Global Loss (LTTB)",
          type: "line",
          smooth: true,
          showSymbol: false,
          data: downsampled.map((p) => Number(p.y.toFixed(4))),
          lineStyle: { color: "#818cf8", width: 2 },
          areaStyle: { color: "rgba(99, 102, 241, 0.12)" },
        },
      ],
    });
    const onResize = () => chart.resize();
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
      chart.dispose();
    };
  }, [step]);

  const toggleRule = (stage: "cleaning" | "features", id: string) => {
    if (stage === "cleaning" && cleaningPlan) {
      setCleaningPlan({
        ...cleaningPlan,
        items: cleaningPlan.items.map((it) => (it.id === id ? { ...it, enabled: !it.enabled, origin: "user" } : it)),
      });
    } else if (stage === "features" && featurePlan) {
      setFeaturePlan({
        ...featurePlan,
        items: featurePlan.items.map((it) => (it.id === id ? { ...it, enabled: !it.enabled, origin: "user" } : it)),
      });
    }
  };

  const applyCleaning = async () => {
    if (!cleaningPlan) return;
    const diff = await previewCleaningDiff(profile, cleaningPlan);
    setDiffReport(diff);
  };

  const handleTrainingToggle = async () => {
    const next = trainingStatus === "running" ? "paused" : "running";
    await setTrainingPowerMode(next === "running");
    setTrainingStatus(next);
  };

  return (
    <div className="space-y-5">
      {/* Adaptive 7-Step Stepper */}
      <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900/70 p-2">
        {([1, 2, 3, 4, 5, 6, 7] as StudioStep[]).map((s) => (
          <button
            key={s}
            type="button"
            onClick={() => setStep(s)}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              step === s
                ? "bg-indigo-600 text-white shadow"
                : s < step
                  ? "bg-emerald-500/10 text-emerald-300 hover:bg-emerald-500/20"
                  : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            }`}
          >
            <span className="font-mono">{s}</span>
            <span>{STEP_LABELS[s]}</span>
            {s < 7 && <ChevronRight className="h-3 w-3 opacity-50" />}
          </button>
        ))}
      </div>

      {/* Step 1: Paradigm, Modality & Model Selection */}
      {step === 1 && (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-2">
            {(Object.keys(PARADIGM_META) as Paradigm[]).map((p) => (
              <button
                key={p}
                type="button"
                onClick={() => setParadigmFilter(p)}
                className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                  paradigmFilter === p
                    ? "border-indigo-500 bg-indigo-500/20 text-indigo-200"
                    : "border-slate-800 bg-slate-900 text-slate-400 hover:text-slate-200"
                }`}
              >
                {PARADIGM_META[p].label}
              </button>
            ))}
          </div>

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {MODEL_CATALOG.filter((m) => m.paradigm === paradigmFilter).map((m) => {
              const active = selectedModel.id === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedModel(m)}
                  className={`rounded-xl border p-4 text-left transition ${
                    active
                      ? "border-indigo-500 bg-indigo-500/10"
                      : "border-slate-800 bg-slate-900/70 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-semibold text-white">{m.name}</span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] uppercase text-cyan-300">
                      {m.modality}
                    </span>
                  </div>
                  <p className="mt-2 text-xs text-slate-300">{m.description}</p>
                  <div className="mt-3 space-y-1 text-[11px] text-slate-400">
                    <div>Profile Family: <span className="font-mono text-slate-200">{m.profileFamily}</span></div>
                    <div>Hardware: {m.preferredHardware}</div>
                    <div>Time Profile: {m.estimatedTimeProfile}</div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Step 2: Multi-GB Dataset Ingestion */}
      {step === 2 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="text-base font-semibold text-white">Lazy Multi-GB Dataset / Environment Ingestion</h2>
          <p className="text-xs text-slate-400">
            Polars 0.55.2 (Rust) / 2.2.0 (Python) streaming engine with out-of-core sort, jemalloc OOC purging, and ~80% RAM disk spill.
            WebView2 fetches only 50-row virtualized windows — never loads full datasets into UI RAM.
          </p>
          <div className="flex gap-2">
            <input
              value={datasetPath}
              onChange={(e) => setDatasetPath(e.target.value)}
              className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm font-mono text-slate-100"
            />
            <button
              type="button"
              onClick={() => setStep(3)}
              className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              Profile Metadata Only
            </button>
          </div>
          <div className="overflow-x-auto rounded-lg border border-slate-800">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-950 text-slate-400">
                <tr>
                  <th className="px-3 py-2">Column</th>
                  <th className="px-3 py-2">Type</th>
                  <th className="px-3 py-2">Missing %</th>
                  <th className="px-3 py-2">Cardinality</th>
                  <th className="px-3 py-2">Flags</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800 text-slate-200">
                {profile.columnStats.map((c) => (
                  <tr key={c.name}>
                    <td className="px-3 py-2 font-mono">{c.name}</td>
                    <td className="px-3 py-2">{c.dtype}</td>
                    <td className="px-3 py-2">{c.missingPct.toFixed(1)}%</td>
                    <td className="px-3 py-2">{c.cardinality?.toLocaleString() ?? "—"}</td>
                    <td className="px-3 py-2 space-x-1">
                      {c.leakageSuspected && <span className="rounded bg-rose-500/20 px-1.5 py-0.5 text-[10px] text-rose-300">Leakage AUC&gt;0.98</span>}
                      {c.monotonicIdSuspected && <span className="rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300">Monotonic ID</span>}
                      {c.zeroVariance && <span className="rounded bg-slate-700 px-1.5 py-0.5 text-[10px] text-slate-300">Zero Var</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Step 3: Metadata-Only API Data Cleaning */}
      {step === 3 && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-4">
            <div className="flex items-center gap-2.5 text-xs text-emerald-200">
              <Lock className="h-4 w-4 text-emerald-400" />
              <span>
                <strong>Zero-Raw-Data Firewall Active:</strong> Payload {firewallPreview?.payloadBytes ?? 0} / {firewallPreview?.maxBytes ?? 32768} bytes • Model Profile: <code className="text-emerald-300">{selectedModel.profileFamily}</code>
              </span>
            </div>
            <div className="flex items-center gap-2">
              <label className="flex items-center gap-1.5 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={anonymizeColumns}
                  onChange={(e) => setAnonymizeColumns(e.target.checked)}
                />
                Anonymize Columns (`col_01`)
              </label>
              <button
                type="button"
                onClick={() => setShowJsonModal((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-800"
              >
                <Eye className="h-3.5 w-3.5" /> View Exact JSON Sent
              </button>
              <button
                type="button"
                onClick={async () => setCleaningPlan(await generateOfflinePlan(profile, "cleaning"))}
                className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500"
              >
                <Sparkles className="h-3.5 w-3.5" /> Generate Cleaning Rules
              </button>
            </div>
          </div>

          {showJsonModal && firewallPreview && (
            <pre className="max-h-60 overflow-auto rounded-xl border border-slate-800 bg-slate-950 p-3 text-[11px] text-cyan-200">
              {firewallPreview.exactJsonPreview}
            </pre>
          )}

          {cleaningPlan && (
            <div className="space-y-3">
              <p className="text-xs text-slate-300">{cleaningPlan.summary}</p>
              <div className="grid gap-3 md:grid-cols-2">
                {cleaningPlan.items.map((item) => (
                  <div
                    key={item.id}
                    className={`rounded-xl border p-3.5 text-xs ${
                      item.enabled ? "border-slate-700 bg-slate-900" : "border-slate-800 bg-slate-950/60 opacity-60"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <label className="flex items-center gap-2 font-semibold text-white">
                        <input
                          type="checkbox"
                          checked={item.enabled}
                          onChange={() => toggleRule("cleaning", item.id)}
                        />
                        {item.action} → <span className="font-mono text-cyan-300">{item.target}</span>
                      </label>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] uppercase ${
                          item.priority === "critical"
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-indigo-500/20 text-indigo-300"
                        }`}
                      >
                        {item.priority}
                      </span>
                    </div>
                    <p className="mt-2 text-slate-300">{item.explanation}</p>
                  </div>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/70 p-3">
                <MessageSquare className="h-4 w-4 text-indigo-400" />
                <input
                  value={chatInput}
                  onChange={(e) => setChatInput(e.target.value)}
                  placeholder="Chat with BYOK API to refine rules (sends metadata + current plan only)..."
                  className="flex-1 bg-transparent text-xs text-slate-100 outline-none"
                />
                <button
                  type="button"
                  onClick={applyCleaning}
                  className="rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                >
                  1-Click Apply DAG
                </button>
              </div>
            </div>
          )}

          {diffReport && (
            <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/5 p-4 text-xs space-y-2">
              <div className="flex items-center gap-2 font-semibold text-emerald-300">
                <CheckCircle2 className="h-4 w-4" /> Before vs. After Cleaning Diff Report
              </div>
              <div className="text-slate-200">
                Rows: {diffReport.rowsBefore.toLocaleString()} → {diffReport.rowsAfter.toLocaleString()} • Columns: {diffReport.columnsBefore} → {diffReport.columnsAfter} • Applied: {diffReport.appliedRules} • Skipped: {diffReport.skippedRules}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Step 4: Metadata-Only Feature / Policy Selection */}
      {step === 4 && (
        <div className="space-y-4">
          <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div>
              <h2 className="text-sm font-semibold text-white">Paradigm-Adaptive Feature / Policy Selection</h2>
              <p className="text-xs text-slate-400">
                Adapts automatically to Tabular Feature Selection, Vision/Text/Audio Augmentation & Tokenization Policies, or RL State/Reward Shaping.
              </p>
            </div>
            <button
              type="button"
              onClick={async () => setFeaturePlan(await generateOfflinePlan(profile, "feature_selection"))}
              className="rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              Generate Recommendations
            </button>
          </div>
          {featurePlan && (
            <div className="grid gap-3 md:grid-cols-2">
              {featurePlan.items.map((item) => (
                <div key={item.id} className="rounded-xl border border-slate-800 bg-slate-900/70 p-3.5 text-xs">
                  <label className="flex items-center gap-2 font-semibold text-white">
                    <input
                      type="checkbox"
                      checked={item.enabled}
                      onChange={() => toggleRule("features", item.id)}
                    />
                    <span className="font-mono text-cyan-300">{item.target}</span>
                    <span className="text-slate-400">({item.action})</span>
                  </label>
                  <p className="mt-1.5 text-slate-300">{item.explanation}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Step 5: Split Visualization */}
      {step === 5 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
          <h2 className="text-base font-semibold text-white">
            Adaptive Split Strategy — {PARADIGM_META[selectedModel.paradigm].label}
          </h2>
          <p className="text-xs text-slate-300">{PARADIGM_META[selectedModel.paradigm].splitDescription}</p>
          <div className="flex h-10 overflow-hidden rounded-lg border border-slate-700 text-xs font-semibold">
            <div className="flex w-[70%] items-center justify-center bg-indigo-600/80 text-white">Train (70%)</div>
            <div className="flex w-[15%] items-center justify-center bg-cyan-600/80 text-white">Val (15%)</div>
            <div className="flex w-[15%] items-center justify-center bg-emerald-600/80 text-white">Test (15%)</div>
          </div>
          <p className="text-xs text-slate-400">
            Zero-leakage partitioning is locked before any Virtual FL client shard is dispatched.
          </p>
        </div>
      )}

      {/* Step 6: Local Simulated FL + Multi-Day Endurance */}
      {step === 6 && (
        <div className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <label className="text-[11px] text-slate-400">FL Coordinator Algorithm</label>
              <select
                value={flAlgorithm}
                onChange={(e) => setFlAlgorithm(e.target.value as FlAlgorithm)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
              >
                <option value="fedasync">FedAsync (Staleness-Aware)</option>
                <option value="fedprox">FedProx (Non-IID Proximal)</option>
                <option value="fedavg">FedAvg (Synchronous)</option>
              </select>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <label className="text-[11px] text-slate-400">Virtual FL Clients (K={flClients})</label>
              <input
                type="range"
                min={4}
                max={64}
                value={flClients}
                onChange={(e) => setFlClients(Number(e.target.value))}
                className="mt-2 w-full accent-indigo-500"
              />
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <label className="text-[11px] text-slate-400">Hardware Saturation Tier</label>
              <select
                value={saturationTier}
                onChange={(e) => setSaturationTier(e.target.value as SaturationTier)}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
              >
                <option value="balanced">Balanced (80% Ceiling)</option>
                <option value="aggressive">Aggressive (92% Ceiling)</option>
                <option value="max_turbo">Max Turbo (98% + TDR Guard)</option>
              </select>
            </div>
            <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3">
              <label className="text-[11px] text-slate-400">Checkpoint Interval (mins)</label>
              <input
                type="number"
                min={5}
                max={120}
                value={checkpointIntervalMins}
                onChange={(e) => setCheckpointIntervalMins(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
              />
            </div>
          </div>

          <div className="grid gap-3 md:grid-cols-3">
            {allocations.map((a) => (
              <div key={a.workerId} className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 font-semibold text-white">
                    <Cpu className="h-3.5 w-3.5 text-cyan-400" /> {a.deviceName}
                  </span>
                  <span className="rounded bg-indigo-500/20 px-1.5 py-0.5 font-mono text-[10px] text-indigo-300">
                    {a.assignedClients} clients
                  </span>
                </div>
                <div className="mt-1 text-slate-400">
                  Backend: <code className="text-slate-200">{a.backend}</code> • Share: {(a.throughputRatio * 100).toFixed(1)}%
                </div>
              </div>
            ))}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <div className="mb-2 flex items-center justify-between">
              <div className="text-sm font-semibold text-white">
                Multi-Day FL Convergence Curve (Dirichlet α={nonIidAlpha})
              </div>
              <div className="flex items-center gap-2">
                <input
                  type="range"
                  min={0.1}
                  max={5}
                  step={0.1}
                  value={nonIidAlpha}
                  onChange={(e) => setNonIidAlpha(Number(e.target.value))}
                  className="w-24 accent-cyan-500"
                  title="Non-IID Dirichlet alpha"
                />
                <button
                  type="button"
                  onClick={handleTrainingToggle}
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold text-white ${
                    trainingStatus === "running"
                      ? "bg-amber-600 hover:bg-amber-500"
                      : "bg-emerald-600 hover:bg-emerald-500"
                  }`}
                >
                  {trainingStatus === "running" ? (
                    <>
                      <Pause className="h-3.5 w-3.5" /> Pause (Atomic Checkpoint)
                    </>
                  ) : (
                    <>
                      <Play className="h-3.5 w-3.5" /> Start Local FL Run
                    </>
                  )}
                </button>
              </div>
            </div>
            <div ref={lossChartRef} className="h-56 w-full" />
            <div className="mt-2 flex items-center gap-2 text-[11px] text-emerald-300">
              <ShieldCheck className="h-3.5 w-3.5" />
              Atomic rolling checkpoints (`latest` + `best_validation` + last 2) every {checkpointIntervalMins} min with SHA-256 verification.
            </div>
          </div>
        </div>
      )}

      {/* Step 7: Smart Metrics & Model Export */}
      {step === 7 && metricSuite && (
        <div className="space-y-4">
          {metricSuite.accuracyParadoxWarning && (
            <div className="flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <div>
                <strong>Accuracy Paradox Protection:</strong> {metricSuite.accuracyParadoxWarning}
              </div>
            </div>
          )}

          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            {metricSuite.primary.map((m) => (
              <div key={m.id} className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                <div className="text-[11px] font-medium uppercase text-indigo-300">{m.label}</div>
                <div className="mt-1 font-mono text-2xl font-bold text-white">0.894</div>
                <p className="mt-2 text-[11px] text-slate-400">{m.reason}</p>
              </div>
            ))}
          </div>

          {metricSuite.suppressed.length > 0 && (
            <div className="rounded-xl border border-slate-800 bg-slate-950/80 p-4 text-xs">
              <div className="font-semibold text-amber-300">Why Certain Metrics Are Hidden</div>
              {metricSuite.suppressed.map((s) => (
                <p key={s.id} className="mt-1 text-slate-400">
                  <strong>{s.label}:</strong> {s.reason}
                </p>
              ))}
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <button
              type="button"
              className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              <Download className="h-3.5 w-3.5" /> Export .mlbundle (Recommended — weights + DAG)
            </button>
            {[".onnx", ".pt", ".safetensors", ".ubj", ".cbm"].map((ext) => (
              <button
                key={ext}
                type="button"
                className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 font-mono text-xs text-slate-200 hover:bg-slate-700"
              >
                Export {ext}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
