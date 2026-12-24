import { useEffect, useState } from "react";
import { Activity, Cpu, ShieldCheck, Thermometer, Zap } from "lucide-react";
import { getLiveTelemetry } from "@/lib/ipc";
import { useAppStore } from "@/lib/store";
import type { LiveTelemetrySnapshot } from "@/lib/types";

export function TelemetryHudBar() {
  const hardware = useAppStore((s) => s.hardware);
  const trainingStatus = useAppStore((s) => s.trainingStatus);
  const [snap, setSnap] = useState<LiveTelemetrySnapshot | null>(null);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const t = await getLiveTelemetry();
        if (alive) setSnap(t);
      } catch {
        // ignore transient polling error
      }
    };
    poll();
    const id = setInterval(poll, 1500);
    return () => {
      alive = false;
      clearInterval(id);
    };
  }, []);

  const dgpu = hardware?.adapters.find((a) => !a.isIntegrated);
  const igpu = hardware?.adapters.find((a) => a.isIntegrated);

  return (
    <footer className="flex flex-wrap items-center justify-between gap-4 border-t border-slate-800/80 bg-slate-950/95 px-4 py-2 text-xs text-slate-300">
      <div className="flex flex-wrap items-center gap-4">
        <div className="flex items-center gap-1.5">
          <Cpu className="h-3.5 w-3.5 text-cyan-400" />
          <span className="text-slate-400">CPU</span>
          <span className="font-mono font-medium text-slate-100">
            {snap ? `${snap.cpuUsagePct.toFixed(1)}%` : "—"}
          </span>
          <span className="text-slate-500">({hardware?.logicalThreads ?? "?"}T)</span>
        </div>

        <div className="flex items-center gap-1.5">
          <Zap className="h-3.5 w-3.5 text-emerald-400" />
          <span className="text-slate-400">dGPU</span>
          <span className="truncate max-w-[180px] font-medium text-slate-100">
            {dgpu ? dgpu.name : "None"}
          </span>
          {dgpu && (
            <span className="font-mono text-[11px] text-emerald-300">
              {Math.round(dgpu.dedicatedVramMb / 1024)}GB
            </span>
          )}
        </div>

        {igpu && (
          <div className="flex items-center gap-1.5">
            <Activity className="h-3.5 w-3.5 text-indigo-400" />
            <span className="text-slate-400">iGPU</span>
            <span className="truncate max-w-[160px] text-slate-200">{igpu.name}</span>
            <span className="rounded bg-indigo-500/15 px-1.5 py-0.5 text-[10px] text-indigo-300">
              Burn WGPU
            </span>
          </div>
        )}

        <div className="flex items-center gap-1.5">
          <span className="text-slate-400">RAM</span>
          <span className="font-mono font-medium text-slate-100">
            {snap ? `${(snap.ramUsedMb / 1024).toFixed(1)}/${(snap.ramTotalMb / 1024).toFixed(1)} GB` : "—"}
          </span>
        </div>
      </div>

      <div className="flex items-center gap-3">
        <span className="flex items-center gap-1 text-amber-300">
          <Thermometer className="h-3.5 w-3.5" />
          Duty {snap?.thermalDutyCyclePct ?? 100}%
        </span>
        <span className="text-slate-500">TDR ≤{snap?.tdrGuardMs ?? 450}ms</span>
        <span
          className={`flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-medium ${
            trainingStatus === "running"
              ? "bg-emerald-500/15 text-emerald-300"
              : "bg-slate-800 text-slate-400"
          }`}
        >
          <ShieldCheck className="h-3 w-3" />
          {trainingStatus === "running" ? "Sleep Prevented (Active)" : "Multi-Day Guard Ready"}
        </span>
      </div>
    </footer>
  );
}
