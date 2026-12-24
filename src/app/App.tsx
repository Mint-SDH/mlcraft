import { useEffect, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  Activity,
  FlaskConical,
  Layers,
  PackageCheck,
  RotateCcw,
  Settings,
  Shield,
} from "lucide-react";
import { StudioView } from "@/features/studio/StudioView";
import { ArenaView } from "@/features/arena/ArenaView";
import { TelemetryView } from "@/features/telemetry/TelemetryView";
import { TelemetryHudBar } from "@/features/telemetry/TelemetryHudBar";
import { ProvisioningView } from "@/features/provisioning/ProvisioningView";
import { SettingsView } from "@/features/settings/SettingsView";
import { detectInterruptedRuns, getHardwareInventory } from "@/lib/ipc";
import { useAppStore, type AppRoute } from "@/lib/store";
import type { TrainingRunRecord } from "@/lib/types";

const queryClient = new QueryClient();

const NAV_ITEMS: Array<{ id: AppRoute; label: string; badge?: string; icon: typeof Layers }> = [
  { id: "studio", label: "Training Studio", badge: "Part 1", icon: Layers },
  { id: "arena", label: "Model Arena", badge: "Part 2", icon: FlaskConical },
  { id: "telemetry", label: "Hardware HUD", icon: Activity },
  { id: "provisioning", label: "Runtime Packs", icon: PackageCheck },
  { id: "settings", label: "Privacy & BYOK", icon: Settings },
];

function AppShell() {
  const route = useAppStore((s) => s.route);
  const setRoute = useAppStore((s) => s.setRoute);
  const setHardware = useAppStore((s) => s.setHardware);
  const [interrupted, setInterrupted] = useState<TrainingRunRecord[]>([]);

  useEffect(() => {
    getHardwareInventory().then(setHardware).catch(() => {});
    detectInterruptedRuns().then(setInterrupted).catch(() => {});
  }, [setHardware]);

  return (
    <div className="flex h-screen flex-col bg-slate-950 text-slate-100 overflow-hidden">
      <div className="flex flex-1 min-h-0">
        {/* Sidebar */}
        <aside className="flex w-60 shrink-0 flex-col border-r border-slate-800/80 bg-slate-950 p-4">
          <div className="flex items-center gap-2.5 px-2 pb-5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-cyan-500 text-white shadow">
              <Shield className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-white">MLCraft</div>
              <div className="text-[10px] text-slate-400">Multi-Silicon Local ML</div>
            </div>
          </div>

          <nav className="flex-1 space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = route === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setRoute(item.id)}
                  className={`flex w-full items-center justify-between rounded-lg px-3 py-2 text-xs font-medium transition ${
                    active
                      ? "bg-indigo-600/20 text-indigo-200 border border-indigo-500/30"
                      : "text-slate-400 hover:bg-slate-900 hover:text-slate-200 border border-transparent"
                  }`}
                >
                  <span className="flex items-center gap-2.5">
                    <Icon className="h-4 w-4" />
                    {item.label}
                  </span>
                  {item.badge && (
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>

          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3 text-[11px] text-slate-400">
            <div className="font-semibold text-slate-200">Zero-Raw-Data Guarantee</div>
            <p className="mt-1">All raw rows, images, audio & text stay 100% on your Windows PC.</p>
          </div>
        </aside>

        {/* Main Content */}
        <main className="flex-1 overflow-y-auto p-6">
          {interrupted.length > 0 && (
            <div className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3.5 text-xs text-amber-200">
              <div className="flex items-center gap-2">
                <RotateCcw className="h-4 w-4 text-amber-400" />
                <span>
                  Detected {interrupted.length} interrupted training run(s):{" "}
                  <strong>{interrupted[0].displayName}</strong> (Round {interrupted[0].flRound}).
                </span>
              </div>
              <button
                type="button"
                onClick={() => {
                  setInterrupted([]);
                  setRoute("studio");
                }}
                className="rounded-lg bg-amber-500 px-3 py-1 font-semibold text-slate-950 hover:bg-amber-400"
              >
                Resume Interrupted Training Run
              </button>
            </div>
          )}

          {route === "studio" && <StudioView />}
          {route === "arena" && <ArenaView />}
          {route === "telemetry" && <TelemetryView />}
          {route === "provisioning" && <ProvisioningView />}
          {route === "settings" && <SettingsView />}
        </main>
      </div>

      <TelemetryHudBar />
    </div>
  );
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <AppShell />
    </QueryClientProvider>
  );
}
