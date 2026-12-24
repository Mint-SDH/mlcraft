import { CheckCircle2, Download, HardDrive, Package, Usb } from "lucide-react";
import { useAppStore } from "@/lib/store";

const PACKS = [
  {
    id: "nvidia_cuda13",
    title: "NVIDIA CUDA 13.x Pack",
    detail: "PyTorch 2.16.0 CUDA 13.x + AMP BF16/FP16 + XGBoost/LightGBM/CatBoost CUDA + WinML TensorRT-RTX EP",
    size: "~2.8 GB",
  },
  {
    id: "amd_rocm10_win",
    title: "AMD Windows ROCm 10.2 Pack",
    detail: "PyTorch 2.16.0 AMD PyTorch on Windows Edition + Burn CubeCL Vulkan/ROCm + WinML AMD ROCm EP",
    size: "~2.6 GB",
  },
  {
    id: "intel_xpu_native",
    title: "Intel Native torch.xpu Pack",
    detail: "PyTorch 2.16.0 native Windows torch.xpu (no EOL IPEX) + scikit-learn-intelex + WinML OpenVINO EP",
    size: "~2.2 GB",
  },
  {
    id: "cpu_burn_wgpu",
    title: "Universal CPU + Burn WGPU Pack",
    detail: "Rust Burn 0.22.1 (CubeCL Vulkan/DX12 + burn-flex CPU) + PyTorch 2.16.0 CPU for older laptops",
    size: "~950 MB",
  },
];

export function ProvisioningView() {
  const hardware = useAppStore((s) => s.hardware);
  const recommended = hardware?.recommendedProvisioningPack ?? "nvidia_cuda13";

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-white">First-Launch Hardware Provisioning Wizard</h1>
        <p className="text-sm text-slate-400">
          MLCraft ships as a slim 50–85 MB NSIS/WiX installer and downloads only the acceleration pack matching your DXGI hardware into{" "}
          <code className="text-cyan-300">%LOCALAPPDATA%\MLCraft\</code> (zero system PATH changes).
        </p>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        {PACKS.map((p) => {
          const isRec = p.id === recommended;
          return (
            <div
              key={p.id}
              className={`rounded-xl border p-4 transition ${
                isRec
                  ? "border-indigo-500/70 bg-indigo-500/10"
                  : "border-slate-800 bg-slate-900/70"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Package className={`h-4 w-4 ${isRec ? "text-indigo-300" : "text-slate-400"}`} />
                  <h2 className="text-sm font-semibold text-white">{p.title}</h2>
                </div>
                {isRec && (
                  <span className="flex items-center gap-1 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-medium text-emerald-300">
                    <CheckCircle2 className="h-3 w-3" /> Detected Match
                  </span>
                )}
              </div>
              <p className="mt-2 text-xs text-slate-300">{p.detail}</p>
              <div className="mt-4 flex items-center justify-between">
                <span className="flex items-center gap-1 text-xs text-slate-400">
                  <HardDrive className="h-3.5 w-3.5" /> {p.size}
                </span>
                <button
                  type="button"
                  className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium ${
                    isRec
                      ? "bg-indigo-600 text-white hover:bg-indigo-500"
                      : "border border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
                  }`}
                >
                  <Download className="h-3.5 w-3.5" /> Queue Pack
                </button>
              </div>
            </div>
          );
        })}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex items-start gap-3">
          <Usb className="mt-0.5 h-5 w-5 text-cyan-400" />
          <div>
            <h3 className="text-sm font-semibold text-white">Offline Classroom Lab Packager</h3>
            <p className="text-xs text-slate-400">
              Export a self-contained USB runtime pack for air-gapped school computer labs (`scripts/export-offline-lab-pack.ps1`).
            </p>
          </div>
        </div>
        <button
          type="button"
          className="rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 hover:bg-cyan-500/20"
        >
          Generate USB Manifest
        </button>
      </div>
    </div>
  );
}
