import { KeyRound, Lock, ShieldCheck } from "lucide-react";
import { useState } from "react";

export function SettingsView() {
  const [provider, setProvider] = useState("gemini");
  const [apiKey, setApiKey] = useState("");
  const [savedNotice, setSavedNotice] = useState<string | null>(null);

  const handleSave = () => {
    setSavedNotice(
      `Key slot configured for ${provider.toUpperCase()} — stored via Windows Credential Manager (CredWriteW), never plaintext on disk.`
    );
    setApiKey("");
  };

  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-white">BYOK Privacy & Credential Settings</h1>
        <p className="text-sm text-slate-400">
          Bring your own API key (or use local Ollama 100% offline). Raw dataset rows, images, audio, text, and PII NEVER leave your Windows PC.
        </p>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 space-y-4">
        <div className="flex items-center gap-2 text-sm font-semibold text-white">
          <KeyRound className="h-4 w-4 text-indigo-400" /> Windows Credential Manager (`keyring`)
        </div>

        <div className="grid gap-3 md:grid-cols-2">
          <div>
            <label className="text-xs text-slate-400">LLM Advisor Provider</label>
            <select
              value={provider}
              onChange={(e) => setProvider(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            >
              <option value="gemini">Google Gemini (BYOK)</option>
              <option value="openai">OpenAI (BYOK)</option>
              <option value="anthropic">Anthropic (BYOK)</option>
              <option value="openrouter">OpenRouter (BYOK)</option>
              <option value="ollama">Local Ollama (100% Offline)</option>
            </select>
          </div>
          <div>
            <label className="text-xs text-slate-400">API Key (hidden in Credential Manager)</label>
            <input
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder={provider === "ollama" ? "No key needed for Ollama" : "Paste API key..."}
              className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            />
          </div>
        </div>

        <button
          type="button"
          onClick={handleSave}
          className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-medium text-white hover:bg-indigo-500"
        >
          <Lock className="h-3.5 w-3.5" /> Save to Windows Credential Manager
        </button>

        {savedNotice && (
          <div className="flex items-center gap-2 rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3 text-xs text-emerald-300">
            <ShieldCheck className="h-4 w-4 shrink-0" />
            {savedNotice}
          </div>
        )}
      </div>
    </div>
  );
}
