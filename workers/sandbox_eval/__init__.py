"""Sandboxed Evaluation & Security Auditor for untrusted external models.
Mandatory workflow for `.pkl` / `.joblib` files:
1. Scan bytecode statically using `fickling` and `picklescan` (plus built-in opcode scanner fallback).
2. Emit structured risk report flagging suspicious opcodes (`os.system`, `subprocess`, `eval`, network imports).
3. Enforce `weights_only=True` for `.pt` / `.pth` state dicts.
"""

from __future__ import annotations

import json
import pickletools
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DANGEROUS_MODULES = {
    "os", "posix", "nt", "subprocess", "shutil", "socket", "urllib",
    "http", "requests", "builtins", "importlib", "ctypes", "webbrowser",
    "ftplib", "smtplib", "multiprocessing",
}
DANGEROUS_NAMES = {
    "system", "popen", "exec", "eval", "compile", "__import__",
    "Popen", "run", "call", "check_output", "open", "unlink", "remove",
}


@dataclass
class PickleAuditReport:
    path: str
    safeToLoadInSandbox: bool
    riskLevel: str  # "low" | "medium" | "high" | "critical"
    suspiciousFindings: list[dict[str, str]]
    scannersUsed: list[str]
    requiresJobObjectSandbox: bool = True


def audit_pickle_file(file_path: str | Path) -> PickleAuditReport:
    path = Path(file_path)
    findings: list[dict[str, str]] = []
    scanners: list[str] = ["pickletools_static"]

    raw = path.read_bytes()
    # 1. Built-in pickletools disassembly audit (always available, executes zero code)
    try:
        prev_str = ""
        for opcode, arg, pos in pickletools.genops(raw):
            if opcode.name in ("GLOBAL", "STACK_GLOBAL", "INST"):
                token = str(arg) if arg is not None else prev_str
                parts = token.replace("\n", " ").split()
                for part in parts:
                    mod = part.split(".")[0]
                    if mod in DANGEROUS_MODULES or part in DANGEROUS_NAMES:
                        findings.append({
                            "scanner": "pickletools_static",
                            "opcode": opcode.name,
                            "symbol": token,
                            "reason": f"Potentially unsafe callable/module reference at byte offset {pos}.",
                        })
            elif opcode.name == "REDUCE":
                if any(f.get("opcode") in ("GLOBAL", "STACK_GLOBAL") for f in findings[-1:]):
                    findings.append({
                        "scanner": "pickletools_static",
                        "opcode": "REDUCE",
                        "symbol": prev_str,
                        "reason": "Dynamic callable execution detected right after flagged global import.",
                    })
            if isinstance(arg, str):
                prev_str = arg
    except Exception as exc:
        findings.append({
            "scanner": "pickletools_static",
            "opcode": "PARSE_ERROR",
            "symbol": type(exc).__name__,
            "reason": f"Could not cleanly disassemble pickle stream: {exc}",
        })

    # 2. Optional fickling scan
    try:
        from fickling.fickle import Pickled  # type: ignore
        scanners.append("fickling")
        pickled = Pickled.load(path.open("rb"))
        if hasattr(pickled, "properties") and not pickled.properties.get("is_likely_safe", True):
            findings.append({
                "scanner": "fickling",
                "opcode": "AST_CHECK",
                "symbol": "unsafe_ast",
                "reason": "fickling flagged this pickle AST as potentially unsafe.",
            })
    except ImportError:
        pass
    except Exception as exc:
        findings.append({
            "scanner": "fickling",
            "opcode": "SCAN_ERROR",
            "symbol": type(exc).__name__,
            "reason": str(exc),
        })

    # 3. Optional picklescan scan
    try:
        from picklescan.scanner import scan_file_path  # type: ignore
        scanners.append("picklescan")
        res = scan_file_path(str(path))
        if getattr(res, "infected_files", 0) > 0:
            for g in getattr(res, "globals", []):
                findings.append({
                    "scanner": "picklescan",
                    "opcode": "GLOBAL",
                    "symbol": f"{g.module}.{g.name}",
                    "reason": f"picklescan safety classification: {g.safety}",
                })
    except ImportError:
        pass
    except Exception as exc:
        findings.append({
            "scanner": "picklescan",
            "opcode": "SCAN_ERROR",
            "symbol": type(exc).__name__,
            "reason": str(exc),
        })

    if any(f["symbol"] in ("os.system", "subprocess", "eval", "exec") or "unsafe" in f["reason"].lower() for f in findings):
        risk = "critical"
    elif len(findings) >= 2:
        risk = "high"
    elif len(findings) == 1:
        risk = "medium"
    else:
        risk = "low"

    return PickleAuditReport(
        path=str(path),
        safeToLoadInSandbox=risk != "critical",
        riskLevel=risk,
        suspiciousFindings=findings,
        scannersUsed=scanners,
        requiresJobObjectSandbox=True,
    )


def inspect_pt_checkpoint(file_path: str | Path) -> dict[str, Any]:
    """Safely inspect .pt/.pth with mandatory weights_only=True."""
    import torch  # type: ignore

    path = Path(file_path)
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        return {
            "kind": "state_dict",
            "requiresArchitectureWizard": True,
            "numTensors": len(state),
            "sampleKeys": list(state.keys())[:20],
        }
    return {
        "kind": type(state).__name__,
        "requiresArchitectureWizard": False,
    }


def main() -> int:
    if len(sys.argv) < 3:
        print(json.dumps({"error": "Usage: python -m sandbox_eval audit <path>"}))
        return 2
    cmd, target = sys.argv[1], sys.argv[2]
    if cmd == "audit":
        report = audit_pickle_file(target)
        print(json.dumps(asdict(report), indent=2))
        return 0
    if cmd == "inspect_pt":
        print(json.dumps(inspect_pt_checkpoint(target), indent=2))
        return 0
    print(json.dumps({"error": f"Unknown command: {cmd}"}))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
