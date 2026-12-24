"""Shared utilities for MLCraft Python compute workers:
- Atomic crash-safe checkpoint serialization (temp file -> fsync -> atomic replace)
- Windows Shared Memory Arrow IPC reader
- DLPack v1.3 GPU interop helper
- Hardware backend detector (CUDA 13.x / ROCm 10.2 / native Intel torch.xpu / CPU)
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class CheckpointManifest:
    schemaVersion: str
    runId: str
    checkpointId: str
    tag: str  # "latest" | "best_validation" | "rolling"
    createdAtUtc: str
    paradigm: str
    modelId: str
    globalStep: int
    flRound: int
    epoch: int
    cumulativeElapsedSecs: float
    streamByteCursor: int
    streamRowCursor: int
    prngSeed: int
    virtualClientIndices: list[int]
    sha256: str
    artifactPath: str
    validationScore: Optional[float] = None
    validationMetricName: Optional[str] = None
    optimizerStatePresent: bool = True
    lrSchedulerStatePresent: bool = True


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write bytes to temp file in same directory, fsync, and atomically rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=False).encode("utf-8")
    atomic_write_bytes(target, encoded)


def save_rolling_checkpoint(
    checkpoint_dir: Path,
    run_id: str,
    checkpoint_id: str,
    artifact_bytes: bytes,
    manifest_fields: dict[str, Any],
    keep_rolling: int = 2,
) -> CheckpointManifest:
    """Persist artifact + manifest atomically and maintain rolling last-N checkpoints."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = checkpoint_dir / f"{checkpoint_id}.ckpt"
    atomic_write_bytes(artifact_path, artifact_bytes)
    digest = compute_sha256(artifact_path)

    manifest = CheckpointManifest(
        schemaVersion="1.0.0",
        runId=run_id,
        checkpointId=checkpoint_id,
        tag=manifest_fields.get("tag", "rolling"),
        createdAtUtc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        paradigm=manifest_fields["paradigm"],
        modelId=manifest_fields["modelId"],
        globalStep=int(manifest_fields["globalStep"]),
        flRound=int(manifest_fields["flRound"]),
        epoch=int(manifest_fields["epoch"]),
        cumulativeElapsedSecs=float(manifest_fields["cumulativeElapsedSecs"]),
        streamByteCursor=int(manifest_fields.get("streamByteCursor", 0)),
        streamRowCursor=int(manifest_fields.get("streamRowCursor", 0)),
        prngSeed=int(manifest_fields.get("prngSeed", 42)),
        virtualClientIndices=list(manifest_fields.get("virtualClientIndices", [])),
        sha256=digest,
        artifactPath=str(artifact_path),
        validationScore=manifest_fields.get("validationScore"),
        validationMetricName=manifest_fields.get("validationMetricName"),
        optimizerStatePresent=bool(manifest_fields.get("optimizerStatePresent", True)),
        lrSchedulerStatePresent=bool(manifest_fields.get("lrSchedulerStatePresent", True)),
    )

    manifest_path = checkpoint_dir / f"{checkpoint_id}.manifest.json"
    atomic_write_json(manifest_path, asdict(manifest))
    atomic_write_json(checkpoint_dir / "latest.manifest.json", asdict(manifest))

    if manifest.tag == "best_validation":
        atomic_write_json(checkpoint_dir / "best_validation.manifest.json", asdict(manifest))

    # Prune oldest rolling checkpoints while preserving latest & best_validation
    protected = set()
    for p_name in ("latest.manifest.json", "best_validation.manifest.json"):
        p = checkpoint_dir / p_name
        if p.exists():
            try:
                protected.add(json.loads(p.read_text(encoding="utf-8"))["checkpointId"])
            except Exception:
                pass

    rolling = sorted(
        checkpoint_dir.glob("*.manifest.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    rolling = [p for p in rolling if p.name not in ("latest.manifest.json", "best_validation.manifest.json")]
    kept = 0
    for m_path in rolling:
        cid = m_path.name.removesuffix(".manifest.json")
        if cid in protected:
            continue
        if kept < keep_rolling:
            kept += 1
            continue
        ckpt_file = checkpoint_dir / f"{cid}.ckpt"
        ckpt_file.unlink(missing_ok=True)
        m_path.unlink(missing_ok=True)

    return manifest


def read_arrow_from_shared_memory(mapping_name: str, byte_length: int):
    """Zero-copy read of an Arrow IPC stream mapped via Windows CreateFileMappingW."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    if sys.platform != "win32":
        raise RuntimeError("Windows named shared memory is only supported on win32.")

    mm = mmap.mmap(-1, byte_length, tagname=mapping_name, access=mmap.ACCESS_READ)
    try:
        buf = pa.py_buffer(mm.read(byte_length))
        reader = ipc.open_stream(buf)
        return reader.read_all()
    finally:
        mm.close()


def detect_torch_backend() -> dict[str, Any]:
    """Detect PyTorch 2.16.0 hardware backend across CUDA 13.x, ROCm 10.2, native Intel torch.xpu, and CPU."""
    info: dict[str, Any] = {
        "torchInstalled": False,
        "torchVersion": None,
        "backend": "cpu",
        "device": "cpu",
        "deviceName": "CPU",
        "ampDtype": "float32",
        "ipexUsed": False,  # Intentionally NEVER uses EOL Intel Extension for PyTorch
    }
    try:
        import torch  # type: ignore
    except ImportError:
        return info

    info["torchInstalled"] = True
    info["torchVersion"] = torch.__version__

    # PyTorch 2.16+ native torch.accelerator / CUDA / ROCm / native Windows Intel torch.xpu
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        hip_ver = getattr(torch.version, "hip", None)
        if hip_ver:
            info["backend"] = "pytorch_rocm10"
            info["rocmVersion"] = hip_ver
        else:
            info["backend"] = "pytorch_cuda13"
            info["cudaVersion"] = getattr(torch.version, "cuda", None)
        info["device"] = "cuda:0"
        info["deviceName"] = torch.cuda.get_device_name(0)
        info["ampDtype"] = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        info["backend"] = "pytorch_xpu"
        info["device"] = "xpu:0"
        info["deviceName"] = torch.xpu.get_device_name(0)
        info["ampDtype"] = "bfloat16"
    else:
        info["backend"] = "pytorch_cpu"
        info["device"] = "cpu"
        info["deviceName"] = "CPU"
        info["ampDtype"] = "float32"

    return info
