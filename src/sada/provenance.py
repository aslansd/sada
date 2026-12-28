from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from sada import __version__


def _canonical_hash(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_provenance_receipt(
    run_kind: str,
    scenario_id: str,
    policy_name: str,
    code_sha256: str,
    metrics: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create a cryptographic, daftar-compatible scientific provenance receipt."""
    body: Dict[str, Any] = {
        "schema": "turan-cybernetics.daftar.receipt/v1",
        "tool": "sada-mri",
        "tool_version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_kind": run_kind,
        "scenario_id": scenario_id,
        "policy_name": policy_name,
        "code_sha256": code_sha256,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "metrics": metrics,
        "extra": extra or {},
    }
    body["receipt_sha256"] = _canonical_hash(body)
    return body


def record_provenance_receipt(
    receipt: Dict[str, Any],
    ledger_path: Path | str = Path("runs/sada_provenance.jsonl"),
) -> Dict[str, Any]:
    """Persist receipt to a daftar-compatible JSONL ledger (and invoke `daftar` hook if installed)."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(receipt, sort_keys=True, default=str) + "\n")

    daftar_attached = False
    try:
        import daftar  # type: ignore  # pragma: no cover

        if hasattr(daftar, "log_receipt"):
            daftar.log_receipt(receipt)
            daftar_attached = True
    except Exception:
        daftar_attached = False

    return {
        "ledger_path": str(path),
        "receipt_sha256": receipt["receipt_sha256"],
        "daftar_native": daftar_attached,
        "recorded_at_epoch": round(time.time(), 3),
    }
