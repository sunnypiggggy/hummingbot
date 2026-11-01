"""Run isolated ETHFDUSD SAC research; no credentials or real-order endpoints."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sac_runtime import training
from sac_runtime.training_resume import checked_protocol
from sac_runtime.data import now, sha, write_json

_original_protocol = training.frozen_protocol


def compatible_protocol(output, dataset):
    """Normalize JSON tuple/list types without changing frozen learner sources."""
    path = Path(output) / "protocol.json"
    spec = checked_protocol(output, dataset) if path.exists() else _original_protocol(output, dataset)
    write_json(Path(output) / "runner_compatibility.json", {
        "at": now(), "runner_sha256": sha(__file__),
        "adapter_sha256": sha(ROOT / "sac_runtime/training_resume.py"),
        "protocol_sha256": sha(path), "financial_rules_changed": False,
        "reason": "Exact JSON-normalized protocol comparison; preserve original research sources"})
    return spec

if __name__ == "__main__":
    training.frozen_protocol = compatible_protocol
    training.main()
