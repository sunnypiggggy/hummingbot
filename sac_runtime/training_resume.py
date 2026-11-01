"""Continue evaluation after a protocol tuple/JSON-list representation mismatch.

The original source bytes, financial rules, models and failed handoff log stay
unchanged. This adapter validates the complete JSON-normalized protocol before
calling the original, unmodified evaluation implementation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sac_runtime import training as original
from sac_runtime.data import load, now, sha, write_json
from sac_runtime.research import FEATURE_VERSION, FILTERS, SYMBOL


def checked_protocol(output, dataset):
    output = Path(output)
    _, manifest = load(dataset)
    spec = {"schema": "eth-fdusd-sac-research-v1", "symbol": SYMBOL, "quote": "FDUSD",
            "capital_quote": 200., "seeds": list(original.SEEDS), "primary_seed": 0,
            "primary_seed_fixed_before_training": True, "splits": original.SPLITS, "costs": original.COSTS,
            "hyperparameters": original.RECIPE, "timesteps": original.STEPS, "episode_days": 32,
            "feature_version": FEATURE_VERSION, "dataset_sha256": manifest["dataset_sha256"],
            "dataset_manifest_sha256": sha(Path(dataset) / "manifest.json"),
            "sources": {name: sha(original.ROOT / name) for name in original.SOURCE_FILES},
            "filter_assumptions": FILTERS, "historical_filter_reconstruction": False,
            "live_authorization": False, "fresh_blind_market_sample": False,
            "maker_annual_return": None,
            "maker_limitation": "No historical queue evidence; no K-line touch-equals-fill maker performance claim"}
    path = output / "protocol.json"
    actual = json.loads(path.read_text(encoding="utf-8"))
    receipt = json.loads((output / "protocol_receipt.json").read_text(encoding="utf-8"))
    if receipt["sha256"] != sha(path) or actual != json.loads(json.dumps(spec)):
        raise ValueError("Complete protocol/source/dataset identity changed; cannot resume evaluation")
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    checked_protocol(args.output, args.dataset)
    if not (args.output / "fit_complete.json").exists():
        raise RuntimeError("This adapter does not recover or restart partial training")
    receipt = {"at": now(), "adapter_sha256": sha(__file__),
               "original_training_sha256": sha(Path(original.__file__)),
               "protocol_sha256": sha(args.output / "protocol.json"),
               "models_retrained": 0, "financial_rules_changed": False,
               "reason": "Normalize in-memory split tuples to JSON arrays before exact protocol comparison"}
    write_json(args.output / "evaluation_handoff_adapter.json", receipt)
    original.frozen_protocol = checked_protocol
    original.evaluate(args.output, args.dataset, workers=args.workers)


if __name__ == "__main__":
    main()
