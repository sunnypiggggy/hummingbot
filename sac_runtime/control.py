"""Local, explicit control inbox. The HTTP service never accepts mutations."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import uuid

from .contracts import RuntimeConfig, digest
from .ledger import Ledger
from .model import validate_manifest
from .service import RuntimeService, write_json


def submit_request(state_dir, command, *, config=None, acknowledge=None):
    root = Path(state_dir)
    request = {"request_id": uuid.uuid4().hex, "created_at": time.time(), "command": command,
               "acknowledge": acknowledge}
    if command in {"arm", "recover"}:
        if config is None or config.mode != "LIVE" or not config.allow_live:
            raise ValueError("Explicit LIVE configuration and allow_live are both required")
        expected = "RECOVER_SAC_ETH_FDUSD_OWN_ORDERS" if command == "recover" else "ARM_ETH_FDUSD_200"
        if acknowledge != expected:
            raise ValueError("Use the explicit ETH-FDUSD 200 FDUSD acknowledgement")
        model = validate_manifest(config.model_manifest) if command == "arm" else None
        request.update(config_sha256=digest(asdict(config)), account_fingerprint=config.account_fingerprint,
                       model_sha256=model["model_sha256"] if model else None)
    elif command == "reset-risk" and acknowledge != "I_REVIEWED_SAC_ETH_FDUSD_RISK":
        raise ValueError("Explicit risk review acknowledgement required")
    if command not in {"arm", "recover", "pause", "reset-risk"}:
        raise ValueError("Unknown control command")
    write_json(root / "control_request.json", request)
    if os.name != "nt":
        os.chmod(root / "control_request.json", 0o600)
    return request


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--config")
    parser.add_argument("--acknowledge")
    parser.add_argument("command", choices=("status", "check", "pause", "arm", "recover", "reset-risk"))
    parser.add_argument("--wait", type=float, default=35)
    args = parser.parse_args(argv)
    config = RuntimeConfig.from_mapping(json.loads(Path(args.config).read_text(encoding="utf-8-sig"))) if args.config else RuntimeConfig()
    if args.command == "status":
        ledger = Ledger(args.state_dir, account_fingerprint=config.account_fingerprint or "UNBOUND")
        print(json.dumps(ledger.status(), ensure_ascii=False, default=str))
        return 0
    if args.command == "check":
        # Readiness check does not open a secret or a private exchange client.
        reasons = []
        if config.model_manifest:
            try:
                validate_manifest(config.model_manifest)
            except Exception as error:
                reasons.append(type(error).__name__)
        else:
            reasons.append("MODEL_NOT_AVAILABLE")
        if not config.allow_live or config.mode != "LIVE":
            reasons.append("LIVE_NOT_ENABLED_IN_CONFIG")
        if not config.account_fingerprint or not config.secret_file or not config.shared_inventory_dir:
            reasons.append("ACCOUNT_OR_SHARED_INVENTORY_NOT_CONFIGURED")
        if not config.expected_grid_generation or not config.expected_grid_hook_sha256:
            reasons.append("GRID_LOADED_GENERATION_NOT_PINNED")
        print(json.dumps({"ready": False, "offline_ready": not reasons, "ready_for_orders": False,
                          "checks": reasons, "private_requests": 0,
                          "note": "Live account, zero fees and Guard ownership are checked only during explicit arm."}))
        return 0 if not reasons else 2
    request = submit_request(args.state_dir, args.command, config=config, acknowledge=args.acknowledge)
    deadline = time.time() + args.wait
    receipt_path = Path(args.state_dir) / "control_receipt.json"
    while time.time() < deadline:
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt.get("request_id") == request["request_id"]:
                print(json.dumps(receipt, ensure_ascii=False))
                return 0 if receipt.get("accepted") else 2
        time.sleep(.2)
    print(json.dumps({"accepted": False, "request_id": request["request_id"], "reason": "NO_SERVICE_RECEIPT"}))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
