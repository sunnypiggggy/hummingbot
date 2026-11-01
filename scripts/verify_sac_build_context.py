"""Test Docker ignore rules on synthetic canaries, never on production files."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import uuid

ROOT = Path(__file__).resolve().parents[1]


def verify(output=None):
    root = Path(output or ROOT / "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance/context_audit")
    attempt = root / uuid.uuid4().hex[:12]
    context, exported = attempt / "fixture", attempt / "exported"
    context.mkdir(parents=True, exist_ok=False)
    wheels = "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance/wheels/"
    allowed = ["Dockerfile.sac-eth-fdusd", "docker/sac-cpu-requirements.lock", "conf/sac_eth_fdusd.json",
               "sac_runtime/ledger.py", "live_guard/account_inventory.py", "live_guard/shared_account_protocol.py",
               "live_guard/runtime_endpoints.py", "hummingbot/connector/exchange/binance/binance_exchange.py",
               wheels + "torch-dummy.whl", wheels + "requirements.hashed.lock"]
    denied = [".env", "conf/connectors/secret.yml", "conf/private.json", "live_guard/private.env",
              "results/private.sqlite", "results/backtests/other-study/model.zip",
              wheels + "raw.part0", wheels + "private.sqlite", "sac_runtime/private.env",
              "sac_runtime/unrelated.py",
              "sac_runtime/__pycache__/private.pyc", "docker/unrelated.env"]
    for item in allowed + denied:
        path = context / item
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("SYNTHETIC_TEST_CANARY\n", encoding="utf-8")
    (context / "Dockerfile.sac-eth-fdusd").write_text("FROM scratch\nCOPY . /\n")
    ignore = (ROOT / "Dockerfile.sac-eth-fdusd.dockerignore").read_bytes()
    (context / "Dockerfile.sac-eth-fdusd.dockerignore").write_bytes(ignore)
    process = subprocess.run(["docker", "build", "--progress=plain", "--output", f"type=local,dest={exported}",
                              "--file", str(context / "Dockerfile.sac-eth-fdusd"), str(context)],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
    (attempt / "build.log").write_text(process.stdout + process.stderr)
    actual = sorted(path.relative_to(exported).as_posix() for path in exported.rglob("*") if path.is_file())
    receipt = {"at": datetime.now(timezone.utc).isoformat(), "passed": process.returncode == 0 and set(actual) == set(allowed),
               "synthetic_only": True, "production_data_sent": False,
               "ignore_sha256": hashlib.sha256(ignore).hexdigest(), "allowed": allowed, "denied": denied,
               "actual_files": actual, "unexpected": sorted(set(actual) - set(allowed)),
               "missing": sorted(set(allowed) - set(actual)), "attempt": str(attempt)}
    root.mkdir(parents=True, exist_ok=True)
    (root / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return receipt


if __name__ == "__main__":
    raise SystemExit(0 if verify()["passed"] else 1)
