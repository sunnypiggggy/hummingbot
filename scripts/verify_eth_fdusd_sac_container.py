"""Run isolated container acceptance; never mounts credentials or production state."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
import shutil

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "hummingbot/sac-eth-fdusd:local"
BASE = "hummingbot/hummingbot:version-2.16.0@sha256:e222f070d42814013fb5ea7fe537926f790b259512950369da1e15a69dcbd38f"


def run(args, *, timeout=120):
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {args[:3]}\n{result.stderr[-3000:]}")
    return result.stdout.strip()


def validate_default():
    config = json.loads((ROOT / "conf/sac_eth_fdusd.json").read_text(encoding="utf-8"))
    if config["mode"] != "STOPPED" or config["allow_live"] is not False:
        raise ValueError("Container acceptance refuses an enabled configuration")
    if any(config.get(k) is not None for k in ("account_fingerprint", "shared_inventory_dir", "secret_file")):
        raise ValueError("Container acceptance refuses private-account bindings")
    compose = json.loads(run(["docker", "compose", "-f", "docker-compose.sac-eth-fdusd.yml", "config", "--format", "json"]))
    if set(compose["services"]) != {"sac-eth-fdusd"}:
        raise ValueError("Unexpected services in isolated Compose project")
    service = compose["services"]["sac-eth-fdusd"]
    if service.get("env_file") or service.get("secrets") or service.get("privileged"):
        raise ValueError("Default service must not receive credentials or elevated access")
    if service.get("ports"):
        raise ValueError("Default isolated service must not publish a host port")
    for item in service.get("volumes", []):
        if item["target"] not in {"/etc/sac/config.json", "/var/lib/sac", "/etc/sac/model"}:
            raise ValueError("Unexpected host/state mount")
        if item["target"] in {"/etc/sac/config.json", "/etc/sac/model"} and item.get("read_only") is not True:
            raise ValueError("Configuration and model must be mounted read-only")
    if not all(net.get("internal") is True for net in compose["networks"].values()):
        raise ValueError("Default Compose network must be internal")
    if BASE not in (ROOT / "Dockerfile.sac-eth-fdusd").read_text(encoding="utf-8"):
        raise ValueError("Reviewed content-addressed Hummingbot base changed")
    return config


def check(output, *, build=False, model_manifest=None, container_only=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if model_manifest is None and not container_only:
        candidate = ROOT / "results/backtests/eth_fdusd_sac_200_20261031/runtime_bundle/manifest.json"
        model_manifest = candidate if candidate.exists() else None
    receipt = {"collected_at": datetime.now(timezone.utc).isoformat(), "passed": False,
               "scope": "container_only" if container_only else "container_and_candidate_model",
               "oci_deployed": False, "real_orders_authorized": False, "base_image": BASE}
    if (output / "receipt.json").exists():
        attempts = output / "previous_attempts"
        attempts.mkdir(exist_ok=True)
        shutil.copy2(output / "receipt.json", attempts / (uuid.uuid4().hex + ".json"))
    (output / "receipt.json").write_text(json.dumps({**receipt, "running": True}, indent=2) + "\n", encoding="utf-8")
    name = "sac-isolated-acceptance-" + uuid.uuid4().hex[:10]
    started = False
    try:
        receipt["config"] = validate_default()
        if build:
            wheelhouse = ROOT / "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance/wheels"
            stage_receipt = wheelhouse / "receipt.json"
            if (not stage_receipt.exists() or json.loads(stage_receipt.read_text())["source_lock_sha256"]
                    != hashlib.sha256((ROOT / "docker/sac-cpu-requirements.lock").read_bytes()).hexdigest()):
                subprocess.run([sys.executable, "-u", "scripts/stage_sac_cpu_wheels.py"], cwd=ROOT, check=True, timeout=2400)
            staged = json.loads(stage_receipt.read_text())
            if hashlib.sha256((wheelhouse / "requirements.hashed.lock").read_bytes()).hexdigest() != staged["requirements_sha256"]:
                raise ValueError("Offline dependency hash lock changed")
            run([sys.executable, "scripts/verify_sac_build_context.py"], timeout=120)
            process = subprocess.run(["docker", "compose", "-f", "docker-compose.sac-eth-fdusd.yml", "build"],
                                     cwd=ROOT, stdout=(output / "build.log").open("w", encoding="utf-8"),
                                     stderr=subprocess.STDOUT, timeout=2400)
            if process.returncode:
                raise RuntimeError("Container build failed; inspect build.log")
        receipt["image"] = json.loads(run(["docker", "image", "inspect", IMAGE]))[0]["Id"]
        wheel_receipt = ROOT / "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance/wheels/receipt.json"
        if wheel_receipt.exists():
            receipt["offline_cpu_dependencies"] = json.loads(wheel_receipt.read_text())
        common = ["--network", "none", "--read-only", "--cap-drop", "ALL",
                  "--security-opt", "no-new-privileges:true", "--pids-limit", "256",
                  "--cpus", "2", "--memory", "2g", "--tmpfs", "/tmp:rw,nosuid,size=64m",
                  "--tmpfs", "/var/lib/sac:rw,nosuid,uid=10001,gid=10001,size=64m"]
        self_test = run(["docker", "run", "--rm", *common, IMAGE,
                         "--self-test", "--state-dir", "/var/lib/sac"], timeout=120)
        receipt["self_test"] = json.loads(self_test)
        if receipt["self_test"].get("passed") is not True:
            raise AssertionError("Container self-test did not pass")
        run(["docker", "run", "--detach", "--name", name, *common, IMAGE])
        started = True
        query = "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8780/status', timeout=2).read().decode())"
        status = None
        for _ in range(30):
            try:
                status = json.loads(run(["docker", "exec", name, "/opt/sac-venv/bin/python", "-c", query], timeout=5))
                break
            except (RuntimeError, subprocess.TimeoutExpired):
                time.sleep(1)
        if status is None:
            raise AssertionError("Stopped service failed to become observable")
        if status.get("mode") != "STOPPED":
            raise AssertionError("Service did not start stopped")
        if (status.get("private_requests") != 0 or status.get("economic_requests") != 0
                or any(status.get(k) for k in ("requested_enabled", "normal_orders_enabled", "account_funded",
                                               "protective_exit_authorized", "protective_exit_enabled"))):
            raise AssertionError("Default service performed or enabled private economic activity")
        receipt["status"] = status
        observed = json.loads(run(["docker", "inspect", name]))[0]
        host, runtime_config = observed["HostConfig"], observed["Config"]
        if (host["NetworkMode"] != "none" or not host["ReadonlyRootfs"] or host.get("Privileged")
                or runtime_config["User"] != "10001:10001"
                or any(item.get("Type") in {"bind", "volume"} for item in observed.get("Mounts", []))
                or "ALL" not in host.get("CapDrop", [])):
            raise AssertionError("Observed container isolation differs from the requested contract")
        env_keys = [item.split("=", 1)[0] for item in runtime_config.get("Env", [])]
        if any(any(token in key.upper() for token in ("API_KEY", "API_SECRET", "TOKEN", "PASSWORD")) for key in env_keys):
            raise AssertionError("Unexpected credential environment variable in the default image")
        receipt["isolation"] = {"network": host["NetworkMode"], "mounts": observed.get("Mounts", []),
                                  "rootfs_read_only": host["ReadonlyRootfs"], "cap_drop": host.get("CapDrop"),
                                  "security_opt": host.get("SecurityOpt"), "privileged": host.get("Privileged"),
                                  "user": runtime_config["User"], "entrypoint": runtime_config["Entrypoint"],
                                  "command": runtime_config["Cmd"], "environment_keys": env_keys}
        versions = "import json,sys,torch,stable_baselines3,numpy,pandas; print(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda, stable_baselines3=stable_baselines3.__version__, numpy=numpy.__version__,pandas=pandas.__version__)))"
        receipt["runtime"] = json.loads(run(["docker", "exec", name, "/opt/sac-venv/bin/python", "-c", versions]))
        if receipt["runtime"]["cuda"] is not None:
            raise AssertionError("Inference container unexpectedly includes CUDA")
        post_check = "import urllib.request,urllib.error; r=urllib.request.Request('http://127.0.0.1:8780/status',data=b'{}',method='POST');\ntry: urllib.request.urlopen(r); raise AssertionError('write HTTP accepted')\nexcept urllib.error.HTTPError as e: assert e.code==405; print('read-only')"
        receipt["read_only_http"] = run(["docker", "exec", name, "/opt/sac-venv/bin/python", "-c", post_check])
        native = "import asyncio\nfrom hummingbot.connector.exchange.binance.binance_exchange import BinanceExchange\nasync def smoke():\n c=BinanceExchange(binance_api_key='scenario-no-access',binance_api_secret='scenario-no-access',trading_pairs=['ETH-FDUSD'],trading_required=False,self_trade_prevention_mode='EXPIRE_TAKER')\n assert c._self_trade_prevention_mode=='EXPIRE_TAKER'\n print('compiled-connector-imported-with-fake-key-no-network')\nasyncio.run(smoke())"
        receipt["native_connector"] = run(["docker", "exec", name, "/opt/sac-venv/bin/python", "-c", native])
        source_paths = ["sac_runtime/" + name + ".py" for name in
                        ("__init__", "contracts", "ledger", "model", "execution", "broker", "control", "service")]
        source_paths += ["live_guard/account_inventory.py", "live_guard/shared_account_protocol.py", "live_guard/runtime_endpoints.py",
                         "hummingbot/connector/exchange/binance/binance_exchange.py", "conf/sac_eth_fdusd.json"]
        image_paths = {p: ("/etc/sac/config.json" if p == "conf/sac_eth_fdusd.json" else
                           ("/home/hummingbot/" if p.startswith("hummingbot/") else "/opt/sac-app/") + p)
                       for p in source_paths}
        source_code = "import hashlib,json,pathlib; paths=" + repr(image_paths) + "; print(json.dumps({p:hashlib.sha256(pathlib.Path(q).read_bytes()).hexdigest() for p,q in paths.items()}))"
        image_sources = json.loads(run(["docker", "exec", name, "/opt/sac-venv/bin/python", "-c", source_code]))
        local_sources = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in source_paths}
        if image_sources != local_sources:
            raise AssertionError("Loaded image sources differ from current reviewed files; rebuild")
        receipt["loaded_source_hashes"] = image_sources
        receipt["model_cpu_parity"] = {"verified": False, "reason": "No candidate bundle supplied"}
        if model_manifest:
            bundle = Path(model_manifest).resolve().parent
            parity_code = "import json,numpy as np,hashlib; from pathlib import Path; from sac_runtime.model import NativePolicy; p=NativePolicy('/etc/sac/model/manifest.json'); f=Path('/etc/sac/model/cpu_reference.json'); assert hashlib.sha256(f.read_bytes()).hexdigest()==p.manifest['cpu_reference_sha256']; r=json.loads(f.read_text()); assert r['model_sha256']==p.manifest['model_sha256']; n=r['actual_evaluation_observations']; assert type(n)is int and n>=100; assert len(r['observations'])==n+r['boundary_probes']; assert len(r['actions'])==len(r['observations']); a=np.array([p.predict(x) for x in r['observations']]); b=np.asarray(r['actions']).reshape(-1); err=float(np.max(np.abs(a-b))); assert err<=1e-6, (len(a),err); print(json.dumps(dict(verified=True,observations=len(a),actual_evaluation_observations=n,max_absolute_action_error=err,model_sha256=p.manifest['model_sha256'],cpu_reference_sha256=p.manifest['cpu_reference_sha256'])))"
            receipt["model_cpu_parity"] = json.loads(run([
                "docker", "run", "--rm", *common, "--mount",
                f"type=bind,source={bundle},target=/etc/sac/model,readonly",
                "--entrypoint", "/opt/sac-venv/bin/python", IMAGE, "-c", parity_code], timeout=120))
        receipt["container_passed"] = True
        if not container_only and not receipt["model_cpu_parity"]["verified"]:
            raise AssertionError("Core container passed; a verified candidate model is still required")
        receipt["passed"] = True
    except Exception as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
    finally:
        if started:
            try:
                run(["docker", "rm", "--force", name])
            except Exception as error:
                receipt["passed"] = False
                receipt["cleanup_error"] = f"{type(error).__name__}: {error}"
        receipt["source_hashes"] = {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
            for path in ("Dockerfile.sac-eth-fdusd", "docker/sac-cpu-requirements.lock",
                         "docker-compose.sac-eth-fdusd.yml", "conf/sac_eth_fdusd.json",
                         "Dockerfile.sac-eth-fdusd.dockerignore", "scripts/verify_eth_fdusd_sac_container.py",
                         "scripts/verify_sac_build_context.py", "scripts/stage_sac_cpu_wheels.py",
                         "scripts/pull_pinned_sac_base.py", "scripts/resume_sac_public_downloads.py")}
        hashed_lock = ROOT / "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance/wheels/requirements.hashed.lock"
        if hashed_lock.exists():
            receipt["offline_requirements_sha256"] = hashlib.sha256(hashed_lock.read_bytes()).hexdigest()
        (output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--model-manifest", type=Path, help="Optional real recent seed-0 bundle with cpu_reference.json")
    parser.add_argument("--container-only", action="store_true", help="Explicitly exclude candidate-model acceptance")
    parser.add_argument("--output", type=Path, default=ROOT / "results/backtests/eth_fdusd_sac_200_20261031/container_acceptance")
    args = parser.parse_args()
    receipt = check(args.output, build=args.build, model_manifest=args.model_manifest, container_only=args.container_only)
    print(json.dumps({"passed": receipt["passed"], "receipt": str(args.output / "receipt.json"),
                      "error": receipt.get("error")}, ensure_ascii=False))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
