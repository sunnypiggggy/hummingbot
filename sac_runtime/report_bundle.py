"""Derive a runtime-bound candidate without rewriting research artifacts."""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import shutil

from sac_runtime.data import sha, write_json, now
from sac_runtime.model import feature_code_sha256, validate_manifest
from sac_runtime.report_audit import read


def audited_feature_hash(source):
    text = Path(source).read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.splitlines(keepends=True)
    nodes = {node.name: node for node in ast.parse(text).body if isinstance(node, ast.FunctionDef)}
    def function(name):
        node = nodes[name]
        return "".join(lines[node.lineno-1:node.end_lineno]).rstrip("\n") + "\n"
    return hashlib.sha256((function("market_features") + "\n" + function("daily_features")).encode()).hexdigest()


def build_runtime_bundle(root):
    root = Path(root).resolve()
    study = root / "models/recent/seed0"
    original = read(study / "manifest.json")
    audit = read(root / "runtime_action_audit.json")
    audited_source = root / "audited_runtime_model.py"
    if not audit["passed"] or sha(audited_source) != audit["runtime_feature_source_sha256"]:
        raise ValueError("Audited runtime feature source bytes are missing or changed")
    source_hash = audited_feature_hash(audited_source)
    if source_hash != feature_code_sha256():
        raise ValueError("Actual runtime features differ from the code whose financial observations were checked")
    validate_manifest(study / "manifest.json", require_runtime_binding=False)
    reference = read(study / "cpu_reference.json")
    if reference["actual_evaluation_observations"] < 100 or reference["model_sha256"] != original["model_sha256"]:
        raise ValueError("At least100 actual evaluation observations from this exact model required")
    bundle = root / "runtime_bundle"
    bundle.mkdir(exist_ok=False)
    files = {study / "model.zip": bundle / "model.zip", study / "cpu_reference.json": bundle / "cpu_reference.json",
             Path(__file__).with_name("research.py"): bundle / "training_features.py",
             root / "runtime_action_audit.json": bundle / "runtime_action_audit.json",
             audited_source: bundle / "audited_runtime_model.py"}
    for source, target in files.items():
        shutil.copyfile(source, target)
    manifest = {**original, "runtime_feature_code_sha256": source_hash,
                "feature_source_file": "training_features.py",
                "research_manifest_sha256": sha(study / "manifest.json"),
                "runtime_action_audit_file": "runtime_action_audit.json",
                "runtime_action_audit_sha256": sha(bundle / "runtime_action_audit.json"),
                "cpu_reference_file": "cpu_reference.json", "cpu_reference_sha256": sha(bundle / "cpu_reference.json"),
                "derived_at": now(), "original_model_weights_changed": False, "live_authorization": False}
    write_json(bundle / "manifest.json", manifest)
    validate_manifest(bundle / "manifest.json")
    write_json(bundle / "source_binding_audit.json", {"at": now(), "passed": True,
        "audited_runtime_source_sha256": sha(audited_source), "runtime_feature_code_sha256": source_hash,
        "runtime_action_audit_sha256": sha(root / "runtime_action_audit.json"),
        "research_manifest_sha256": manifest["research_manifest_sha256"],
        "model_sha256": original["model_sha256"], "derived_manifest_sha256": sha(bundle / "manifest.json"),
        "research_artifacts_rewritten": False, "live_authorization": False})
    return bundle
