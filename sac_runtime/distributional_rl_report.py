"""Source-bound DSAC-T/REDQ/SAC report; all finance requires the final audit.

This authoring module is deliberately outside the frozen learning package. It
imports no learner, never opens a checkpoint, and cannot run an exchange order.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics


GROUPS = ("sac", "dsact", "redq")
LABELS = {"sac": "原SAC", "dsact": "DSAC-T", "redq": "REDQ"}
SHORT = {"sac": "原SAC", "dsact": "DSAC-T", "redq": "REDQ"}
COSTS = {"base": {"fee": .001, "slippage": .0002}, "stress": {"fee": .002, "slippage": .0005}}
SPLITS = {"train": ["2020-01-01T00:00:00Z", "2025-01-01T00:00:00Z"],
          "validation": ["2025-01-01T00:00:00Z", "2025-10-23T00:00:00Z"],
          "evaluation": ["2025-10-23T00:00:00Z", "2026-10-23T00:00:00Z"]}
WSL_NODE = "/mnt/c/Users/sunny/.cache/codex-research-tools/btceth-rl-20261029/node-v24.19.0-linux-x64/bin/node"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value), "Missing/nonfinite performance is not zero")
    return float(value)


def close(a, b, label):
    require(math.isclose(number(a), number(b), rel_tol=2e-9, abs_tol=2e-9), label + " does not reconcile")


def quantile(values, probability):
    ordered = sorted(number(x) for x in values)
    require(bool(ordered), "Nonempty distribution required")
    at = (len(ordered) - 1) * probability
    before = int(at)
    return ordered[before] + (ordered[min(before + 1, len(ordered) - 1)] - ordered[before]) * (at - before)


def distribution(values):
    values = [number(x) for x in values]
    require(len(values) == 30, "All30 fixed seeds required; incomplete outcomes cannot be ranked")
    return {"median": statistics.median(values), "p10": quantile(values, .1), "p05": quantile(values, .05),
            "q1": quantile(values, .25), "q3": quantile(values, .75), "p90": quantile(values, .9),
            "min": min(values), "max": max(values), "mean": statistics.fmean(values),
            "sample_std": statistics.stdev(values), "iqr": quantile(values, .75) - quantile(values, .25),
            "bottom3_mean": statistics.fmean(sorted(values)[:3])}


def progress_steps(record):
    """Normalize only collector counts, never a training or financial result."""
    if record is None:
        return None
    counters = record.get("counters", {})
    candidates = [record.get(key) for key in ("environment_steps", "actual_steps", "global_environment_steps")]
    candidates.append(counters.get("environment_steps"))
    value = next((value for value in candidates if value is not None), None)
    require(isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 32768,
            "A progress record needs an actual integer environment-step count")
    require(all(candidate is None or candidate == value for candidate in candidates), "Progress count fields disagree")
    return value


def parse_progress(raw):
    """Read a JSON snapshot or the last whole JSONL record during an append.

    The raw bytes are kept as the evidence identity, including any captured
    terminal partial line. Corruption inside a completed log is not skipped.
    """
    text = raw.decode("utf-8-sig")
    if not text.strip():
        return None, {"format": "empty", "complete_records": 0, "trailing_partial_line": False}
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        record = None
    if record is not None:
        require(isinstance(record, dict), "Progress must be a JSON object")
        progress_steps(record)
        return record, {"format": "json", "complete_records": 1, "trailing_partial_line": False}
    records, partial = [], False
    lines = text.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            if index == len(lines) - 1 and not line.endswith(("\n", "\r")):
                partial = True
                break
            raise ValueError("Corrupted completed JSONL progress record") from error
        require(isinstance(value, dict), "Every progress record must be an object")
        count = progress_steps(value)
        require(not records or count >= progress_steps(records[-1]), "Progress collector count regressed")
        records.append(value)
    require(bool(records) or partial, "Progress has no complete JSON or JSONL record")
    return (records[-1] if records else None), {"format": "jsonl", "complete_records": len(records), "trailing_partial_line": partial}


class Inputs:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}
        self.accepted_audits = {}
        self.progress_captures = {}
        self.export_manifest = None
        self.source_capture_at_utc = None
        self.capture_source_files = []

    def path(self, relative):
        result = (self.root / relative).resolve()
        require(result.is_relative_to(self.root), "Report may only consume this task's copied evidence")
        return result

    def record(self, relative, expected=None):
        path = self.path(relative)
        value = sha(path)
        require(expected is None or value == expected, "Audit-bound source changed: " + str(relative))
        self.files[str(path)] = value
        return value

    def load(self, relative, expected=None):
        self.record(relative, expected)
        return read(self.path(relative))

    def load_progress(self, relative):
        path = self.path(relative)
        # Hash and parse the same one-time byte capture while the writer may
        # continue appending. A second file read could describe another point.
        raw = path.read_bytes()
        collected = datetime.now(timezone.utc).isoformat()
        value = hashlib.sha256(raw).hexdigest()
        self.files[str(path)] = value
        record, metadata = parse_progress(raw)
        remote = None
        if self.export_manifest is not None:
            exported = self.export_manifest["files"].get(Path(relative).as_posix())
            require(exported is not None and exported["sha256"] == value, "Progress differs from its read-only exported capture")
            remote = exported["captured_at_utc"]
        capture = {**metadata, "source": str(path), "source_sha256": value, "source_bytes": len(raw),
                   "latest_record_at_utc": (record.get("at") or record.get("at_utc")) if record else None,
                   "environment_steps": progress_steps(record), "collected_at_utc": remote or collected,
                   "local_read_at_utc": collected, "exported_capture": remote is not None}
        self.progress_captures[Path(relative).as_posix()] = capture
        return record, capture


def capture_context(inputs):
    """Prefer the latest completed import's immutable remote capture manifest."""
    receipts = []
    for path in inputs.root.glob("capture_imports/*/complete.json"):
        relative = path.relative_to(inputs.root).as_posix()
        row = inputs.load(relative)
        require(row.get("import_complete") is True and row.get("verified") is True
                and Path(row["destination"]).resolve() == inputs.root,
                "Import receipt does not certify this local mirror")
        stamp = datetime.fromisoformat(row["completed_at_utc"].replace("Z", "+00:00"))
        require(stamp.tzinfo is not None, "Import completion needs a timezone")
        receipts.append((stamp, relative, row))
    if receipts:
        _, receipt_path, receipt = max(receipts, key=lambda item: (item[0], item[1]))
        schema = receipt["capture_schema"]
        require(schema in ("eth-distributional-rl-progress-capture-v1", "eth-distributional-rl-full-export-v1"),
                "Unknown completed capture schema")
        filename = "progress_export_manifest.json" if schema.endswith("progress-capture-v1") else "full_export_manifest.json"
        relative = (Path(receipt_path).parent / filename).as_posix()
        manifest = inputs.load(relative)
        require(manifest["schema"] == schema, "Import/capture schema differs")
        inputs.capture_source_files = [receipt_path, relative]
        inputs.source_capture_at_utc = manifest["completed_at_utc"]
        if filename == "progress_export_manifest.json":
            inputs.export_manifest = manifest
    elif inputs.path("progress_export_manifest.json").exists():
        inputs.export_manifest = inputs.load("progress_export_manifest.json")
        inputs.source_capture_at_utc = inputs.export_manifest["completed_at_utc"]
        inputs.capture_source_files = ["progress_export_manifest.json"]
    if inputs.export_manifest is not None:
        require(inputs.export_manifest.get("financial_summaries_read") is False,
                "A progress-only export cannot contain parsed financial results")


def fixed_protocol(inputs):
    if not inputs.path("protocol.json").is_file():
        return None
    p = inputs.load("protocol.json")
    receipt = inputs.load("protocol_receipt.json")
    require(receipt["sha256"] == inputs.files[str(inputs.path("protocol.json"))], "Protocol receipt changed")
    require(p["schema"] == "ethusdt-dsact-redq-fixed-recipes-v1", "Wrong distributional research identity")
    require(p["role"] == "formal30seed_fixed_recipe_comparison", "Technical probes are not formal trading results")
    require(p["groups"] == list(GROUPS) and p["seeds"] == list(range(30)) and p["steps"] == 32768, "Wrong model population or final budget")
    require(p["new_groups"] == ["dsact", "redq"], "Wrong new-model population")
    require(p["symbol"] == "ETHUSDT" and p["capital"] == 10000 and p["costs"] == COSTS, "Wrong economic comparison")
    require(p["protective_stop"] is False and p["filters_enabled"] is False and p["seed_selection"] is False and p["parameter_search"] is False, "Wrong scope or retrospective selection")
    require(p["test_year_already_observed"] is True and p["fresh_holdout"] is False, "Do not relabel an observed year as fresh holdout")
    for key, bounds in SPLITS.items():
        require(p[key] == bounds, "Changed data split: " + key)
    return p


def model_set_hash(inputs, p):
    return digest({f"{g}/seed{s}": inputs.record(f"models/{g}/seed{s}/manifest.json") for g in p["groups"] for s in p["seeds"]})


def audit_gate(inputs, p, phase):
    """Verify the complete receipt chain before parsing any financial summary."""
    require(p is not None, "No frozen formal protocol")
    # A single snapshot reuses its just-verified immutable receipt chain. Avoid
    # re-reading every multi-GB replay checkpoint for each downstream gate.
    if phase in inputs.accepted_audits:
        return inputs.accepted_audits[phase]
    filename = f"independent_{phase}_audit.json"
    result = inputs.load(filename)
    require(result.get("passed") is True, "Independent audit has not passed: " + phase)
    require(result.get("phase") == phase and result.get("independent_implementation") is True, "Wrong independent audit phase/identity")
    require(result["protocol_sha256"] == inputs.record("protocol.json"), "Audit binds another protocol")
    require(isinstance(result.get("bound_files_sha256"), dict) and bool(result["bound_files_sha256"]), "Independent audit lacks bound inputs")
    for relative, expected in result.get("bound_files_sha256", {}).items():
        inputs.record(relative, expected)
    require(result["model_set_sha256"] == model_set_hash(inputs, p), "Audited model set changed")
    if phase == "training":
        require(result["fit_complete_sha256"] == inputs.record("fit_complete.json"), "Training completion changed")
    else:
        audit_gate(inputs, p, "training")
        require(result["training_audit_sha256"] == inputs.record("independent_training_audit.json"), "Training audit changed")
        window = "evaluation" if phase == "final" else "validation"
        require(result[window + "_summary_sha256"] == inputs.record(window + "_summary.json"), "Financial summary changed after audit")
        if phase == "final":
            audit_gate(inputs, p, "validation")
            require(result["validation_audit_sha256"] == inputs.record("independent_validation_audit.json"), "Validation audit changed")
    inputs.accepted_audits[phase] = result
    return result


def profiles(p):
    descriptions = {
        "sac": "复用原SB3 SAC的30份最终模型；不重新挑seed。",
        "dsact": "DSAC-T三项改进机制的固定配方适配；共享13维输入和128×128网络，不等同作者默认任务与全部超参数。critic每步更新，actor与温度延迟两步。",
        "redq": "REDQ保留10个独立Q、随机2个target取最小、UTD20与actor延迟20；每环境步20轮joint-Q、一次actor/温度更新。128×128网络等共享参数为研究适配，保留首20轮有效α=.2。"}
    budgets = {"sac": (32256, 32256, None), "dsact": (32256, 16128, None), "redq": (645120, 32256, 6451200)}
    rows = []
    for g in GROUPS:
        recipe = p["recipes"].get(g) if p else None
        parameters = recipe.get("parameters", {}) if recipe else {}
        rows.append({"group": g, "label": LABELS[g], "short": SHORT[g], "implementation": descriptions[g],
                     "recipe_frozen": p is not None, "target_environment_steps": 32768,
                     "planned_joint_critic_steps": budgets[g][0], "planned_actor_steps": budgets[g][1],
                     "planned_individual_critic_steps": budgets[g][2],
                     "parameters": parameters, "recipe": recipe,
                     "target_entropy": parameters.get("target_entropy", -1. if g == "sac" and p else None),
                     "learning_rate": parameters.get("learning_rate"), "gamma": parameters.get("gamma"),
                     "replay_ratio": parameters.get("replay_ratio", parameters.get("gradient_steps")),
                     "checkpoint_policy": "固定最终32768环境步；不按验证/年度收益挑checkpoint或seed"})
    return rows


def actual_models(inputs, p):
    rows, progress = [], []
    for g in GROUPS:
        ready = running = 0
        completed_steps = 0
        captures = []
        for seed in range(30):
            prefix = f"models/{g}/seed{seed}/"
            folder = inputs.path(prefix)
            if not folder.exists():
                continue
            manifest_path = folder / "manifest.json"
            complete = folder / "complete.json"
            baseline_ready = g == "sac" and manifest_path.exists() and (folder / "record.json").exists()
            if complete.exists() or baseline_ready:
                manifest = inputs.load(prefix + "manifest.json")
                if complete.exists():
                    mark = inputs.load(prefix + "complete.json")
                    require(mark.get("passed") is True, "Failed model is not complete")
                    require(mark["manifest_sha256"] == inputs.record(prefix + "manifest.json"), "Model completion no longer binds manifest")
                execution = inputs.load(prefix + "execution.json") if (folder / "execution.json").exists() else {}
                record_name = "record.json" if g == "sac" else "training_record.json"
                record = inputs.load(prefix + record_name) if (folder / record_name).exists() else {}
                counters = execution.get("counters", record.get("counters", {}))
                optimizer_steps = counters.get("optimizer_steps", {})
                capacity = manifest.get("actual_network_capacity", {})
                nsteps = counters.get("environment_steps", record.get("steps", manifest.get("steps")))
                elapsed = execution.get("elapsed_seconds") if g != "sac" else None
                elapsed_scope = "current study actual training and checkpoint certification" if g != "sac" else "historical training time unavailable; import/certification duration excluded"
                if g == "sac" and (folder / "original_record.json").exists():
                    original = inputs.load(prefix + "original_record.json")
                    elapsed = original.get("training", {}).get("elapsed_seconds")
                    elapsed_scope = "original_record.training.elapsed_seconds; import/certification duration excluded"
                rows.append({"key": g + ":" + str(seed), "group": g, "label": LABELS[g], "seed": seed,
                             "environment_steps": nsteps, "gradient_update_rounds": counters.get("gradient_update_rounds", counters.get("training_steps")),
                             "critic_optimizer_steps": counters.get("critic_optimizer_steps", optimizer_steps.get("critic", counters.get("critic_updates"))),
                             "individual_critic_optimizer_steps": counters.get("individual_critic_optimizer_steps"),
                             "entropy_optimizer_steps": counters.get("entropy_optimizer_steps", optimizer_steps.get("entropy")),
                             "actor_optimizer_steps": counters.get("actor_optimizer_steps", optimizer_steps.get("actor", counters.get("actor_updates"))),
                             "elapsed_seconds": elapsed, "elapsed_scope": elapsed_scope, "new_training": g != "sac", "counters": counters,
                             "parameters": manifest.get("parameters", record.get("parameters")),
                             "named_network_parameters": capacity.get("named_network_parameters"),
                             "stored_network_parameters": capacity.get("unique_network_parameters_including_targets_and_snapshots"),
                             "capacity_scope": capacity.get("scope"), "manifest_sha256": inputs.record(prefix + "manifest.json")})
                ready += 1
                completed_steps += int(nsteps or 0)
            elif (folder / "progress.json").exists():
                state, captured = inputs.load_progress(prefix + "progress.json")
                captures.append({"seed": seed, **captured})
                completed_steps += progress_steps(state) or 0
                running += 1
        progress.append({"group": g, "label": LABELS[g], "completed_models": ready, "target_models": 30,
                         "models_with_progress": running, "recorded_environment_steps": completed_steps,
                         "latest_record_at_utc": max((x["latest_record_at_utc"] for x in captures if x["latest_record_at_utc"]), default=None),
                         "collected_at_utc": max((x["collected_at_utc"] for x in captures), default=None), "progress_captures": captures,
                         "net_return": None, "max_drawdown": None, "status": "原模型复用" if g == "sac" else "已完成" if ready == 30 else "训练中" if running else "等待训练"})
    return rows, progress


def financial_rows(inputs, window, audit):
    raw = inputs.load(window + "_summary.json")  # Call only after audit_gate succeeds.
    expected = {(g, seed, cost) for g in GROUPS for seed in range(30) for cost in COSTS}
    require(len(raw) == 180, "Each audited window requires180 complete accounts")
    indexed = {(r.get("group") or r.get("strategy") or r.get("algorithm"), r["seed"], r["scenario"]): r for r in raw}
    require(set(indexed) == expected, "Missing, duplicate or selected seed outcomes")
    independently = {r["run_id"]: r for r in audit["accounts"]}
    require(len(independently) == 180, "Independent auditor must cover all180 accounts")
    output, slices = [], []
    for (g, seed, cost), row in sorted(indexed.items()):
        run_id = f"{g}__seed{seed}__{window}__{cost}"
        rebuilt = independently[run_id]
        for metric in ("net_return", "max_drawdown", "final_equity", "fees", "fills"):
            close(row[metric], rebuilt["summary"][metric], "Audit/summary " + metric)
        stability = rebuilt.get("stability")
        require(isinstance(stability, dict), "Final report needs audited path/activity diagnostics")
        result = {**row, **stability, "run_id": run_id, "key": run_id, "group": g, "seed": seed,
                  "cost": cost, "window": window, "label": LABELS[g], "short": SHORT[g],
                  "drawdown": abs(number(row["max_drawdown"])), "return_pct": number(row["net_return"]) * 100,
                  "drawdown_pct": abs(number(row["max_drawdown"])) * 100,
                  "underwater_days": number(stability["longest_underwater_hours"]) / 24}
        result.pop("monthly_slices", None)
        result.pop("quarterly_slices", None)
        output.append(result)
        for name, kind in (("monthly_slices", "month"), ("quarterly_slices", "quarter")):
            items = stability[name]
            require(bool(items), "Audited continuous-account calendar slices required")
            close(math.prod(1 + number(x["net_return"]) for x in items) - 1, row["net_return"], "Continuous-account calendar product")
            for item in items:
                slices.append({**item, "group": g, "label": LABELS[g], "short": SHORT[g], "seed": seed,
                               "cost": cost, "window": window, "period_type": kind,
                               "key": run_id + ":" + kind + ":" + item["period"], "return_pct": number(item["net_return"]) * 100})
    return output, slices


def group_rows(accounts, audit):
    rows = []
    for g in GROUPS:
        for cost in COSTS:
            values = [r for r in accounts if r["group"] == g and r["cost"] == cost]
            returns = distribution(r["net_return"] for r in values)
            independent = audit["statistics"]["groups"][g + "__" + cost]["net_return"]
            for stat in ("median", "p10", "p05", "min", "max", "sample_std"):
                close(returns[stat], independent[stat], "Independent seed distribution " + stat)
            close(returns["bottom3_mean"], independent["bottom_3_mean"], "Independent lower tail")
            row = {"key": g + ":" + cost, "group": g, "label": LABELS[g], "short": SHORT[g], "cost": cost,
                   "window": values[0]["window"], "seeds": 30, "positive_seeds": sum(r["net_return"] > 0 for r in values),
                   "zero_fill_seeds": sum(r["fills"] == 0 for r in values)}
            row.update({"return_" + k: v for k, v in returns.items()})
            for metric in ("drawdown", "underwater_days", "underwater_fraction", "average_exposure", "fills", "fees", "turnover", "active_days", "idle_days", "all_cash_hours", "worst_rolling30d_return"):
                dist = distribution(r[metric] for r in values)
                row.update({metric + "_" + k: v for k, v in dist.items()})
            rows.append(row)
    return rows


def period_groups(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["group"], row["cost"], row["period_type"], row["period"])].append(row)
    output = []
    for (g, cost, kind, period), items in sorted(grouped.items()):
        require(len(items) == 30 and {r["seed"] for r in items} == set(range(30)), "Every calendar cell needs30 complete seeds")
        result = {k: items[0].get(k) for k in ("start", "end_exclusive", "complete_days", "partial_calendar_period", "window")}
        result.update(key=f"{g}:{cost}:{kind}:{period}", group=g, label=LABELS[g], short=SHORT[g], cost=cost, period_type=kind, period=period, seeds=30)
        result.update({"return_" + k: v for k, v in distribution(r["net_return"] for r in items).items()})
        result["return_pct"] = result["return_median"] * 100
        output.append(result)
    return output


def reviewed_snapshot(root, *, final=False):
    inputs = Inputs(root)
    capture_context(inputs)
    p = fixed_protocol(inputs)
    state_file = next((name for name in ("pipeline/state.json", "WORK_STATE.json") if inputs.path(name).exists()), None)
    status = inputs.load(state_file) if state_file else {"status": "等待研究状态", "training_started": None}
    if inputs.path("probe_plan.json").exists():
        inputs.load("probe_plan.json")
    models, progress = actual_models(inputs, p)
    audits, metrics, periods, aggregates, calendar = [], {}, {}, {}, {}
    for phase in ("training", "validation", "final"):
        filename = f"independent_{phase}_audit.json"
        passed = None
        detail = "等待独立核验"
        if inputs.path(filename).exists():
            try:
                accepted = audit_gate(inputs, p, phase)
                passed = True
                detail = accepted.get("completed_at_utc", "已核验")
            except (ValueError, OSError, KeyError) as error:
                if final:
                    raise
                passed = False
                detail = "证据核验未通过：" + str(error)
        audits.append({"phase": phase, "label": {"training": "完整训练与模型核验", "validation": "验证集独立复算", "final": "365天年度独立复算"}[phase], "passed": passed, "detail": detail})
    # A successful validation gate alone never publishes financial values. The
    # complete final chain must bind both windows and the unchanged model set.
    if any(row["phase"] == "final" and row["passed"] is True for row in audits):
        for window, phase in (("validation", "validation"), ("evaluation", "final")):
            accepted = inputs.accepted_audits[phase]
            metrics[window], periods[window] = financial_rows(inputs, window, accepted)
            aggregates[window] = group_rows(metrics[window], accepted)
            calendar[window] = period_groups(periods[window])
    annual_ready = "evaluation" in metrics
    require(not final or annual_ready, "Final export needs independent_final_audit PASS, bound models and complete180 annual accounts")
    protocol_sha = inputs.files.get(str(inputs.path("protocol.json")))
    scope_rows = [{"key": "scope", "symbol": "ETH-USDT", "capital": 10000., "groups": 3, "seeds_per_group": 30,
                   "target_models": 90, "new_models": 60, "reused_models": 30, "annual_accounts": 180,
                   "validation_accounts": 180, "total_window_accounts": 360,
                   "equal_compute_budget": False, "common_environment_steps": 32768,
                   "evaluation_start": SPLITS["evaluation"][0], "evaluation_end_exclusive": SPLITS["evaluation"][1],
                   "frozen": p is not None, "annual_ready": annual_ready, "status": status.get("status"),
                   "updated_at_utc": status.get("at_utc") or status.get("updated_at_utc"), "snapshot_at_utc": datetime.now(timezone.utc).isoformat(),
                   "progress_collected_at_utc": inputs.source_capture_at_utc or max((r["collected_at_utc"] for r in progress if r["collected_at_utc"]), default=None),
                   "completed_models": sum(r["completed_models"] for r in progress), "private_requests": 0, "real_orders": 0}]
    common = {"kind": "local-research", "label": "ETHUSDT三算法固定配方30seed对照", "files": [], "fileHashes": {},
              "timeRange": "Train UTC[2020-01-01,2025-01-01); validation[2025-01-01,2025-10-23); already-observed evaluation[2025-10-23,2026-10-23).",
              "metricDefinitions": [
                  {"label": "扣费收益", "definition": "每账户从10,000USDT现金开始；费用及不利滑点逐笔入账，期末ETH按市值估值、不强制出售。"},
                  {"label": "主/压力成本", "definition": "买卖每边分别计主手续费0.10%＋滑点0.02%；压力0.20%＋0.05%。不是Maker零费挂单模拟。"},
                  {"label": "seed分布", "definition": "每组固定seed0–29全部保留；线性分位数(n−1)p、样本标准差ddof1，最差3份均值为这30个seed收益下尾。"},
                  {"label": "最大回撤与水下期", "definition": "含初始现金及全部小时收盘估值；最大回撤显示正幅度。水下期从此前高点持续到恢复/期末，未恢复按已观察时长记录。"},
                  {"label": "月季切片", "definition": "使用每个原连续账户的日界净值，不重置本金，不在seed之间拼接；每格30seed中位数不可复利为可交易组合。"},
                  {"label": "计算量", "definition": "共同32768环境步不是等计算预算。DSAC-T计划32256轮critic/16128步actor；REDQ计划645120轮joint-Q/32256步actor，10个独立Q合计6451200优化器步。实际计数来自execution；缺失不补成计划值。"}],
              "caveats": ["该年度已被前期实验观察，是历史对照而非新的未触碰测试集。", "30seed描述训练随机性，不是30个独立市场或未来盈利概率。",
                          "固定配方与最终训练步数，无超参数搜索、无按验证/年度结果挑seed或checkpoint。", "低回撤同时结合币仓、空仓与实际成交解释。",
                          "本轮仅研究；不含实盘订单、机器人部署、Maker免佣或10%保护。"]}
    queries = {}

    def query(name, rows, method, selected=None):
        source = deepcopy(common)
        selected = ([path for path in inputs.files if Path(path).parent == inputs.root] if selected is None else
                    [str(inputs.path(x)) for x in selected if str(inputs.path(x)) in inputs.files])
        source["files"] = selected
        source["fileHashes"] = {path: inputs.files[path] for path in selected}
        queries[name] = {"rows": rows, "source": source, "methods": [{"language": "text", "code": method}]}

    query("research_status", scope_rows, "Current observed state; missing financial values are not fabricated or filled as zero.", ["pipeline/state.json", "WORK_STATE.json", "probe_plan.json", "protocol.json", "protocol_receipt.json", *inputs.capture_source_files])
    query("progress", progress, "Only complete manifests/actual progress records count. Running progress does not establish financial performance.")
    profile_rows = profiles(p)
    baseline = next((m for m in models if m["group"] == "sac" and m["seed"] == 0), None)
    if baseline and baseline.get("parameters"):
        parameters = baseline["parameters"]
        profile_rows[0].update(parameters=parameters, learning_rate=parameters.get("learning_rate"), gamma=parameters.get("gamma"),
                               target_entropy=parameters.get("target_entropy"))
    query("profiles", profile_rows, "Fixed implementation identity and explicit adaptations; author mechanisms do not imply trading profitability.", ["protocol.json", "protocol_receipt.json", "probe_plan.json", "models/sac/seed0/manifest.json", "models/sac/seed0/record.json"])
    query("training_models", models, "Actual execution counters, elapsed time and stored capacity for completed native models; historical import elapsed is not training elapsed.")
    query("audit_status", audits, "Actual immutable gate chain, matching protocol, copied model manifests and each bound file; no financial cutoff or selection.")
    for window in ("validation", "evaluation"):
        query(window + "_accounts", metrics.get(window, []), "All3groups×30seeds×2costs; both windows remain unpublished until independent_final_audit PASS binds the complete training/validation/final chain and exact source hashes.")
        query(window + "_groups", aggregates.get(window, []), "Complete30seed return/risk/activity distributions; return quantiles and bottom3 cross-checked with independent statistics.")
        query(window + "_periods", periods.get(window, []), "Auditor-reconstructed calendar slices of each continuous account; products reconcile to account net return.")
        query(window + "_calendar", calendar.get(window, []), "Each cell retains all30 fixed seeds and uses linear-interpolation quantiles, never stitched median accounts.")
    snapshot = {"surface": "report", "status": "reviewed", "buildStatus": "complete" if annual_ready else "creating",
                "title": "DSAC-T、REDQ与原SAC：收益下尾与回撤" if annual_ready else "DSAC-T、REDQ与原SAC：训练与核验进度",
                "generatedAt": datetime.now(timezone.utc).isoformat(), "filters": [], "queries": queries,
                "report": {"scope": inputs.root.name, "researchOnly": True}}
    evidence = {"files": inputs.files, "final": final, "protocol_sha256": protocol_sha, "annual_financial_values_read": annual_ready,
                "financial_values_require_final_audit": True,
                "model_set_sha256": inputs.accepted_audits.get("final", {}).get("model_set_sha256"),
                "evaluation_summary_sha256": inputs.accepted_audits.get("final", {}).get("evaluation_summary_sha256"),
                "progress_captures": inputs.progress_captures,
                "models": len(models), "annual_accounts": len(metrics.get("evaluation", [])), "validation_accounts": len(metrics.get("validation", [])),
                "report_sources": {str(Path(__file__).resolve()): sha(__file__), str(Path(__file__).with_suffix(".jsx").resolve()): sha(Path(__file__).with_suffix(".jsx")), str(Path(__file__).with_suffix(".css").resolve()): sha(Path(__file__).with_suffix(".css"))}}
    return snapshot, evidence


def build_report(root, *, final=False, wsl_node=WSL_NODE):
    from scripts.btceth_rl_report_app import DataRuntime, host_path
    root = Path(root).resolve()
    snapshot, evidence = reviewed_snapshot(root, final=final)
    destination = root / "report"
    destination.mkdir(exist_ok=True)
    manifest = destination / "report_input_manifest.json"
    write(manifest, evidence)
    for query in snapshot["queries"].values():
        query["source"]["files"].append(str(manifest))
        query["source"]["fileHashes"][str(manifest)] = sha(manifest)
    write(destination / "reviewed_snapshot.json", snapshot)
    # A completed report gets its own SDK artifact identity; preview presentation
    # state must not keep the old pending title when final results arrive.
    project = destination / ("report_app_final" if final else "report_app")
    owner = project / ".distributional-rl-report-authoring.json"
    if project.exists() and not owner.exists():
        raise FileExistsError("Preserve unrelated report project")
    if owner.exists() and any(sha(project / name) != value for name, value in read(owner)["authored_sha256"].items()):
        raise ValueError("Preserve independent edits in this report")
    runtime = DataRuntime(build_mode="wsl", wsl_node=wsl_node)
    prepared = (runtime.run("data-app.mjs", "prepare", "--project-dir", project, cwd=destination) if project.exists() else
                runtime.run("prepare-data-app.mjs", "--surface", "report", "--output", project, "--snapshot", destination / "reviewed_snapshot.json", cwd=destination))
    require("src/content/" in (project / "AGENTS.md").read_text(encoding="utf-8"), "Unexpected SDK content boundary")
    host_path(prepared["documentation"]["entryPoint"]).read_text(encoding="utf-8")
    for topic in ("narrative/reports.md", "charts/charts.md", "tables/tables.md", "controls/controls.md", "sources/sources.md"):
        (host_path(prepared["documentation"]["referenceRoot"]) / topic).read_text(encoding="utf-8")
    data = read(project / "src/data.json")
    snapshot["id"] = data["id"]
    if "legacyPresentationTitle" in data:
        snapshot["legacyPresentationTitle"] = data["legacyPresentationTitle"]
    write(project / "src/data.json", snapshot)
    targets = {Path(__file__).with_suffix(".jsx"): project / "src/content/report/ReportContent.jsx",
               Path(__file__).with_suffix(".css"): project / "src/content/report/distributional-rl-report.css"}
    for source, target in targets.items():
        shutil.copyfile(source, target)
    write(owner, {"authored_sha256": {path.relative_to(project).as_posix(): sha(path) for path in targets.values()}})
    checked = runtime.run("data-app.mjs", "check", "--project-dir", project, "--json", cwd=destination)
    built = runtime.run("data-app.mjs", "build", "--project-dir", project, "--separate-data", cwd=destination)
    export_name = "distributional-rl-final.html" if final else "distributional-rl-preview.html"
    exported = runtime.run("data-app.mjs", "export-html", "--project-dir", project, "--output", project / ".data-app-offline/exports" / export_name, cwd=destination)
    shutil.copyfile(project / ".data-app-offline/exports" / export_name, destination / "report.html")
    result = {"built": True, "final": final, "published": False, "financial_values_audited": evidence["annual_financial_values_read"],
              "check": checked, "build": built, "export": exported, "html_sha256": sha(destination / "report.html")}
    write(destination / ("report_build.json" if final else "draft_build.json"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--wsl-node", default=WSL_NODE)
    args = parser.parse_args()
    print(json.dumps(build_report(args.root, final=args.final, wsl_node=args.wsl_node), ensure_ascii=False))


if __name__ == "__main__":
    main()
