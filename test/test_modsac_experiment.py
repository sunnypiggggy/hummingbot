"""Validation-only selection and frozen-account boundary regressions."""
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from sac_runtime.modsac_experiment import (
    CANDIDATES,COSTS,DEFAULT_CANDIDATE,FINAL_SEEDS,SPLITS,SUBWINDOWS,TUNING_SEEDS,
    crop,evaluation_tasks,freeze_plan,plan,selection_from_rows,
)


def rows(improvement=0.):
    out=[]
    windows={"validation":SPLITS["validation"],**{f"sub{i}":v for i,v in enumerate(SUBWINDOWS)}}
    for candidate in CANDIDATES:
        for seed in TUNING_SEEDS:
            for scenario in COSTS:
                for window_id,(start,end) in windows.items():
                    bump=improvement if candidate=="tau099" else 0.
                    out.append(dict(algorithm="modsac",candidate=candidate,seed=seed,phase="tuning",scenario=scenario,
                        window_id=window_id,start=start,end_exclusive=end,net_return=.1+bump,max_drawdown=-.05))
    return out


def test_default_is_preserved_when_no_alternative_passes():
    selected=selection_from_rows(rows())
    assert selected["candidate"]==DEFAULT_CANDIDATE and selected["fallback_to_default"]
    assert not selected["uses_evaluation"] and not selected["seed_selection"]
    assert not selected["fallback_is_profitability_approval"]


def test_consistent_gain_must_pass_every_prespecified_gate():
    selected=selection_from_rows(rows(.03))
    assert selected["candidate"]=="tau099" and not selected["fallback_to_default"]
    assert all(selected["gates"]["tau099"].values())
    failed=rows(.03)
    for r in failed:
        if r["candidate"]=="tau099" and r["scenario"]=="stress":r["net_return"]=-.001
    assert selection_from_rows(failed)["candidate"]==DEFAULT_CANDIDATE


def test_subwindow_gate_prevents_one_interval_winner():
    data=rows(.04)
    for r in data:
        if r["candidate"]=="tau099" and r["window_id"] in ("sub0","sub1"):
            r["net_return"]=-.1
    result=selection_from_rows(data)
    assert not result["gates"]["tau099"]["nonworse_subwindows"]
    assert result["candidate"]==DEFAULT_CANDIDATE


@pytest.mark.parametrize("damage",["future","duplicate","seed","algorithm","missing","nan"])
def test_invalid_selection_evidence_is_rejected(damage):
    data=rows()
    if damage=="future":data[0]["end_exclusive"]=SPLITS["evaluation"][1]
    elif damage=="duplicate":data[0]=deepcopy(data[1])
    elif damage=="seed":data[0]["seed"]=0
    elif damage=="algorithm":data[0]["algorithm"]="sac"
    elif damage=="missing":data.pop()
    else:data[0]["net_return"]=np.nan
    with pytest.raises(ValueError):selection_from_rows(data)


def test_plan_freeze_preserves_changes_and_declares_disjoint_seeds(tmp_path):
    path=freeze_plan(tmp_path)
    assert not set(TUNING_SEEDS)&set(FINAL_SEEDS)
    assert len(FINAL_SEEDS)==30 and plan()["costs"]["base"]=={"fee":.001,"slippage":.0002}
    modified=json.loads(path.read_text(encoding="utf-8"));modified["capital"]=10000
    path.write_text(json.dumps(modified),encoding="utf-8")
    with pytest.raises(ValueError):freeze_plan(tmp_path)


def test_train_crop_never_carries_future_rows_or_foreign_fields():
    index=pd.date_range("2025-04-22",periods=48,freq="h",tz="UTC")
    dataset={"assets":{"ETHFDUSD":{}},"hourly_close":pd.DataFrame({"ETHFDUSD":range(48)},index=index),
        "future_labels":np.arange(48)}
    cropped=crop(dataset,SPLITS["train"][1])
    assert len(cropped["hourly_close"])==24 and "future_labels" not in cropped
    assert cropped["hourly_close"].index.max()<pd.Timestamp(SPLITS["train"][1])


def test_case_matrix_has_all_algorithms_seeds_and_both_costs(tmp_path):
    tasks=evaluation_tasks(tmp_path,"tuning")
    assert len(tasks)==120 and len({r["id"] for r in tasks})==120
    assert all(pd.Timestamp(t["window"][1])<=pd.Timestamp(SPLITS["validation"][1]) for t in tasks)
    (tmp_path/"selection.json").write_text(json.dumps({"uses_evaluation":False,"candidate":"tau0995"}),encoding="utf-8")
    final=evaluation_tasks(tmp_path,"final")
    assert len(final)==240 and len({t["model_directory"] for t in final})==60
