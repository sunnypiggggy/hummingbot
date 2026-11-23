"""Secondary pre-November-only screen, including the two archived stress periods.

It uses July–October for selection rather than independent testing. November
scores, positions and coverage are intentionally inaccessible to this selector.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from evaluate_v23_channel import joint_candidates, pair_of_rows


PERIODS = ("development", "holdout", "pre_incident", "pre_nov", "jan_feb", "may_june")
RULE = {
    "role": "Secondary historical fit only; July–October is used for selection.",
    "last_usable_time_exclusive": "2026-11-01T00:00:00+08:00",
    "periods": PERIODS,
    "eligibility": "Original primary q95/q98 candidates only; both strategies must use incremental protection in development. At 2bps each must maintain both net profit and maximum drawdown against native v22 in every listed window.",
    "ranking": "Highest worst period/strategy profit gain as a percentage of opening capital, then worst drawdown improvement, then identical checks at 4bps, then lexical candidate ID. No candidate when constraints are infeasible."
}
COLS = ["strategy", "gate_id", "action", "slippage_bps", "period", "return_gain_pct",
        "drawdown_improvement_pp", "noninferior", "incremental_hours"]


def screen(history, protocol):
    if set(history.columns) != set(COLS) or set(history.period) != set(PERIODS):
        raise ValueError("expected only the pre-November score table")
    indexed = history.set_index(COLS[:5], verify_integrity=True)
    rows = []
    for candidate in joint_candidates(protocol):
        if not candidate["primary"]:
            continue
        normal = [r for period in PERIODS for r in pair_of_rows(indexed, candidate, 2, period)]
        stress = [r for period in PERIODS for r in pair_of_rows(indexed, candidate, 4, period)]
        used = all(r.incremental_hours > 0 for r in pair_of_rows(indexed, candidate, 2, "development"))
        rows.append({"candidate":candidate["candidate_id"],
                     "passes":bool(used and all(r.noninferior for r in normal)),
                     "min_return_gain_pct":min(r.return_gain_pct for r in normal),
                     "min_drawdown_improvement_pp":min(r.drawdown_improvement_pp for r in normal),
                     "passes_stress":bool(used and all(r.noninferior for r in stress))})
    table = pd.DataFrame(rows).sort_values(
        ["passes", "min_return_gain_pct", "min_drawdown_improvement_pp", "passes_stress", "candidate"],
        ascending=[False, False, False, False, True])
    feasible = table.loc[table.passes]
    return (str(feasible.candidate.iat[0]) if len(feasible) else None), table


def main(economics, destination):
    destination.mkdir(parents=True, exist_ok=True)
    declared = destination / "protocol.json"
    if not declared.is_file() or json.loads(declared.read_text(encoding="utf-8")) != json.loads(json.dumps(RULE)):
        raise ValueError("screen protocol differs from the archived pre-results declaration")
    metrics = pd.read_csv(economics / "metrics.csv", usecols=COLS)
    history = metrics.loc[metrics.period.isin(PERIODS)].copy()
    name, ranks = screen(history, json.loads((economics/"protocol.json").read_text(encoding="utf-8")))
    ranks.to_csv(destination / "ranking.csv", index=False)
    digest = hashlib.sha256(history.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
    (destination / "decision.json").write_text(json.dumps(
        {"secondary_pre_nov_candidate":name, "eligible_candidates":int(ranks.passes.sum()),
         "tested":len(ranks),"history_score_table_sha256":digest}, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("economics", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    main(args.economics, args.destination)
