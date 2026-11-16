"""The independent matcher must respect own assets after printed-volume sizing."""
from pathlib import Path

import pytest

from sac_runtime.maker_independent_audit_v2 import audit_case, physically_capped_fill
from test.test_sac_maker_independent_audit import fixture, dump


@pytest.mark.parametrize('side,cash,eth',[
    ('SELL',200.,.0021999999999999997),
    ('BUY',4.3999999999999995,0.),
])
def test_full_printed_budget_still_requires_second_floor_against_owned_assets(side,cash,eth):
    # One lot less is the declared conservative balance boundary, not a waived tolerance.
    first,actual,available=physically_capped_fill(.0022,.0022,.0001,side,cash,eth,2000.)
    assert first==.0022 and actual==.0021 and actual<=available


def test_second_floor_does_not_change_unconstrained_partial_fills(tmp_path):
    task,result=fixture(tmp_path)
    row=audit_case(task)
    assert row['passed'] and row['secondary_own_balance_floor_reductions']==0
    assert row['fills']==2 and row['event_drawdown_full_tape_audited']


def test_physical_cap_does_not_authorize_inventing_additional_fill_quantity(tmp_path):
    task,result=fixture(tmp_path)
    result['fills'][0]['qty']+=.0001
    dump(Path(task['folder'])/'result.json.gz',result)
    with pytest.raises(AssertionError):
        audit_case(task)
