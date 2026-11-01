"""Audit FP32 action differences through actual evaluation account decisions."""
from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from pathlib import Path

import numpy as np
import pandas as pd

from sac_runtime.data import load, sha, now, write_json
from sac_runtime.model import NativePolicy
from sac_runtime.research import FdusdSACEnv, SYMBOL
from sac_runtime.training import COSTS, SPLITS


def decision(action, cash, eth, price):
    d = lambda x: Decimal(str(x))
    cash, eth, price = map(d, (cash, eth, price))
    weight = d('.95') * max(d(action), d(0))
    nav = cash + eth*price
    difference = weight*nav/price - eth
    enabled = abs(weight-eth*price/nav) >= d('.025')
    side = 'BUY' if difference >= 0 else 'SELL'
    quantity = (abs(difference)/d('.0001')).to_integral_value(rounding=ROUND_DOWN)*d('.0001') if enabled else d(0)
    tradable = quantity >= d('.0001') and quantity*price >= d(5)
    return {'band_enabled':enabled,'side':side,'rounded_quantity':str(quantity),'tradable':tradable}, float(weight)


def audit(root, dataset_dir):
    import json
    root=Path(root)
    bundle=root/'runtime_bundle'
    policy=NativePolicy(bundle/'manifest.json')
    reference=json.loads((bundle/'cpu_reference.json').read_text())
    probes=np.asarray(reference['observations'],dtype=np.float32)
    expected=np.asarray(reference['actions'],dtype=np.float32)
    observed=np.asarray([policy.predict(probe) for probe in probes])
    max_cpu_error=float(np.max(np.abs(observed-expected)))
    if max_cpu_error>1e-6:
        raise AssertionError('NativePolicy/saved CPU reference exceeds predeclared1e-6 tolerance')
    native=np.load(root/'models/recent/seed0/evaluation_action_parity.npz')
    dataset,_=load(dataset_dir)
    records=[]
    i=0
    for scenario in ('base','stress'):
        env=FdusdSACEnv(dataset,*SPLITS['recent']['evaluation'],costs=COSTS[scenario],record_history=False)
        obs,_=env.reset(seed=0)
        while not env._done:
            if not np.array_equal(obs,probes[i]):
                raise AssertionError('Reference does not match the actual evaluation account state')
            price=env._prices(env.current_date-pd.Timedelta(hours=1))[SYMBOL]
            cash,eth=env.ledger.cash,env.ledger.positions.get(SYMBOL,0.)
            a,w=decision(float(native['cpu_actions'][i,0]),cash,eth,price)
            b,v=decision(float(native['gpu_actions'][i,0]),cash,eth,price)
            if a!=b:
                raise AssertionError('FP32 CPU/GPU differences changed band/side/lot/min-notional decision')
            records.append({'date':str(env.current_date),'scenario':scenario,'decision':a,
                'target_weight_abs_error':abs(w-v),'reference_price':price,'cash_fdusd':cash,'owned_eth':eth})
            obs,_,_,_,_=env.step([policy.predict(obs)])
            i+=1
    result={'at':now(),'passed':True,'actual_evaluation_states':len(records),'numeric_boundary_probes':3,
        'native_policy_cpu_max_abs_error':max_cpu_error,'reference_sha256':sha(bundle/'cpu_reference.json'),
        'model_sha256':sha(bundle/'model.zip'),'target_mapping_max_abs_error':max(r['target_weight_abs_error'] for r in records),
        'band_direction_lot_min_notional_decisions_identical':True,
        'decision_price_scope':'Previous completed hourly close, not a reconstructed maker order book',
        'records':records,'maker_queue_validated':False,'live_authorization':False}
    write_json(root/'runtime_decision_audit.json',result)
    return result


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--dataset',type=Path,required=True)
    a=p.parse_args()
    result=audit(a.root,a.dataset)
    print({k:v for k,v in result.items() if k!='records'})
