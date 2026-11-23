"""The queue publishes all four verified images together and keeps incomplete data private."""
import json
from pathlib import Path
import sys

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import v22_rolling_worker as worker
from v22_rolling_identity import snapshot_sha256


def request():
    snapshot = {"grid": {}, "dca": {}}
    identity = dict(protocol=worker.PROTOCOL, release_sha256="a"*64, model_sha256="b"*64,
                    parameter_sha256=snapshot_sha256(snapshot), window_end=1764000000)
    return {**identity, "parameter_snapshot": snapshot, "key": snapshot_sha256(identity),
            "window_start": identity["window_end"]-360*86400, "requested_at": identity["window_end"]+17}


def test_exact_request_key_and_clock():
    job = request()
    worker.valid_request(job, job["key"])
    for change in ({"window_start": 0}, {"requested_at": job["window_end"]+300},
                   {"parameter_snapshot": {"grid": "drift"}}, {"release_sha256": "e"*64}):
        with pytest.raises(ValueError):
            worker.valid_request(dict(job, **change), job["key"])


def test_reject_partial_window_before_publishing(tmp_path):
    job = request()
    rows = []
    for strategy, pair in worker.EXPECTED:
        p = tmp_path / (strategy+pair+".png")
        Image.new("P", (1440,2400)).save(p)
        rows.append(dict(strategy=strategy, pair=pair, path=p.name, sha256=worker.hashlib.sha256(p.read_bytes()).hexdigest(),
                         window_start=job["window_start"], window_end=job["window_end"], points=103680,
                         point_unit="complete_5m_bars", first_bar_open=job["window_start"], last_bar_close=job["window_end"]))
    worker.verify_images({"images": rows}, tmp_path, job)
    rows[-1]["points"] -= 1
    with pytest.raises(ValueError):
        worker.verify_images({"images": rows}, tmp_path, job)
    worker.atomic_json(tmp_path/"status.json", {"state": "failed"})
    assert json.loads((tmp_path/"status.json").read_text()) == {"state": "failed"}
