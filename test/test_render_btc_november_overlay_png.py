from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from render_btc_november_overlay_png import (BAR, COLOR, HEIGHT, WIDTH, WINDOW_END, WINDOW_START,
                                           X0, X1, render_comparison)


def replay_inputs(target):
    timestamps = np.arange(WINDOW_START, WINDOW_END + BAR, BAR)
    return dict(
        strategy="grid", quote="FDUSD", timestamps=timestamps,
        prices=np.full(len(timestamps), 72000.),
        equity={version: np.full(len(timestamps), 200.) for version in COLOR},
        drawdown={version: np.zeros(len(timestamps)) for version in COLOR},
        protection={"v22": [], "v23": [(WINDOW_START + 2 * BAR, WINDOW_END - BAR)]},
        events=[
            {"version": "v23", "kind": "signal_on", "timestamp": WINDOW_START + 2 * BAR, "text": "触发测试"},
            {"version": "v23", "kind": "sell", "timestamp": WINDOW_START + 2 * BAR, "text": "清仓测试"},
        ],
        target=target,
    )


def test_equal_equities_keep_visible_blue_and_orange_traces(tmp_path):
    target = tmp_path / "comparison_grid_btc.png"
    evidence = render_comparison(**replay_inputs(target))
    assert evidence["points"] == 6337 and len(evidence["sha256"]) == 64
    assert evidence["versions"]["v22"]["protection_hours"] == 0
    assert evidence["versions"]["v23"]["protection_hours"] > 500
    with Image.open(target) as image:
        assert image.size == (WIDTH, HEIGHT)
        equity_pixels = np.asarray(image.crop((X0, 795, X1, 830)))
    for color in COLOR.values():
        rgb = tuple(bytes.fromhex(color[1:]))
        assert (equity_pixels == rgb).all(axis=-1).sum() > 100


def test_rejects_incomplete_economic_window(tmp_path):
    inputs = replay_inputs(tmp_path / "incomplete.png")
    inputs["timestamps"] = inputs["timestamps"][1:]
    with pytest.raises(ValueError, match="complete 5-minute chart axis"):
        render_comparison(**inputs)
