from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from ops import btc_v23_weekly_oci_train as runner


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return sha256(path.read_bytes()).hexdigest()


def fake_release(run, passed=True):
    release = run / "release"
    release.mkdir(parents=True)
    evidence = write_json(release / "weekly_evidence.json", {"passed": passed})
    release_sha = write_json(release / "manifest.json", {"files": {"weekly_evidence.json": evidence}})
    write_json(run / "decision.json", {
        "schema": runner.DECISION_SCHEMA,
        "passed": passed,
        "status": "PASSED" if passed else "REPLAY_REJECTED",
        "release_sha256": release_sha,
        "evidence_sha256": evidence,
        "gates": {"historical_grid_noninferior": passed},
    })
    return release_sha, evidence


def fake_renderer(*, release, invalid_image=False):
    def execute(args, **options):
        assert args[args.index("--network") + 1] == "none"
        assert "/code/scripts/render_btc_v23_november_png.py" in args
        assert any(arg.endswith("target=/run,readonly") for arg in args)
        assert any(arg.endswith("target=/usr/share/fonts/opentype/noto,readonly") for arg in args)
        mount = next(arg for arg in args if arg.endswith("target=/review"))
        output = Path(mount.split(",")[1].removeprefix("source="))
        assert options["check"] is True
        rows = []
        for name in sorted(runner.REVIEW_PNGS):
            payload = b"\x89PNG\r\n\x1a\n" + name.encode()
            (output / name).write_bytes(payload)
            rows.append({"path": f"/review/{name}", "sha256": sha256(payload).hexdigest()})
        if invalid_image:
            (output / sorted(runner.REVIEW_PNGS)[0]).write_bytes(b"different")
        return SimpleNamespace(stdout=json.dumps({"release_sha256": release, "slippage_bps": 2, "images": rows}))

    return execute


def test_passed_release_renders_and_seals_four_pngs_without_modifying_release(tmp_path, monkeypatch):
    run = tmp_path / "run"
    release, evidence = fake_release(run)
    monkeypatch.setattr(runner.subprocess, "run", fake_renderer(release=release))
    runner.render_review_pngs(run, tmp_path / "fonts", ["docker", "run"], "sha256:abc")
    artifacts = run / "review_png"
    assert {path.name for path in artifacts.iterdir()} == runner.REVIEW_PNGS | {"manifest.json", "report.json"}
    manifest = json.loads((artifacts / "manifest.json").read_bytes())
    assert manifest == {
        "schema": runner.PNG_SCHEMA, "model": "v23", "release_sha256": release,
        "evidence_sha256": evidence, "slippage_bps": 2,
        "images": {name: sha256((artifacts / name).read_bytes()).hexdigest() for name in runner.REVIEW_PNGS},
    }
    assert sha256((run / "release" / "manifest.json").read_bytes()).hexdigest() == release
    assert sha256((run / "release" / "weekly_evidence.json").read_bytes()).hexdigest() == evidence
    with pytest.raises(ValueError, match="already exist"):
        runner.render_review_pngs(run, tmp_path / "fonts", ["docker", "run"], "sha256:abc")


def test_rejected_completion_does_not_run_renderer(tmp_path, monkeypatch):
    run = tmp_path / "run"
    fake_release(run, passed=False)

    def fail_if_rendered(*args, **kwargs):
        pytest.fail("rejected release reached renderer")

    monkeypatch.setattr(runner.subprocess, "run", fail_if_rendered)
    runner.render_review_pngs(run, tmp_path / "fonts", ["docker", "run"], "sha256:abc")
    assert not (run / "review_png").exists()


def test_invalid_chart_cannot_publish_partial_evidence(tmp_path, monkeypatch):
    run = tmp_path / "run"
    release, _ = fake_release(run)
    monkeypatch.setattr(runner.subprocess, "run", fake_renderer(release=release, invalid_image=True))
    with pytest.raises(ValueError, match="Invalid BTC v23 review PNG"):
        runner.render_review_pngs(run, tmp_path / "fonts", ["docker", "run"], "sha256:abc")
    assert not any("review" in path.name for path in run.iterdir())


def test_trainer_flag_enables_isolated_png_step_after_packaging(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    reference = tmp_path / "reference"
    replay = tmp_path / "replay"
    fonts = tmp_path / "fonts"
    run = tmp_path / "run"
    for folder in (checkout, reference, replay, fonts):
        folder.mkdir()
    (fonts / "NotoSansCJK-Regular.ttc").touch()
    monkeypatch.setattr(sys, "argv", [
        "btc_v23_weekly_oci_train.py", "--image", "sha256:" + "a" * 64, "--source-dir", str(checkout),
        "--reference-release", str(reference), "--reference-sha256", "b" * 64, "--replay-source", str(replay),
        "--as-of", "1796486400", "--output", str(run), "--review-font-dir", str(fonts),
        "--training-method", "hold-until-price-confirmed",
    ])
    calls = []
    release = None

    def execute(args, **options):
        nonlocal release
        calls.append(args[args.index("--network") + 1])
        if calls[-1] == "bridge":
            assert args[args.index("--training-method") + 1] == "hold-until-price-confirmed"
            assert "/code/scripts/train_btc_v23_weekly.py" in args
            assert not any("opentype" in arg for arg in args)
            release, _ = fake_release(run)
            return SimpleNamespace()
        return fake_renderer(release=release)(args, **options)

    monkeypatch.setattr(runner.subprocess, "run", execute)
    runner.main()
    assert calls == ["bridge", "none"]
    assert (run / "review_png" / "manifest.json").is_file()
