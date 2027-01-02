"""Synthetic T12 procedure checks only. No hardware acceptance thresholds."""

import csv
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256
from importlib import import_module
import json
from math import expm1, log
from pathlib import Path
import sys

import pytest

import oma_ber as ob


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    return import_module("examples.21_t12_validation")


def test_export_and_calibration_only_replay(demo, tmp_path, monkeypatch):
    output = tmp_path / "synthetic"
    monkeypatch.setattr(sys, "argv", ["demo", "--out", str(output)])
    demo.main()
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert (
        summary["source"] == "synthetic" and summary["hardware_decision"] == "pending"
    )
    assert summary["model_tolerances"] is None
    assert summary["calibration_power_range_w"] == [1e-5, 1e-3]
    assert summary["trials"]["ber"] != summary["trials"]["psd"]

    def load(name):
        with (output / f"{name}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    runs = load("runs")
    dc, rf = load("dc"), load("rf")
    assert len(runs) == len({r["run_id"] for r in runs}) == 8
    assert len(dc) == len({(r["run_id"], r["average_power_w"]) for r in dc}) == 228
    assert (
        len(rf)
        == len({(r["run_id"], r["average_power_w"], r["frequency_hz"]) for r in rf})
        == 1140
    )
    assert len(load("tone")) == 6 and len(load("psd")) == 18
    assert {r["device_id"] for r in load("dark") if r["role"] == "validation"} == {
        "A",
        "B",
    }
    for name in ("A", "B"):
        item = summary["devices"][name]
        path = output / item["prediction_file"]
        assert sha256(path.read_bytes()).hexdigest() == item["prediction_sha256"]
        saved = json.loads(path.read_bytes())
        assert saved["plan"]["prediction_id"] == item["prediction_id"]
        assert saved["plan"]["tolerance_db"] is None
        assert datetime.fromisoformat(saved["frozen_utc"]).tzinfo == UTC
        assert {"python", "numpy", "scipy", "platform"} <= saved["environment"].keys()
        calibration = saved["calibration"]
        assert calibration["fit"]["pd"] == item["frozen_pd"]
        assert len(calibration["residuals"]) == 154
        assert len(calibration["initial_pds"]) == 3
        assert {r["series"]["acquisition"]["role"] for r in calibration["runs"]} == {
            "calibration"
        }
        assert len(saved["dc_rf"]) == 2
        assert all(len(rows) == 50 for rows in saved["dc_rf"].values())
        assert len(saved["ber"]["grid_ber"]) == 241
        assert saved["ber"]["intervals"][0]["upper_reasons"] == ["calibration"]
        train = {
            r["run_id"]: r
            for r in runs
            if r["device_id"] == name and r["role"] == "calibration"
        }
        held = [r for r in runs if r["device_id"] == name and r["role"] == "validation"]
        assert {(float(r["bias_v"]), float(r["load_ohm"])) for r in train.values()} == {
            (1.2, 50),
            (1.8, 50),
        }
        assert {(float(r["bias_v"]), float(r["load_ohm"])) for r in held} == {
            (1.5, 50),
            (1.5, 75),
        }
        # Rebuild the fit from the exported calibration records alone.
        samples = []
        for row in dc:
            key = row["run_id"]
            if key not in train:
                continue
            responses = tuple(
                ob.TransportResponse(
                    frequency_hz=float(h["frequency_hz"]),
                    response_a_per_w=complex(
                        float(h["real_a_per_w"]), float(h["imag_a_per_w"])
                    ),
                    sigma_real_a_per_w=float(h["sigma_real_a_per_w"]),
                    sigma_imag_a_per_w=float(h["sigma_imag_a_per_w"]),
                )
                for h in rf
                if h["run_id"] == key and h["average_power_w"] == row["average_power_w"]
            )
            assert len(responses) == 5
            samples.append(
                ob.TransportSample(
                    bias_v=float(train[key]["bias_v"]),
                    average_power_w=float(row["average_power_w"]),
                    photocurrent_a=float(row["total_current_a"])
                    - float(row["dark_offset_a"]),
                    sigma_current_a=float(row["sigma_current_a"]),
                    responses=responses,
                )
            )
        assert len(samples) == 14
        replay = ob.fit_transport_pd(samples, demo.fit_demo.starting_devices())
        assert replay.rank == item["rank"] == 4
        for param in replay.parameter_names:
            assert getattr(replay.pd, param) == pytest.approx(
                item["frozen_pd"][param], rel=1e-10, abs=0
            )
        assert item["dark"]["temperature_330k"] == "unsupported"
        assert abs(item["dark"]["held_out_dark_error_a"]) < 1e-17
        assert item["tone_max_conversion_error_db"] < 1e-12
        curve = [r for r in load("ber") if r["device_id"] == name]
        assert len(curve) == 241
        for row in curve:
            covered = 1e-5 <= float(row["p0_w"]) and float(row["p1_w"]) <= 1e-3
            assert row["in_power_range"] == str(covered)
            lo, hi = float(row["lower_ber"]), float(row["upper_ber"])
            assert row["state"] == (
                "below" if hi <= 1e-12 else "above" if lo > 1e-12 else "uncertain"
            )
        assert all(int(r["errors"]) > 0 or float(r["upper_ber"]) > 0 for r in curve)
        ber = item["ber"]
        assert ber["validation_upper_dbm"] == pytest.approx(-1.256276, abs=1e-6)
        assert ber["validation_upper_reasons"] == ["calibration"]
        assert ber["design_high_dbm"] is None
        assert ber["provenance_reasons"] == [
            "ratings_unconfirmed",
            "synthetic",
            "verification_unbound",
        ]
        assert ber["in_range_brackets"]["high_dbm"] is None
        assert ber["high_error_interval_db"] is None
        assert ber["width_error_interval_db"] is None
        assert set(ber["decisions"].values()) == {"pending"}
        lower = saved["ber"]["intervals"][0]["lower_dbm"]
        assert ber["low_error_interval_db"] == pytest.approx(
            [lower + 13.5, lower + 13.7]
        )
        for i, key in enumerate(("low_dbm", "high_dbm")):
            a, b = ber["simulated_brackets"][key]
            assert a < ber["truth_dbm"][i] < b
        assert (
            ber["in_range_brackets"]["low_dbm"] == ber["simulated_brackets"]["low_dbm"]
        )


def test_split_guards(demo):
    device = demo.fit_demo.demo.devices()["A"]
    tables = {"runs": [], "dc": [], "rf": []}
    with pytest.raises(ValueError, match="校正計画外"):
        demo.record_run(tables, "A", "calibration", device, (1e-4,), 1)
    with pytest.raises(ValueError, match="重複"):
        demo.record_run(tables, "A", "validation", device, (1e-4, 1e-4), 1)
    held = demo.record_run(tables, "A", "validation", device, (1e-4,), 1)
    acq = held.series.acquisition
    wrong_load = replace(acq.connection, load_ohm=75)
    for altered in (
        replace(acq, role="calibration"),
        replace(acq, connection=wrong_load),
    ):
        with pytest.raises(ValueError, match="parent"):
            replace(held, series=replace(held.series, acquisition=altered))
    with pytest.raises(ValueError, match="同じ測定系列"):
        demo.record_run(tables, "A", "validation", device, (1e-4,), 2)


def test_exact_counts_and_observation_limit(demo):
    n = 10**14
    lo, hi = demo.count_interval(0, n, 241)
    assert lo == 0 and hi == pytest.approx(
        -expm1(log(0.05 / (2 * 241)) / n), rel=1e-12, abs=0
    )
    assert 0 < hi < demo.TARGET
    assert demo.count_interval(0, 10**10, 1)[1] > demo.TARGET
    assert demo.count_interval(n, n, 1)[1] == 1
    lower, upper = demo.count_interval(73, n, 241)
    assert lower < demo.TARGET < upper
    for args in ((0, 0, 1), (-1, 4, 1), (6, 5, 1), (2, 4, 0), (1.5, 10, 1)):
        with pytest.raises(ValueError):
            demo.count_interval(*args)


def test_missing_noncontiguous_and_right_censored_edges(demo):
    def rows(*states):
        return [dict(oma_dbm=i / 10, state=s) for i, s in enumerate(states)]

    no_edges = {"low_dbm": None, "high_dbm": None}
    assert demo.brackets(rows("above", "below", "above", "below")) == no_edges
    assert demo.brackets(rows("above", "missing", "below")) == no_edges
    assert demo.brackets(rows("above", "below", "above")[::2]) == no_edges
    assert demo.brackets(rows("above", "uncertain", "below")) == {
        "low_dbm": [0.0, 0.2],
        "high_dbm": None,
    }
    assert demo.brackets(rows("below", "above")) == {
        "low_dbm": None,
        "high_dbm": [0, 0.1],
    }


def test_decision_examples_are_not_hardware_limits(demo):
    assert demo.compare_interval((-0.08, 0.05), 0.01, 0.1) == "inside"
    assert demo.compare_interval((0.12, 0.16), 0.01, 0.1) == "outside"
    assert demo.compare_interval((-0.16, -0.12), 0.01, 0.1) == "outside"
    assert demo.compare_interval((0.09, 0.13), 0.02, 0.1) == "pending"
    assert demo.compare_interval((0, 0), 0.01, None) == "pending"
    with pytest.raises(ValueError):
        demo.compare_interval((0, 0), -0.01, 0.1)


def test_t12a_both_predictions_pinned_before_first_holdout(demo, tmp_path, monkeypatch):
    output = tmp_path / "campaign"
    record = demo.record_run
    opened = []

    def checked(tables, name, role, *args):
        if role == "validation" and not opened:
            manifest = (output / "predictions.sha256").read_text().splitlines()
            assert len(manifest) == 2
            for row in manifest:
                pin, filename = row.split()
                assert pin == sha256((output / filename).read_bytes()).hexdigest()
            opened.append(name)
        return record(tables, name, role, *args)

    monkeypatch.setattr(demo, "record_run", checked)
    demo.rehearse(output)
    assert opened == ["A"]
    with pytest.raises(FileExistsError):
        demo.rehearse(output)
