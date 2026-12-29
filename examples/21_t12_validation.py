"""T12 の合成演習。実測値の取り込みや実機の合否判定は行わない。"""

import argparse
import csv
from dataclasses import asdict, replace
from importlib import import_module
import json
from math import atan2, degrees, isfinite, log10, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.special import betaincinv, betainccinv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import oma_ber as ob

fit_demo = import_module("examples.13_fit_pd_transport")
dark_demo = import_module("examples.20_dark_current_physics")
RX = dark_demo.RX
EXPECTED = dark_demo.EXPECTED
ER_DB = 6.0
TARGET = 1e-12
GRID_DBM = tuple(i / 10 for i in range(-140, 101))
BITS = 10**14
ALPHA = 0.05
# Fixed calibration and validation grids. 10 µW covers P0 near sensitivity.
POWERS_W = (10e-6, *fit_demo.TRAIN_POWERS_W)
FREQUENCIES_HZ = fit_demo.TRAIN_FREQUENCIES_HZ
Tables = dict[str, list[dict]]


def count_interval(errors: int, bits: int, comparisons: int) -> tuple[float, float]:
    """両側の正確二項区間。系列内の比較点数で両裾の確率を補正する。"""
    if not all(type(n) is int for n in (errors, bits, comparisons)) or not (
        0 <= errors <= bits and bits > 0 and comparisons > 0
    ):
        raise ValueError("誤り数・有効ビット数・比較点数を確認してください。")
    tail = ALPHA / (2 * comparisons)
    lo = float(betaincinv(errors, bits - errors + 1, tail)) if errors else 0.0
    hi = float(betainccinv(errors + 1, bits - errors, tail)) if errors < bits else 1.0
    if not 0 <= lo <= hi <= 1:
        raise ValueError("BER 信頼区間の計算が未収束です。")
    return lo, hi


def brackets(rows: list[dict]) -> dict:
    """等間隔の合成掃引から単一の谷の両境界候補 [dBm] を独立に返す。"""
    empty = {"low_dbm": None, "high_dbm": None}
    if not rows or any(r["state"] not in ("below", "above", "uncertain") for r in rows):
        return empty
    x = [r["oma_dbm"] for r in rows]
    if not all(isfinite(v) for v in x) or any(
        abs(b - a - 0.1) > 1e-10 for a, b in zip(x, x[1:])
    ):
        return empty
    good = [i for i, r in enumerate(rows) if r["state"] == "below"]
    bad = [i for i, r in enumerate(rows) if r["state"] == "above"]
    if not good or any(good[0] < i < good[-1] for i in bad):
        return empty
    left = [i for i in bad if i < good[0]]
    right = [i for i in bad if i > good[-1]]
    return {
        "low_dbm": [x[left[-1]], x[good[0]]] if left else None,
        "high_dbm": [x[good[-1]], x[right[0]]] if right else None,
    }


def compare_interval(
    error: tuple[float, float], uncertainty: float, tolerance: float | None
) -> str:
    """同じ単位の符号付き誤差区間、追加の拡張不確かさ、両側許容幅による演習用判定。"""
    lo, hi = error
    if (
        not all(isfinite(v) for v in (lo, hi, uncertainty))
        or lo > hi
        or uncertainty < 0
    ):
        raise ValueError("誤差区間または不確かさが不正です。")
    if tolerance is None:
        return "pending"
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("許容幅は正の有限値が必要です。")
    if lo - uncertainty >= -tolerance and hi + uncertainty <= tolerance:
        return "inside"
    if lo - uncertainty > tolerance or hi + uncertainty < -tolerance:
        return "outside"
    return "pending"


def observation(
    pd: ob.TransportPD, power_w: float, rng: np.random.Generator
) -> ob.TransportSample:
    """例 13 と同じ不確かさで DC [A] と負荷込み複素応答 [A/W] を合成する。"""
    op = ob.operating_point(power_w, pd)
    sigma_i = fit_demo.SIGMA_CURRENT_A
    sigma_re, sigma_im = fit_demo.SIGMA_REAL_A_PER_W, fit_demo.SIGMA_IMAG_A_PER_W
    current = op.photocurrent_a + rng.normal(0, sigma_i)
    return ob.TransportSample(
        bias_v=pd.conditions.bias_v,
        average_power_w=power_w,
        photocurrent_a=current,
        sigma_current_a=sigma_i,
        responses=tuple(
            ob.TransportResponse(
                frequency_hz=f,
                response_a_per_w=ob.small_signal_response_a_per_w(f, op, pd)
                + complex(rng.normal(0, sigma_re), rng.normal(0, sigma_im)),
                sigma_real_a_per_w=sigma_re,
                sigma_imag_a_per_w=sigma_im,
            )
            for f in FREQUENCIES_HZ
        ),
    )


def record_run(
    tables: Tables,
    name: str,
    role: str,
    pd: ob.TransportPD,
    powers: tuple[float, ...],
    seed: int,
) -> tuple[ob.Acquisition, list[ob.TransportSample]]:
    """光入力 [W] ごとの DC を 1 行、RF を周波数 [Hz] ごとに 1 行記録する。"""
    cfg = pd.conditions
    if not powers or len(set(powers)) != len(powers):
        raise ValueError("空の系列または光入力の重複です。")
    if cfg.dark_current_a != 0 or cfg.dark_source is not None:
        raise ValueError("輸送校正用の合成表は固定暗電流 0 A 専用です。")
    conn = replace(EXPECTED, bias_v=cfg.bias_v, load_ohm=cfg.load_ohm)
    ob.TransportPDProvider(pd, conn)
    run = f"{name}-{cfg.bias_v:g}V-{cfg.load_ohm:g}ohm"
    if any(r["run_id"] == run for r in tables["runs"]):
        raise ValueError("同じ測定系列を複数の用途に割り当てられません。")
    acq = ob.Acquisition(device_id=name, source="synthetic", role=role, connection=conn)
    if role == "calibration":
        if cfg.bias_v not in fit_demo.TRAIN_BIASES_V or cfg.load_ohm != 50:
            raise ValueError("校正計画外の電圧または負荷です。")
    elif cfg.bias_v != 1.5 or cfg.load_ohm not in (50, 75):
        raise ValueError("検証計画外の電圧または負荷です。")
    tables["runs"].append(
        dict(
            run_id=run,
            device_id=name,
            role=role,
            source=acq.source,
            seed=seed,
            **asdict(conn),
        )
    )
    rng = np.random.default_rng(seed)
    samples = []
    for w in powers:
        row = observation(pd, w, rng)
        key = dict(run_id=run, average_power_w=w)
        tables["dc"].append(
            dict(
                **key,
                total_current_a=row.photocurrent_a,
                dark_offset_a=0.0,
                sigma_current_a=row.sigma_current_a,
            )
        )
        for h in row.responses:
            tables["rf"].append(
                dict(
                    **key,
                    frequency_hz=h.frequency_hz,
                    real_a_per_w=h.response_a_per_w.real,
                    imag_a_per_w=h.response_a_per_w.imag,
                    sigma_real_a_per_w=h.sigma_real_a_per_w,
                    sigma_imag_a_per_w=h.sigma_imag_a_per_w,
                )
            )
        samples.append(row)
    return acq, samples


def validation_metrics(
    acq: ob.Acquisition, samples: list[ob.TransportSample], pd: ob.TransportPD
) -> dict:
    """凍結後の予測と検証観測の差 [A, A/W, 度] を集計する。"""
    if acq.role != "validation" or not samples:
        raise ValueError("検証用の観測が必要です。")
    # TransportSample には負荷・波長・温度の列がないため系列の条件も照合する。
    expected = replace(EXPECTED, load_ohm=pd.conditions.load_ohm)
    expected.require_match(acq.connection)
    ob.TransportPDProvider(pd, expected)
    dc, complex_abs, phase = [], [], []
    for sample in samples:
        if sample.bias_v != pd.conditions.bias_v:
            raise ValueError("検証系列と予測の電圧が一致しません。")
        op = ob.operating_point(sample.average_power_w, pd)
        dc.append(op.photocurrent_a - sample.photocurrent_a)
        for h in sample.responses:
            pred = ob.small_signal_response_a_per_w(h.frequency_hz, op, pd)
            complex_abs.append(abs(pred - h.response_a_per_w))
            z = pred * h.response_a_per_w.conjugate()
            phase.append(degrees(atan2(z.imag, z.real)))
    return dict(
        dc_rmse_a=float(np.sqrt(np.mean(np.square(dc)))),
        h_rmse_a_per_w=float(np.sqrt(np.mean(np.square(complex_abs)))),
        max_abs_phase_deg=max(map(abs, phase)),
    )


def window(pd: ob.TransportPD) -> tuple[float, float]:
    """合成モデルの BER 両端 [dBm]。高側は校正範囲外の参考値も含む。"""
    provider = ob.TransportPDProvider(pd, EXPECTED)
    result = ob.receiver_oma_intervals_dbm(
        TARGET, ER_DB, provider, RX, GRID_DBM[0], GRID_DBM[-1], expected=EXPECTED
    )
    if (
        result.status != "completed"
        or result.required_oma_dbm is None
        or len(result.intervals) != 1
    ):
        raise ValueError("合成例で両端を確定できません。")
    span = result.intervals[0]
    if not span.upper_closed or any(
        reasons != {"ber"} for reasons in (span.lower_reasons, span.upper_reasons)
    ):
        raise ValueError("BER 以外の端点を比較できません。")
    return span.lower_dbm, span.upper_dbm


def ber_trial(
    tables: Tables,
    name: str,
    truth: ob.TransportPD,
    estimate: ob.TransportPD,
    seed: int,
) -> dict:
    """独立ビットの疑似計数と固定した予測を比較。実際の波形や符号列は生成しない。"""
    true_lo, true_hi = window(truth)
    pred_lo, pred_hi = window(estimate)
    rng = np.random.default_rng(seed)
    rows = []
    sweep = ob.receiver_sweep_oma(
        GRID_DBM, ER_DB, ob.TransportPDProvider(truth, EXPECTED), RX, expected=EXPECTED
    )
    for pt in sweep:
        errors = int(rng.binomial(BITS, pt.result.ber))
        lo, hi = count_interval(errors, BITS, len(GRID_DBM))
        state = "below" if hi <= TARGET else "above" if lo > TARGET else "uncertain"
        levels = pt.case.levels
        covered = min(POWERS_W) <= levels.p0_w and levels.p1_w <= max(POWERS_W)
        rows.append(
            dict(
                device_id=name,
                role="validation",
                oma_dbm=pt.oma_dbm,
                p0_w=levels.p0_w,
                p1_w=levels.p1_w,
                bits=BITS,
                errors=errors,
                lower_ber=lo,
                upper_ber=hi,
                state=state,
                in_power_range=covered,
            )
        )
    tables["ber"].extend(rows)
    supported = brackets([r for r in rows if r["in_power_range"]])
    interval = supported["low_dbm"]
    error = None if interval is None else [pred_lo - interval[1], pred_lo - interval[0]]
    return dict(
        seed=seed,
        truth_dbm=[true_lo, true_hi],
        pred_dbm=[pred_lo, pred_hi],
        simulated_brackets=brackets(rows),
        in_range_brackets=supported,
        low_error_interval_db=error,
        zero_error_points=sum(r["errors"] == 0 for r in rows),
        uncertain_points=sum(r["state"] == "uncertain" for r in rows),
    )


def dark_trial(
    tables: Tables,
    name: str,
    truth: ob.TransportPD,
    estimate: ob.TransportPD,
    model: ob.DarkCurrentModel,
) -> dict:
    """独立の暗電流・PSD 演習。検証用 PSD は積分して比較するだけにする。"""
    assert model.geometry is not None
    check = dark_demo.sample(model.geometry, 1.5, 300, "validation")
    for held in (check, dark_demo.sample(model.geometry, 1.5, 330, "validation")):
        tables["dark"].append(asdict(held) | asdict(held.geometry))
    try:
        model.evaluate(1.5, temperature_k=330)
    except ValueError:
        temp_status = "unsupported"
    else:
        raise RuntimeError("未校正の温度を受け入れています。")
    reference = ob.DarkCurrentModel(
        device_id=name,
        temperature_k=300,
        source="synthetic truth",
        voltages_v=(0.5, 2.0),
        currents_a=(19.8e-6, 42e-6),
    )

    def provider(
        pd: ob.TransportPD, branch: ob.DarkCurrentModel
    ) -> ob.TransportPDProvider:
        cfg = replace(pd.conditions, dark_current_a=None, dark_source=branch)
        return ob.TransportPDProvider(replace(pd, conditions=cfg), EXPECTED)

    actual = provider(truth, reference)
    prediction = provider(estimate, model)
    levels = dark_demo.TRIAL
    budget = ob.receiver_noise_budget(
        prediction.evaluate(levels), RX, expected=EXPECTED
    )
    residuals = []
    for label, w, terms in (
        ("dark", 0.0, None),
        ("P0", levels.p0_w, budget.level0),
        ("P1", levels.p1_w, budget.level1),
    ):
        point = actual.evaluate_dc(w)
        density = 2 * ob.Q_E * point.total_current_a
        hz = (0.0, 25e9, 50e9)
        for f in hz:
            tables["psd"].append(
                dict(
                    device_id=name,
                    role="validation",
                    level=label,
                    plane="pd_current",
                    sidedness="one",
                    unit="A^2/Hz",
                    floor="removed",
                    dc_excluded=True,
                    optical_power_w=w,
                    components="dark" if terms is None else "photo_dark",
                    frequency_hz=f,
                    density_a2_per_hz=density,
                )
            )
        observed = sqrt(float(np.trapezoid([density] * len(hz), hz)))
        if terms is None:
            predicted = sqrt(
                prediction.evaluate_dc(0).dark_shot_psd_a2_per_hz
                * RX.noise_bandwidth_hz
            )
        else:
            predicted = float(np.hypot(terms.photo_shot_rms_a, terms.dark_shot_rms_a))
        residuals.append(predicted - observed)
    return dict(
        temperature_330k=temp_status,
        held_out_dark_error_a=model.evaluate(1.5, temperature_k=300).total_current_a
        - check.current_a,
        shot_rms_error_a=residuals,
    )


def tone_trial(tables: Tables, name: str, truth: ob.TransportPD) -> float:
    """既知の基本波圧縮を注入し、振幅と電力の換算のみを確認する。"""
    hz, m = 50e9, 0.6
    h = abs(ob.small_signal_response_a_per_w(hz, ob.operating_point(0, truth), truth))
    recovered = []
    for w, loss in ((0.25e-3, 0.5), (0.5e-3, 1.0), (0.75e-3, 1.5)):
        peak = m * w * h * 10 ** (-loss / 20)
        power = peak**2 * EXPECTED.load_ohm / 2
        compression = 10 * log10((m * w * h) ** 2 * EXPECTED.load_ohm / (2 * power))
        tables["tone"].append(
            dict(
                device_id=name,
                role="validation",
                frequency_hz=hz,
                average_power_w=w,
                modulation_depth=m,
                peak_power_w=(1 + m) * w,
                reference_a_per_w=h,
                fundamental_power_w=power,
                compression_db=compression,
            )
        )
        recovered.append(compression)
    return float(max(abs(x - y) for x, y in zip(recovered, (0.5, 1, 1.5), strict=True)))


def rehearse() -> tuple[Tables, dict]:
    """校正を先に完了し、検証観測を予測器に渡さずに集計する。"""
    tables: Tables = {
        key: [] for key in ("runs", "dc", "rf", "dark", "psd", "tone", "ber")
    }
    summary: dict = dict(
        source="synthetic",
        schema="t12-demo-v1",
        model_tolerances=None,
        hardware_decision="pending",
        receiver=asdict(RX),
        expected=asdict(EXPECTED),
        er_db=ER_DB,
        target_ber=TARGET,
        alpha_per_curve=ALPHA,
        calibration_power_range_w=[min(POWERS_W), max(POWERS_W)],
        trials=dict(
            dc_rf="fixed_dark_0A",
            ber="fixed_dark_0A_gaussian_binomial",
            psd="coupled_dark_shot_only",
            tone="injected_compression_conversion_only",
        ),
        devices={},
    )
    low, high = dark_demo.fit(0.5, 300), dark_demo.fit(2.0, 300)
    for geometry_fit in (low, high):
        for s in geometry_fit.samples:
            tables["dark"].append(asdict(s) | asdict(s.geometry))
    for i, (name, truth) in enumerate(fit_demo.demo.devices().items()):
        seed = 2100 + 100 * i
        training = []
        for j, v in enumerate((1.2, 1.8)):
            at_bias = replace(truth, conditions=replace(truth.conditions, bias_v=v))
            acq, samples = record_run(
                tables, name, "calibration", at_bias, POWERS_W, seed + j
            )
            acq.require_calibration()
            training.extend(samples)
        fit = ob.fit_transport_pd(training, fit_demo.starting_devices())
        if fit.rank != len(fit.parameter_names):
            raise RuntimeError("輸送係数のランク不足。")
        estimate = fit.pd
        model = ob.DarkCurrentModel.from_fits(
            low,
            high,
            dark_demo.geometry(name, 24, 20),
            source="synthetic dark calibration",
        )
        metrics = {}
        for j, load in enumerate((50, 75)):
            ref = replace(truth, conditions=replace(truth.conditions, load_ohm=load))
            pred = replace(
                estimate, conditions=replace(estimate.conditions, load_ohm=load)
            )
            acq, held = record_run(
                tables,
                name,
                "validation",
                ref,
                tuple(i * 20e-6 for i in range(1, 51)),
                seed + 10 + j,
            )
            metrics[str(load)] = validation_metrics(acq, held, pred)
        check = fit_demo.validate(truth, estimate)
        summary["devices"][name] = dict(
            frozen_pd=asdict(estimate),
            frozen_dark_model=asdict(model),
            rank=fit.rank,
            weighted_rms=fit.weighted_rms,
            validation=metrics,
            rf50_1db_error_db=check.input_1db_error_db[50e9],
            max_bandwidth_error_hz=float(np.max(np.abs(check.bandwidth_error_hz))),
            dark=dark_trial(tables, name, truth, estimate, model),
            tone_max_conversion_error_db=tone_trial(tables, name, truth),
            ber=ber_trial(tables, name, truth, estimate, seed + 20),
        )
    for row in tables["dark"]:
        del row["geometry"]
    return tables, summary


def main() -> None:
    """合成結果を表示し、指定時のみ新規フォルダに CSV と JSON を出力する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="合成データの新規出力フォルダ")
    args = parser.parse_args()
    tables, summary = rehearse()
    print("T12 合成演習。実機精度の判定は保留。")
    for name, item in summary["devices"].items():
        print(
            f"仮想 {name}　輸送ランク {item['rank']}/4、校正残差 RMS {item['weighted_rms']:.4f}"
        )
        for load, values in item["validation"].items():
            print(
                f"  未使用 1.5 V・{load} Ω　DC RMSE {values['dc_rmse_a'] * 1e6:.4f} µA、複素応答 RMSE {values['h_rmse_a_per_w']:.6f} A/W"
            )
        ber = item["ber"]
        print(
            f"  モデル両端 {ber['pred_dbm'][0]:.6f}、{ber['pred_dbm'][1]:.6f} dBm（高側は校正範囲外）"
        )
        print(
            f"  模擬計数の感度側 {ber['in_range_brackets']['low_dbm']} dBm、高側 {ber['simulated_brackets']['high_dbm']} dBm（演習専用）"
        )
    print("未校正の 330 K と高入力側は保留。有限正弦波は換算のみ確認。")
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in tables.items():
            with (args.out / f"{name}.csv").open(
                "x", encoding="utf-8", newline=""
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (args.out / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
