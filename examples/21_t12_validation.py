"""T12 の合成演習。実測値の取り込みや実機の合否判定は行わない。"""

import argparse
import csv
from dataclasses import asdict, replace
from hashlib import sha256
from importlib import import_module
import json
from math import atan2, degrees, log10, sqrt
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import oma_ber as ob
from oma_ber._ber_validation import (
    brackets,
    compare_interval as compare_interval,
    count_interval as count_interval,
)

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
VALIDATION_W = tuple(i * 20e-6 for i in range(1, 51))
PROTOCOL = "t12-transport-v1"
CORRECTION = "SI-fixed-dark-subtraction-v1"
Tables = dict[str, list[dict]]


def observation(
    pd: ob.TransportPD,
    power_w: float,
    rng: np.random.Generator,
    parent: ob.TransportSeries,
    point_id: str,
) -> ob.TransportObservation:
    """例 13 と同じ不確かさで DC [A] と負荷込み複素応答 [A/W] を合成する。"""
    op = ob.operating_point(power_w, pd)
    sigma_i = fit_demo.SIGMA_CURRENT_A
    sigma_re, sigma_im = fit_demo.SIGMA_REAL_A_PER_W, fit_demo.SIGMA_IMAG_A_PER_W
    current = op.photocurrent_a + rng.normal(0, sigma_i)
    return ob.TransportObservation(
        parent=parent,
        point_id=point_id,
        dark_offset_a=0.0,
        average_power_w=power_w,
        total_current_a=current,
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


def series(name: str, role: str, conn: ob.Connection) -> ob.TransportSeries:
    """指定した素子・電圧 [V]・負荷 [Ω] の合成系列に識別子を付ける。"""
    key = f"{name}-{conn.bias_v:g}V-{conn.load_ohm:g}ohm"
    return ob.TransportSeries(
        protocol_id=PROTOCOL,
        condition_id=key,
        dataset_id="t12-synthetic",
        run_id=key,
        group_id=f"{name}-{conn.bias_v:g}V",
        replicate_id="1",
        branch_id="fixed-dark-0A",
        calibration_id="synthetic-v1",
        raw_id=key,
        acquisition=ob.Acquisition(
            device_id=name, source="synthetic", role=role, connection=conn
        ),
    )


def record_run(
    tables: Tables,
    name: str,
    role: str,
    pd: ob.TransportPD,
    powers: tuple[float, ...],
    seed: int,
) -> ob.TransportRun:
    """光入力 [W] ごとの DC を 1 行、RF を周波数 [Hz] ごとに 1 行記録する。"""
    cfg = pd.conditions
    if not powers or len(set(powers)) != len(powers):
        raise ValueError("空の系列または光入力の重複です。")
    if cfg.dark_current_a != 0 or cfg.dark_source is not None:
        raise ValueError("輸送校正用の合成表は固定暗電流 0 A 専用です。")
    conn = replace(EXPECTED, bias_v=cfg.bias_v, load_ohm=cfg.load_ohm)
    ob.TransportPDProvider(pd, conn)
    parent = series(name, role, conn)
    run = parent.run_id
    if any(r["run_id"] == run for r in tables["runs"]):
        raise ValueError("同じ測定系列を複数の用途に割り当てられません。")
    acq = parent.acquisition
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
    points = []
    raw = []
    for i, w in enumerate(powers):
        row = observation(pd, w, rng, parent, str(i))
        raw.append(
            (
                w,
                row.total_current_a,
                [
                    (h.frequency_hz, h.response_a_per_w.real, h.response_a_per_w.imag)
                    for h in row.responses
                ],
            )
        )
        key = dict(run_id=run, average_power_w=w)
        tables["dc"].append(
            dict(
                **key,
                total_current_a=row.total_current_a,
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
        points.append(row)
    # 合成元ログの値だけをハッシュ化し、同じログの別名を識別する。
    records = tuple(points)
    raw_sha256 = sha256(json.dumps(raw, allow_nan=False).encode()).hexdigest()
    return ob.TransportRun(
        series=parent,
        points=records,
        correction_id=CORRECTION,
        raw_sha256=raw_sha256,
        record_sha256=ob.TransportRun.digest(records, CORRECTION, raw_sha256),
    )


def validation_metrics(
    prediction: ob.FrozenTransportPrediction, runs: tuple[ob.TransportRun, ...]
) -> dict:
    """未使用系列をすべて検査してから DC [A]・RF [A/W] の誤差を集計する。"""
    saved = prediction.check_validation(runs)
    if len({run.series.acquisition.connection.load_ohm for run in runs}) != len(runs):
        raise ValueError("この演習では負荷 [Ω] ごとに検証系列が 1 つ必要です。")
    return {
        str(run.series.acquisition.connection.load_ohm): _metrics(
            run, saved[run.series.condition_id]
        )
        for run in runs
    }


def _metrics(run: ob.TransportRun, predictions: list[dict]) -> dict:
    by_power = {p["average_power_w"]: p for p in predictions}
    dc, complex_abs, phase = [], [], []
    for sample in run.points:
        point = by_power.get(sample.average_power_w)
        if point is None:
            continue
        dc.append(
            point["photocurrent_a"] - (sample.total_current_a - sample.dark_offset_a)
        )
        rf = {f: complex(*z) for f, z in point["rf"]}
        for h in sample.responses:
            if h.frequency_hz not in rf:
                continue
            pred = rf[h.frequency_hz]
            complex_abs.append(abs(pred - h.response_a_per_w))
            z = pred * h.response_a_per_w.conjugate()
            phase.append(degrees(atan2(z.imag, z.real)))
    return dict(
        dc_rmse_a=float(np.sqrt(np.mean(np.square(dc)))) if dc else None,
        h_rmse_a_per_w=float(np.sqrt(np.mean(np.square(complex_abs))))
        if complex_abs
        else None,
        max_abs_phase_deg=max(map(abs, phase), default=None),
    )


def prediction_scope(name: str) -> ob.PDApplicability:
    """例の光校正域 [W] と未使用の比較条件 [V, Ω, Hz] を手入力する。"""
    support = ob.PowerDomain((ob.PowerInterval(10e-6, 1e-3),), knots_w=POWERS_W)
    calibration = tuple(
        ob.OperatingRange(
            connection=replace(EXPECTED, bias_v=v),
            frequency_hz=50e9,
            level0=support,
            level1=support,
            average=support,
            basis=f"{name}-{v:g}V-50ohm、輸送モデルで光入力を補間",
        )
        for v in (1.2, 1.8)
    )
    # 光範囲は両校正行で共通。比較側で追加の光制限は設けない。
    plans = tuple(
        ob.PredictionPlan(
            reference=calibration[0],
            er_db=ER_DB,
            rx=RX,
            target=ob.OperatingRange(
                connection=replace(EXPECTED, load_ohm=load),
                frequency_hz=50e9,
                level0=ob.PowerDomain(),
                level1=ob.PowerDomain(),
                average=ob.PowerDomain(),
                basis="1.2・1.8 V 間の固定係数予測、負荷込み回路で比較",
            ),
        )
        for load in (50, 75)
    )
    return ob.PDApplicability(
        model_id=name,
        revision="example21-v1",
        branch_id="fixed-dark-0A",
        source="synthetic",
        calibration=calibration,
        predictions=plans,
    )


def transport_protocol(name: str) -> ob.TransportProtocol:
    """合成データの生成前に期待接続、校正群と未使用群、比較域 [W] を固定する。"""
    scope = prediction_scope(name)
    plans = []
    for row in scope.calibration:
        plans.append(
            ob.TransportRunPlan(
                expected=series(name, "calibration", row.connection),
                powers_w=POWERS_W,
                frequencies_hz=FREQUENCIES_HZ,
                scope=row,
                correction_id=CORRECTION,
            )
        )
    for prediction in scope.predictions:
        target = prediction.target
        plans.append(
            ob.TransportRunPlan(
                expected=series(name, "validation", target.connection),
                powers_w=VALIDATION_W,
                frequencies_hz=FREQUENCIES_HZ,
                scope=target,
                correction_id=CORRECTION,
                holdout_axis="bias_v"
                if target.connection.load_ohm == 50
                else "load_ohm",
                reference_id=series(
                    name, "calibration", prediction.reference.connection
                ).condition_id,
            )
        )
    return ob.TransportProtocol(
        protocol_id=PROTOCOL,
        device_id=name,
        model_id=f"transport-{name}",
        revision=scope.revision,
        branch_id=scope.branch_id,
        source=scope.source,
        conditions=fit_demo.CONDITIONS,
        plans=tuple(plans),
        er_db=ER_DB,
        rx=RX,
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


def ber_plan(name: str) -> ob.BERPlan:
    """未使用の 50 Ω 系列に別の BER ログと 0.1 dB 刻みの掃引を登録する。"""
    parent = series(name, "validation", EXPECTED)
    log_id = parent.run_id + "-ber"
    return ob.BERPlan(
        prediction_id=f"t12-{name}-v1",
        criterion_revision="demo-v1",
        series=replace(parent, run_id=log_id, raw_id=log_id),
        target_ber=TARGET,
        grid_dbm=GRID_DBM,
        bits=BITS,
        alpha=ALPHA,
    )


def ber_trial(
    tables: Tables,
    name: str,
    truth: ob.TransportPD,
    prediction: ob.FrozenTransportPrediction,
    seed: int,
) -> dict:
    """独立ビットの疑似計数と保存済みの予測を比較。実際の波形や符号列は生成しない。"""
    if prediction.protocol.source != "synthetic" or prediction.plan != ber_plan(name):
        raise ValueError("合成試料と予測対象が一致しません。")
    ber = prediction.ber
    span = ber["intervals"][0] if len(ber["intervals"]) == 1 else {}
    rng = np.random.default_rng(seed)
    sweep = ob.receiver_sweep_oma(
        GRID_DBM, ER_DB, ob.TransportPDProvider(truth, EXPECTED), RX, expected=EXPECTED
    )
    counts = tuple(
        (pt.oma_dbm, BITS, int(rng.binomial(BITS, pt.result.ber))) for pt in sweep
    )
    raw = sha256(json.dumps(counts).encode()).hexdigest()
    parent = prediction.plan.series
    observation = ob.BERObservation(
        series=parent,
        er_db=ER_DB,
        rx=RX,
        prediction_sha256=prediction.sha256,
        counts=counts,
        raw_sha256=raw,
        record_sha256=ob.BERObservation.digest(
            parent, prediction.sha256, counts, raw, er_db=ER_DB, rx=RX
        ),
    )
    comparison = prediction.compare_ber(observation)
    rows = comparison.pop("rows")
    for pt, row in zip(sweep, rows, strict=True):
        levels = pt.case.levels
        tables["ber"].append(
            dict(
                device_id=name,
                role="validation",
                oma_dbm=pt.oma_dbm,
                p0_w=levels.p0_w,
                p1_w=levels.p1_w,
            )
            | row
        )
    return dict(
        seed=seed,
        truth_dbm=list(window(truth)),
        observation_sha256=observation.record_sha256,
        raw_sha256=observation.raw_sha256,
        validation_status=ber["status"],
        validation_lower_dbm=span.get("lower_dbm"),
        validation_lower_reasons=span.get("lower_reasons"),
        validation_upper_dbm=span.get("upper_dbm"),
        validation_upper_reasons=span.get("upper_reasons"),
        design_high_dbm=ber["design_high_dbm"],
        provenance_reasons=ber["provenance_reasons"],
        simulated_brackets=brackets(rows),
        zero_error_points=sum(r["errors"] == 0 for r in rows),
        uncertain_points=sum(r["state"] == "uncertain" for r in rows),
        **comparison,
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


def rehearse(output: Path | None = None) -> tuple[Tables, dict]:
    """新規出力先または一時ディレクトリで予測の保存と独立した読出しを試す。"""
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        return _rehearse(output)
    with TemporaryDirectory() as tmp:
        return _rehearse(Path(tmp))


def _rehearse(output: Path) -> tuple[Tables, dict]:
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
    devices = fit_demo.demo.devices()
    frozen = {}
    for i, (name, truth) in enumerate(devices.items()):
        device_tables = {"runs": [], "dc": [], "rf": []}
        seed = 2100 + 100 * i
        protocol = transport_protocol(name)
        training = []
        for j, v in enumerate((1.2, 1.8)):
            at_bias = replace(truth, conditions=replace(truth.conditions, bias_v=v))
            training.append(
                record_run(
                    device_tables, name, "calibration", at_bias, POWERS_W, seed + j
                )
            )
        calibration = ob.TransportCalibration(
            protocol=protocol,
            runs=tuple(training),
            initial_pds=tuple(fit_demo.starting_devices()),
        )
        plan = ber_plan(name)
        path = output / f"prediction-{name}.json"
        pin = ob.write_transport_prediction(path, calibration, plan)
        # 校正外を含む参考解は検証用の予測値・誤差と分ける。
        reference = window(calibration.provider(plan.series.condition_id).pd)
        frozen[name] = device_tables, calibration.fit, reference, pin

    # 観測を開く前に予測ファイルごとの照合値を別に記録する。
    with (output / "predictions.sha256").open("x", encoding="ascii") as manifest:
        for name, (_, _, _, pin) in frozen.items():
            manifest.write(f"{pin}  prediction-{name}.json\n")

    # 両素子の予測を固定してから未使用系列を開く。
    for i, (name, truth) in enumerate(devices.items()):
        seed = 2100 + 100 * i
        device_tables, fit, reference, pin = frozen[name]
        path = output / f"prediction-{name}.json"
        prediction = ob.read_transport_prediction(
            path, pin, transport_protocol(name), ber_plan(name)
        )
        estimate = fit.pd
        model = ob.DarkCurrentModel.from_fits(
            low,
            high,
            dark_demo.geometry(name, 24, 20),
            source="synthetic dark calibration",
        )
        held = []
        for j, load in enumerate((50, 75)):
            ref = replace(truth, conditions=replace(truth.conditions, load_ohm=load))
            held.append(
                record_run(
                    device_tables, name, "validation", ref, VALIDATION_W, seed + 10 + j
                )
            )
        for key, rows in device_tables.items():
            tables[key].extend(rows)
        metrics = validation_metrics(prediction, tuple(held))
        check = fit_demo.validate(truth, estimate)
        summary["devices"][name] = dict(
            prediction_id=prediction.plan.prediction_id,
            prediction_file=path.name,
            prediction_sha256=pin,
            validation_records={run.series.run_id: run.record_sha256 for run in held},
            frozen_pd=asdict(estimate),
            frozen_dark_model=asdict(model),
            rank=fit.rank,
            weighted_rms=fit.weighted_rms,
            validation=metrics,
            rf50_1db_error_db=check.input_1db_error_db[50e9],
            max_bandwidth_error_hz=float(np.max(np.abs(check.bandwidth_error_hz))),
            dark=dark_trial(tables, name, truth, estimate, model),
            tone_max_conversion_error_db=tone_trial(tables, name, truth),
            ber=ber_trial(tables, name, truth, prediction, seed + 20)
            | {"pred_dbm": list(reference)},
        )
    for row in tables["dark"]:
        del row["geometry"]
    return tables, summary


def main() -> None:
    """合成結果を表示し、指定時のみ新規フォルダに CSV と JSON を出力する。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="合成データの新規出力フォルダ")
    args = parser.parse_args()
    tables, summary = rehearse(args.out)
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
            f"  検証用の予測上端 {ber['validation_upper_dbm']:.6f} dBm"
            f"（{', '.join(ber['validation_upper_reasons'])}）"
        )
        print(
            f"  設計用 H [dBm] {ber['design_high_dbm']}"
            f"（出典による保留理由 {', '.join(ber['provenance_reasons'])}）"
        )
        print(
            f"  模擬計数の感度側 {ber['in_range_brackets']['low_dbm']} dBm、高側 {ber['simulated_brackets']['high_dbm']} dBm（演習専用）"
        )
    print("未校正の 330 K と高入力側は保留。有限正弦波は換算のみ確認。")
    if args.out is not None:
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
