"""合成素子の暗電流の識別性と仮想 A・B の電圧帰還を確認する。"""

from dataclasses import replace
from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from examples._transport_demo import devices
import oma_ber as ob

EXPECTED = import_module("examples.16_transport_receiver").EXPECTED
RX = ob.Receiver(50e9, 10e-12, -150, symbol_rate_baud=100e9)
TRIAL = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-8), 6)


def geometry(name: str, area_um2: float, perimeter_um: float) -> ob.JunctionGeometry:
    """例の単位 µm² と µm を m² と m に換算する。"""
    return ob.JunctionGeometry(
        device_id=name,
        process_id="synthetic",
        area_m2=area_um2 * 1e-12,
        perimeter_m=perimeter_um * 1e-6,
    )


def sample(
    device: ob.JunctionGeometry, bias_v: float, temperature_k: float, role: str
) -> ob.DarkSample:
    """接合逆電圧 [V] ごとの仮定。温度倍率は合成用の指定値。"""
    scale = {300.0: 1.0, 330.0: 1.8}[temperature_k]
    ja = (1 + 2 * bias_v) * 1e5  # A/m²
    jl = 0.5 + 0.5 * bias_v  # A/m
    return ob.DarkSample(
        geometry=device,
        junction_bias_v=bias_v,
        temperature_k=temperature_k,
        current_a=scale * (ja * device.area_m2 + jl * device.perimeter_m),
        sigma_a=1e-8,
        floor_a=1e-9,
        role=role,
    )


def fit(
    bias_v: float, temperature_k: float, *, proportional: bool = False
) -> ob.DarkGeometryFit:
    """合成校正系列の接合逆電圧 [V] と温度 [K] をそろえて推定する。"""
    if proportional:
        # 同じ接合を並列に増やすと面積と周長は同じ倍率で増える。
        shapes = [(8 * n, 12 * n) for n in (1, 2, 3, 4)]
    else:
        shapes = [
            (width * length, 2 * (width + length))
            for width, length in ((2, 4), (2, 8), (4, 4), (5, 8), (6, 6))
        ]
    return ob.fit_dark_geometry(
        [
            sample(geometry(f"cal-{i}", a, p), bias_v, temperature_k, "calibration")
            for i, (a, p) in enumerate(shapes)
        ]
    )


def branch(name: str, temperature_k: float) -> ob.DarkCurrentModel:
    """校正に使用しなかった 4 × 6 µm 素子の暗電流枝を作る。"""
    return ob.DarkCurrentModel.from_fits(
        fit(0.5, temperature_k),
        fit(2.0, temperature_k),
        geometry(name, 24, 20),
        source="合成・面積と周長の2項",
    )


def sensitivity_dbm(provider: ob.TransportPDProvider) -> float:
    """目標 BER 10⁻¹² の感度側を −16〜−11 dBm で探索する。"""
    result = ob.receiver_oma_intervals_dbm(
        1e-12, 6, provider, RX, -16, -11, expected=EXPECTED
    )
    if result.status != "completed" or result.required_oma_dbm is None:
        raise RuntimeError("合成例で必要 OMA を確定できません。")
    return result.required_oma_dbm


def main() -> None:
    """識別性と光入力による暗電流の変化を示す。実機精度は未評価。"""
    print("合成データのみ。校正は接合 0.5 V と 2 V、別素子・接合 1.5 V で検証")
    for proportional in (False, True):
        result = fit(0.5, 300, proportional=proportional)
        label = "比例系列" if proportional else "独立系列"
        print(
            f"{label}　ランク {result.rank}、特異値 {result.singular_values[0]:.6g}、{result.singular_values[1]:.6g}"
        )
        if result.rank < 2:
            print(
                f"  寄与は分離不能。先頭素子の合計のみ {result.fitted_currents_a[0] * 1e6:.6f} µA"
            )
    for temp in (300, 330):
        model = branch("held-out", temp)
        assert model.geometry is not None
        check = sample(model.geometry, 1.5, temp, "validation")
        point = model.evaluate(1.5, temperature_k=temp)
        assert (
            point.area_current_a is not None and point.perimeter_current_a is not None
        )
        print(
            f"{temp} K　面積 {point.area_current_a * 1e6:.3f} µA、周長 {point.perimeter_current_a * 1e6:.3f} µA、合計 {point.total_current_a * 1e6:.3f} µA、検証誤差 {point.total_current_a - check.current_a:+.2e} A"
        )
    print(
        "仮想 A・B は同じ合成暗電流枝。輸送係数固定、外部 1.5 V、300 K、DC 10 Ω、RF 60 Ω"
    )
    print("受信 OMA −8 dBm、ER 6 dB、100 GBd、雑音帯域 50 GHz、独立白色近似")
    for name, pd in devices().items():
        cfg = replace(pd.conditions, dark_current_a=None, dark_source=branch(name, 300))
        coupled = replace(pd, conditions=cfg)
        provider = ob.TransportPDProvider(coupled, EXPECTED)
        dark = provider.evaluate_dc(0).dark_current_a
        # 比較用の定数は連立時の無照射電流と一致させる。
        fixed = replace(pd, conditions=replace(pd.conditions, dark_current_a=dark))
        control = ob.TransportPDProvider(fixed, EXPECTED)
        case = provider.evaluate(TRIAL, frequency_hz=50e9)
        rx = ob.evaluate_receiver(case, RX, expected=EXPECTED)
        pure = case.level1.photocurrent_a - case.level0.photocurrent_a
        print(
            f"仮想 {name}　暗時 {dark * 1e6:.6f} µA、光 0・1 の暗電流 {case.level0.dark_current_a * 1e6:.6f}、{case.level1.dark_current_a * 1e6:.6f} µA"
        )
        print(
            f"  純光電流差 {pure * 1e6:.6f} µA、端子電流差 {case.delta_i_a * 1e6:.6f} µA、Q {rx.q_rx:.6f}、BER {rx.ber:.6e}"
        )
        base = sensitivity_dbm(control)
        required = sensitivity_dbm(provider)
        print(
            f"  必要 OMA（目標 BER 10⁻¹²）固定 {base:.6f} dBm、連立 {required:.6f} dBm、差 {required - base:+.6f} dB"
        )


if __name__ == "__main__":
    main()
