"""仮想 A・B の端子表を作り、表から除外した入力で順算と比較する。"""

from dataclasses import replace
from importlib import import_module
from math import log10
from pathlib import Path
import sys
from typing import Literal

from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from examples._transport_demo import devices
import oma_ber as ob

EXPECTED = import_module("examples.16_transport_receiver").EXPECTED
RX = ob.Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
FREQUENCIES_HZ = (0.0, 25e9, 50e9, 80e9)


def terminal_table(name: str, pd: ob.TransportPD) -> ob.MeasuredPDProvider:
    """仮想の端子総電流 [A]、微分・複素光電応答 [A/W] を 2.5 µW 刻みで作る。"""
    # 例 12 側で接続を記録し、RX 側の仕様は例 16 から別に取得する。
    c = pd.conditions
    if c.dark_source is not None:
        raise ValueError("例 19 の端子表は固定暗電流のみを扱います。")
    acquired = ob.Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id=f"{c.total_capacitance_f * 1e15:g}fF",
        bias_v=c.bias_v,
        dc_path_resistance_ohm=c.dc_path_resistance_ohm,
        series_resistance_ohm=c.series_resistance_ohm,
        load_ohm=c.load_ohm,
        temperature_k=300,
        wavelength_m=c.wavelength_m,
    )
    rows = []
    for i in range(401):
        power_w = i * 2.5e-6
        point = ob.operating_point(power_w, pd)
        rows.append(
            ob.TerminalSample(
                optical_power_w=power_w,
                total_current_a=point.total_current_a,
                dc_slope_a_per_w=point.differential_responsivity_a_per_w,
                response_a_per_w=tuple(
                    ob.small_signal_response_a_per_w(f, point, pd)
                    for f in FREQUENCIES_HZ
                ),
            )
        )
    return ob.MeasuredPDProvider(
        acquisition=ob.Acquisition(
            device_id=name,
            source="例12 合成端子表",
            role="calibration",
            connection=acquired,
        ),
        dc_kind="terminal_fixed_dark",
        rf_kind="loaded_absolute",
        samples=tuple(rows),
        frequencies_hz=FREQUENCIES_HZ,
    )


def rf_1db_w(table: ob.MeasuredPDProvider) -> float:
    """50 GHz の低入力振幅から 1 dB 圧縮する平均光入力 [W] を求める。"""
    reference = abs(table.response_a_per_w(0, 50e9))

    def residual(power_w: float) -> float:
        return 20 * log10(abs(table.response_a_per_w(power_w, 50e9)) / reference) + 1

    return float(brentq(residual, 0, 1e-3, xtol=1e-16))


def synthetic_psd(case: ob.PDCase, *, include_rin: bool = False) -> ob.MeasuredPSD:
    """片側ショット PSD [A²/Hz] に、指定時のみ背景光ゼロの合成 RIN を加える。"""
    assert case.acquisition is not None
    acquisition = replace(
        case.acquisition,
        source="合成ショット雑音＋RIN" if include_rin else "合成ショット雑音",
    )

    def spectrum(level: ob.PDLevel, role: Literal["P0", "P1"]) -> ob.CurrentPSD:
        density = 2 * ob.Q_E * level.total_current_a
        conditions = None
        if include_rin:
            # 合成する測定側の条件。照合先の RX を変更してもこの記録は固定する。
            rin_db_per_hz = -150.0
            conditions = ob.RINConditions(
                source_id="laser-A",
                source_revision="bias-v1",
                rin_reference="total",
                rin_db_per_hz=rin_db_per_hz,
                noise_bandwidth_hz=50e9,
                signal_power_w=level.optical_power_w,
                background_power_w=0,
            )
            amplitude_a = (
                level.differential_responsivity_a_per_w * level.optical_power_w
            )
            density += amplitude_a**2 * ob.rin_db_per_hz_to_linear(rin_db_per_hz)
        return ob.CurrentPSD(
            acquisition=acquisition,
            optical_power_w=level.optical_power_w,
            level=role,
            components="photo_dark_rin" if include_rin else "photo_dark",
            rin_conditions=conditions,
            plane="pd_current",
            floor="removed",
            unit="A^2/Hz",
            sidedness="one",
            independent=True,
            dc_excluded=True,
            frequencies_hz=(0.0, RX.noise_bandwidth_hz),
            densities_a2_per_hz=(density, density),
        )

    return ob.MeasuredPSD(
        level0=spectrum(case.level0, "P0"), level1=spectrum(case.level1, "P1")
    )


def rin_check(table: ob.MeasuredPDProvider) -> None:
    """受信 OMA −13.6 dBm で、同一光源の PSD 置換と RIN 変更時の試算を示す。"""
    light = ob.OpticalInput(
        source_plane="pd",
        purpose="R06",
        oma_w=ob.dbm_to_watt(-13.6),
        er_db=6,
        source_id="laser-A",
        source_revision="bias-v1",
    )
    case = table.evaluate(light, frequency_hz=50e9)
    recorded = synthetic_psd(case, include_rin=True)
    same = ob.evaluate_receiver(case, RX, expected=EXPECTED, measured_psd=recorded)
    # 別の RIN 条件では光・暗ショットだけの表を使い、白色 RIN を再計算する。
    changed = ob.evaluate_receiver(
        case,
        replace(RX, rin_db_per_hz=-130),
        expected=EXPECTED,
        measured_psd=synthetic_psd(case),
    )
    print("  仮想 A　−13.6 dBm、背景光 0 W、総光基準")
    print(f"  −150 dB/Hz、RIN 込み PSD で BER {same.ber:.6e}")
    print(f"  −130 dB/Hz、ショット PSD と白色 RIN で BER {changed.ber:.6e}")


def linear_dark_check() -> None:
    """接合暗電流表と線形光電流源を連立し、端子電流差 [A] を照合する。"""
    connection = replace(EXPECTED, dc_path_resistance_ohm=60)
    iv = ob.DarkIVTable(
        acquisition=ob.Acquisition(
            device_id="linear",
            source="合成 I–V",
            role="calibration",
            connection=connection,
        ),
        voltage_plane="junction",
        current_sign="reverse_positive",
        voltages_v=(0.0, 2.0),
        currents_a=(1e-6, 2.001e-3),
    )
    levels = ob.nrz_levels_from_oma_er(1e-3, 6)
    low = iv.solve_linear_dc(levels.p0_w, 0.9)
    high = iv.solve_linear_dc(levels.p1_w, 0.9)
    print("独立の線形例　OMA 1 mW、暗電流の傾き 1 mS、DC・RF ともに 60 Ω")
    print(
        f"  純光電流差 {(high.photocurrent_a - low.photocurrent_a) * 1e6:.6f} µA、端子総電流差 {(high.total_current_a - low.total_current_a) * 1e6:.6f} µA"
    )
    print(
        f"  DC 微分 {low.dc_slope_a_per_w:.6f} A/W、RF の 0 Hz 極限 {low.rf_zero_hz_a_per_w:.6f} A/W"
    )


def main() -> None:
    """例 16 の入力で合成表からの予測と輸送モデルの順算を比較する。"""
    trial = ob.nrz_levels_from_oma_er(ob.dbm_to_watt(-8), 6)
    print("合成表のみ。端子 DC、負荷込み 50 GHz、ER 6 dB、100 GBd、暗電流 0 A")
    print("検証点は節点外の受信 OMA −8 dBm。雑音帯域 50 GHz、測定精度は未評価")
    for name, pd in devices().items():
        table = terminal_table(name, pd)
        case = table.evaluate(trial, frequency_hz=50e9)
        check = ob.TransportPDProvider(pd, EXPECTED).evaluate(trial, frequency_hz=50e9)
        ref = ob.evaluate_receiver(check, RX, expected=EXPECTED)
        white = ob.evaluate_receiver(case, RX, expected=EXPECTED)
        result = ob.evaluate_receiver(
            case, RX, expected=EXPECTED, measured_psd=synthetic_psd(case)
        )
        print(
            f"仮想 {name}　50 GHz 小信号 1 dB 平均入力 {rf_1db_w(table) * 1e3:.6f} mW"
        )
        print(
            f"  DC 差 {case.delta_i_a * 1e6:.6f} µA、利得 {result.bandwidth_gain:.8f}、Q {result.q_rx:.6f}"
        )
        print(
            f"  BER 順算 {ref.ber:.7e}、表＋白色 {white.ber:.7e}、表＋合成 PSD {result.ber:.7e}"
        )
        print(
            f"  順算に対する Q の相対差 {result.q_rx / ref.q_rx - 1:+.3e}、BER の相対差 {result.ber / ref.ber - 1:+.3e}"
        )

        search = ob.receiver_oma_intervals_dbm(
            1e-12, 6, table, RX, -14, -13, expected=EXPECTED
        )
        if search.required_oma_dbm is None:
            raise RuntimeError("合成表の感度側で最小 OMA を確定できません。")
        print(
            f"  目標 BER 10⁻¹² の感度側（表＋白色、−14〜−13 dBm） {search.required_oma_dbm:.6f} dBm"
        )
        if name == "A":
            rin_check(table)
    linear_dark_check()


if __name__ == "__main__":
    main()
