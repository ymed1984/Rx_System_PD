"""仮想 PD の TIA・暗電流の単点比較と、背景光がある場合の RIN 基準の比較。"""

from dataclasses import replace
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oma_ber import (
    Connection,
    OpticalInput,
    PDCase,
    Photodiode,
    Receiver,
    StaticPDProvider,
    dbm_to_watt,
    evaluate_receiver,
    receiver_noise_budget,
)


def main() -> None:
    """例 11 と同じ光入力で雑音内訳 [nA RMS] としきい値 [µA]、BER を示す。"""
    # 仮想 PD の特性を取得した条件。例 14 と同じ仮定を置く。
    acquired = Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id="synthetic-80GHz",
        bias_v=1.5,
        dc_path_resistance_ohm=10,
        series_resistance_ohm=10,
        load_ohm=50,
        temperature_k=300,
        wavelength_m=1550e-9,
    )
    pd = Photodiode(
        0.9, 1e-9, 80e9, saturation_model="static_1db", saturation_power_w=1e-3
    )
    trial = OpticalInput(
        source_plane="pd", purpose="例 11 の単点", oma_w=dbm_to_watt(-8.0), er_db=6.0
    )

    # RX の試験仕様から別途指定する。負荷と等価雑音帯域は比較中も固定する。
    expected = Connection(
        optical_plane="PD input",
        electrical_plane="load current",
        circuit_id="synthetic-80GHz",
        bias_v=1.5,
        dc_path_resistance_ohm=10,
        series_resistance_ohm=10,
        load_ohm=50,
        temperature_k=300,
        wavelength_m=1550e-9,
    )
    rx = Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
    provider = StaticPDProvider(pd, acquired)
    budget = receiver_noise_budget(provider.evaluate(trial), rx, expected=expected)
    print("仮想 PD　受信 OMA −8 dBm、ER 6 dB、100 GBd、等価雑音帯域 50 GHz")
    print("独立白色雑音、PD から TIA 入力への雑音伝達 1。単位は nA RMS")
    for label, terms in enumerate((budget.level0, budget.level1)):
        print(
            f"光 {label}  光ショット {terms.photo_shot_rms_a * 1e9:.3f}、"
            f"暗ショット {terms.dark_shot_rms_a * 1e9:.3f}、TIA {terms.tia_rms_a * 1e9:.3f}、"
            f"RIN {terms.rin_rms_a * 1e9:.3f}、合計 {terms.total_rms_a * 1e9:.3f}"
        )

    def show(label: str, data: PDCase, receiver: Receiver) -> None:
        result = evaluate_receiver(data, receiver, expected=expected)
        ber = "アンダーフロー" if result.ber_underflow else f"{result.ber:.6e}"
        print(
            f"{label}  暗雑音 {result.noise_budget.level0.dark_shot_rms_a * 1e9:.3f} nA RMS、"
            f"しきい値 {result.threshold_a * 1e6:.6f} µA、Q {result.q_rx:.6f}、BER {ber}"
        )

    case = provider.evaluate(trial, frequency_hz=50e9)
    print(
        f"DC 電流差 {case.delta_i_a * 1e6:.6f} µA、"
        f"50 GHz 信号利得 {case.response.signal_gain:.6f}"
    )
    print("同じ端子値で TIA 雑音密度だけを変更（暗電流 1 nA）")
    show("10 pA/√Hz", case, rx)
    show(
        "20 pA/√Hz", case, replace(rx, input_current_noise_density_a_per_sqrt_hz=20e-12)
    )
    print("固定暗電流だけを変更（TIA 10 pA/√Hz）")
    for dark_na in (1, 4, 1000):
        device = replace(pd, dark_current_a=dark_na * 1e-9)
        changed = StaticPDProvider(device, acquired).evaluate(trial, frequency_hz=50e9)
        show(f"{dark_na} nA", changed, rx)

    # R05 の独立した例。送信 ER は背景光を加える前の値。
    linear = StaticPDProvider(Photodiode(0.9, 1e-9, 80e9), acquired)
    light = OpticalInput(
        source_plane="tx",
        purpose="一定背景光での RIN 比較",
        oma_w=dbm_to_watt(-13),
        er_db=6.0,
        background_power_w=100e-6,
    )
    data = linear.evaluate(light, frequency_hz=50e9)
    print(
        f"線形 PD　送信 OMA −13 dBm、損失 0 dB、背景光 100 µW、"
        f"送信 ER {light.signal_levels.er_db:g} dB、受信 ER {light.levels.er_db:.6f} dB"
    )
    for reference, label in (("total", "総光基準"), ("signal", "送信光基準")):
        result = evaluate_receiver(data, rx, expected=expected, rin_reference=reference)
        print(f"{label}  BER {result.ber:.6e}")


if __name__ == "__main__":
    main()
