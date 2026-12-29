"""入射光と従来型 PD の端子値を比較する。回路の BER 評価は含めない。"""

from math import log10
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oma_ber import Connection, OpticalInput, Photodiode, StaticPDProvider, dbm_to_watt


def main() -> None:
    """例 11 の仮定で光量 [mW]、電流 [mA]、片側 PSD [A²/Hz] を表示する。"""
    # These connection labels and values are illustrative, not measured.
    connection = Connection(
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
        responsivity_a_per_w=0.9,
        dark_current_a=1e-9,
        bandwidth_3db_hz=80e9,
        saturation_model="static_1db",
        saturation_power_w=1e-3,
    )
    provider = StaticPDProvider(pd, connection=connection)
    dark = provider.evaluate_dc(0.0)
    print("仮想 PD、固定暗電流、独立な白色ショット雑音（片側）")
    print(
        f"暗時  総電流 {dark.total_current_a * 1e9:g} nA、暗 PSD {dark.dark_shot_psd_a2_per_hz:.9e} A²/Hz"
    )
    trial = OpticalInput(source_plane="pd", purpose="静的 1 dB 点", p1_w=1e-3, er_db=6)
    case = provider.evaluate(trial, frequency_hz=50e9)
    print(
        f"{trial.purpose}  入射 OMA {case.levels.oma_w * 1e3:.6f} mW、ER {case.levels.er_db:g} dB"
    )
    for i, point in enumerate((case.level0, case.level1)):
        print(
            f"光 {i}  {point.optical_power_w * 1e3:.6f} mW、"
            f"暗補正後 {point.photocurrent_a * 1e3:.6f} mA、"
            f"微分 {point.differential_responsivity_a_per_w:.6f} A/W、"
            f"光 PSD {point.photo_shot_psd_a2_per_hz:.6e} A²/Hz"
        )
    ratio = case.photocurrent_ratio_linear
    assert ratio is not None
    print(
        f"DC 電流差 {case.delta_i_a * 1e3:.6f} mA、圧縮 {case.modulation_compression_db:.6f} dB、"
        f"50 GHz 信号利得 {case.response.signal_gain:.6f}"
    )
    print(
        f"表示用の換算 OMA {case.equivalent_oma_w * 1e3:.6f} mW"
        f"（基準 {case.reference_responsivity_a_per_w:g} A/W）、"
        f"光換算 ER（光電流比の 10 log 表示）{10 * log10(ratio):.6f} dB"
    )

    high = OpticalInput(
        source_plane="tx",
        purpose="高入力",
        oma_w=dbm_to_watt(2.0),
        er_db=6,
        losses_db=(3.0,),
    )
    result = provider.evaluate(high)
    print(
        f"{high.purpose}  送信 +2 dBm、損失 3 dB、感度余裕の控除なし。"
        f"光 1 は {result.levels.p1_w * 1e3:.6f} mW、静的点まで {result.static_p1_margin_db:+.6f} dB"
    )


if __name__ == "__main__":
    main()
