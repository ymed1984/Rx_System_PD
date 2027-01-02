# RX_System_PD — OMA から BER と受信可能範囲を求める

Si フォトニクス受信器の設計検討用 Python パッケージです。NRZ/OOK の光入力をフォトダイオード（PD）の端子電流に変換し、雑音、判定しきい値、Q、BER を計算します。目標 BER を満たす受信 OMA の区間を探索し、感度側と高入力側を何が制限するか調べられます。

**2027-01-01　改訂計画 v0.6 の P3 まで実装完了。** この作業ツリーで全 1,032 件の試験に合格しました。数値例は仮想素子と合成データによる検証です。実機の精度と設計適合は保留中です。

[受信器の使い方](docs/RECEIVER_GUIDE.md) ｜ [計算原理](docs/OMA_BER_PHYSICS.md) ｜ [実装と試験](docs/OMA_BER_IMPLEMENTATION.md) ｜ [実測開始条件](docs/T12_MEASUREMENT_VALIDATION.md#readiness) ｜ [English reference](docs/REFERENCE_EN.md)

## 最初の実行

Python 3.12 以上と `uv` を使い、リポジトリのルートで実行します。

```bash
uv sync --frozen
uv run --frozen python examples/01_nrz_oma_to_ber.py
uv run --frozen python examples/04_required_oma.py
uv run --frozen python examples/17_receiver_oma_search.py
```

例 01 は単点計算、例 04 は線形 PD での必要 OMA の逆算です。例 17 は高入力側の制約を変えて区間を比較します。

### Python から使う

```python
from oma_ber import Photodiode, Receiver, calculate_ber_from_oma, required_oma_dbm

pd = Photodiode(
    responsivity_a_per_w=0.8,
    dark_current_a=1e-9,
    bandwidth_3db_hz=40e9,
)
rx = Receiver(
    noise_bandwidth_hz=25e9,
    input_current_noise_density_a_per_sqrt_hz=10e-12,
    rin_db_per_hz=-150,
)
oma_dbm = required_oma_dbm(target_ber=1e-6, er_db=6.0, pd=pd, rx=rx)
result = calculate_ber_from_oma(oma_dbm=oma_dbm, er_db=6.0, pd=pd, rx=rx)
print(f"受信 OMA {oma_dbm:.3f} dBm、Q {result['q_rx']:.3f}、BER {result['ber']:.3e}")
```

必要 OMA は約 **−17.169 dBm** です。表示時だけ丸め、順算には元の値を使います。この例では信号の帯域低下を省略し、雑音帯域を 25 GHz と指定しています。逆算に指定できる目標は `1e-290 <= target_ber < 0.5` です。

## 何を調べたいか

| 目的 | 入口と読み方 | 実行例 |
|---|---|---|
| 線形 PD の感度や受光感度への依存を調べる | [基本 API と作図](docs/OMA_BER_IMPLEMENTATION.md#サンプル一覧) | 01〜06 |
| 静的圧縮、帯域低下、正弦波の RF 圧縮を比べる | [80 GHz PD の設計試算](docs/PD_DESIGN_80GHZ.md) | 09〜11 |
| 電荷輸送モデルの DC・小信号 RF と係数推定を再現する | [Level 2 の式](docs/PD_LEVEL2_MODEL.md)・[合成データによる校正](docs/PD_LEVEL2_PHASE3.md) | 12・13 |
| 光入力と接続を固定し、PD と受信器を個別に評価する | [光入力と PD](docs/RECEIVER_GUIDE.md#pd)・[RX 単点](docs/RECEIVER_GUIDE.md#rx)・[輸送モデル](docs/RECEIVER_GUIDE.md#transport) | 14〜16 |
| 受信 OMA の成立区間と端点理由を調べる | [掃引と逆算](docs/RECEIVER_GUIDE.md#search)・[暗電流の掃引](docs/RECEIVER_GUIDE.md#transport-search) | 17・18 |
| 端子表、雑音スペクトル、暗電流を扱う | [端子表と PSD](docs/RECEIVER_GUIDE.md#measured-pd)・[形状と接合電圧](docs/RECEIVER_GUIDE.md#dark-physics) | 19・20 |
| 校正系列を分け、予測を保存してから未使用条件と比較する | [出典と設計用 H](docs/RECEIVER_GUIDE.md#evidence)・[T12 合成演習](docs/T12_MEASUREMENT_VALIDATION.md#demo) | [21](examples/21_t12_validation.py) |
| BER 計数から複数の谷、欠測、片側打切りを判定する | [観測区間の規則](docs/T12_MEASUREMENT_VALIDATION.md#observed-windows) | [22](examples/22_observed_ber_windows.py) |

全実行ファイルと対応するテストは [サンプル一覧](docs/OMA_BER_IMPLEMENTATION.md#サンプル一覧) にあります。

## 結果の読み方

**受信 OMA** は PD 入力の光 1 と光 0 の差 `P1 − P0` [W] です。消光比（ER）は `P1 / P0` を dB で表します。OMA [dBm] は差を W で計算してから換算します。電力の単位 dBm と、比や区間幅の単位 dB を区別します。

低入力での受光感度 [A/W] は光パワーを光電流に変換する係数です。光と暗電流によるショット雑音、TIA の入力換算電流雑音、光源の相対強度雑音（RIN）を各レベルで評価します。雑音帯域 [Hz] は雑音の分散を積分する帯域です。判定電流差を両レベルの RMS 雑音の和で割った受信 Q は分離の目安で、BER はしきい値の両側で誤る確率の加重平均です。[式と仮定](docs/OMA_BER_PHYSICS.md)

**区間の下端 L と上端 H** は受信 OMA [dBm]、同じ成立区間の幅 W は H − L [dB] です。高入力側は BER の再悪化、定格、圧縮、校正域、探索範囲などで終わります。例えば [例 17](examples/17_receiver_oma_search.py) の仮想 PD では、同じ感度でも上端の意味が変わります。

| 条件 | L [dBm] | 数値上端 [dBm] | 上端の理由 |
|---|---:|---:|---|
| 電流差の圧縮を 1 dB 以下に制限 | −13.604 | −1.940 | `swing_compression` |
| 光 1 を静的圧縮点 1 mW 以下に制限 | −13.604 | −1.256 | `static_p1` |
| 上の任意制約を省略 | −13.604 | +10.000 | `search`。ここで探索を終了 |

`receiver_oma_intervals_dbm` では `status`、各端の開閉・理由、`excluded_ranges`、`unresolved_ranges` を確認します。`completed` は数値探索の終了を表します。有限刻みでは未知の狭い谷を見逃す場合があります。

- 試算は `purpose="exploration"`、登録した未使用条件への予測は `"validation"`、裏付けのある範囲での設計評価は `"design"` を使います。
- 合成データ、手入力だけの出典、独立検証が未結合の条件では `design_high_dbm` は `None` です。[設計用 H の成立条件](docs/RECEIVER_GUIDE.md#evidence) を参照してください。
- 例 21 は単一谷の登録予測と完全な計数ログを照合します。例 22 は観測された谷ごとに候補を残し、連続性を確認できない幅を保留します。観測の集計だけで設計用 H は承認されません。

## 実装の区切りと次工程

受信器の計算は等確率の NRZ/OOK とスカラーのガウス雑音近似に基づきます。時間波形・符号依存の ISI、PAM4、規格適合判定は対象外です。Level 2 の有限変調周期解（Phase 4）と実測ファイルの汎用読込みは未実装です。

次工程は [T12 の開始条件](docs/T12_MEASUREMENT_VALIDATION.md#readiness) の照合です。対象素子・回路、光と電気の基準面、80 GHz の負荷、定格・保護条件、機器校正と予備系列の記録が必要です。静的圧縮点 1 mW や上の探索結果を実機の印加上限に使えません。[予備測定で決める項目](docs/T12_MEASUREMENT_VALIDATION.md#pilot) と [事前記入票](docs/T12_MEASUREMENT_VALIDATION.md#decision) を参照してください。

## 検証と資料

```bash
uv run --frozen pytest -q
uv run --frozen ruff check .
```

- [引き継ぎと再現手順](docs/SESSION_HANDOFF.md) に、3 層の役割、設計値と合成例の区別、確認コマンドをまとめています。
- [3 層化の実装記録](docs/execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#revision-v06) と [試験結果](docs/execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#regression-v06) から、R01〜R13 の変更点と限界を確認できます。
- [完了資料と現行資料の対応表](docs/completed/README.md) から、旧計画、当時のレビュー、実装依頼文をたどれます。
