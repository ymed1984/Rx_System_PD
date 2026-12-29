# OMA-to-BER Tool

## Purpose

This package implements a Python-based optical modulation amplitude (OMA) to bit error ratio (BER) calculator for Si photonics photodiode receiver discussions.

The current MVP is a simplified scalar NRZ/OOK Gaussian-noise model. It converts optical OMA and extinction ratio (ER) into optical 0/1 powers, photodiode currents, level-dependent noise, receiver Q estimate, BER, and required OMA for a target BER.

## 日本語ドキュメント

- [光入力から BER までの物理原理](docs/OMA_BER_PHYSICS.md) では、光電変換、雑音、静的圧縮、帯域低下、判定しきい値を、文献と数値例を交えて説明します。
- [OMA–BER 計算の実装と再現手順](docs/OMA_BER_IMPLEMENTATION.md) では、原理とコードの対応、設定方法、結果の読み方、計算例とテストを確認できます。
- [80 GHz PD の設計試算](docs/PD_DESIGN_80GHZ.md) では、0.9 A/W、静的圧縮点 1 mW の PD について、RF 基本波の圧縮と NRZ の動作範囲を比較します。
- [Level 2 の等価モデル](docs/PD_LEVEL2_MODEL.md) で、蓄積電荷を使う DC・小信号 RF 計算、条件付き逆算、仮想 PD 2 例の再現方法を確認できます。
- [仮想 PD の比較と合成データによる校正](docs/PD_LEVEL2_PHASE3.md) で、Phase 3 のグラフ、校正手順、未使用バイアスでの検証結果を説明します。実機精度は未評価です。
- [T12 実測検証の準備と予行演習](docs/T12_MEASUREMENT_VALIDATION.md) に、測定条件、データ形式、校正用と検証用の分割、合否基準の決め方と仮想 A・B の模擬計数結果をまとめています。

## Installation

This repository is configured for Python 3.12 or newer and `uv`.

```bash
uv sync
```

The package uses a `src/oma_ber/` layout. Tests are configured to import from `src` when run from the repository root.

## Minimal Example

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

result = calculate_ber_from_oma(
    oma_dbm=-10.0,
    er_db=6.0,
    pd=pd,
    rx=rx,
)

print(result["q_rx"], result["ber"])

oma_dbm = required_oma_dbm(target_ber=1e-6, er_db=6.0, pd=pd, rx=rx)
print(f"Required OMA at the PD input: {oma_dbm:.3f} dBm")
```

With these illustrative parameters the required OMA is **−17.169 dBm**.
Keep the unrounded value when checking the achieved BER. The search defaults
to −40 through +10 dBm. It returns the lower bound if that already meets the
target and raises `ValueError` if no OMA in the allowed range meets it.

## PD 単独での評価（3 層化の B）

[例 14](examples/14_pd_characteristics.py) では、仮想 PD の暗時と光 0・光 1 を
`Receiver` なしで評価します。下の接続条件は例示用です。温度や負荷を変えたときの
特性は、この静的モデルからは予測できません。

```python
from oma_ber import Connection, OpticalInput, Photodiode, StaticPDProvider

connection = Connection(
    optical_plane="PD input", electrical_plane="load current",
    circuit_id="synthetic-80GHz", bias_v=1.5,
    dc_path_resistance_ohm=10, series_resistance_ohm=10, load_ohm=50,
    temperature_k=300, wavelength_m=1550e-9,
)
pd = Photodiode(
    responsivity_a_per_w=0.9, dark_current_a=1e-9, bandwidth_3db_hz=80e9,
    saturation_model="static_1db", saturation_power_w=1e-3,
)
provider = StaticPDProvider(pd, connection)
dark = provider.evaluate_dc(0.0)
trial = OpticalInput(source_plane="pd", purpose="静的 1 dB 点", p1_w=1e-3, er_db=6)
case = provider.evaluate(trial, frequency_hz=50e9)
print(dark.dark_shot_psd_a2_per_hz, case.levels.oma_w, case.delta_i_a)
```

光入力は次の 4 組から 1 組を指定します。PD 入力端での値が既知なら、
各関数が返す `NRZLevels` を直接 `provider.evaluate` に渡せます。

| 指定する量 | 変換関数 |
|---|---|
| OMA [W] と ER [dB] | `nrz_levels_from_oma_er` |
| 光 0 と光 1 [W] | `nrz_levels_from_p0_p1` |
| 等確率の平均光入力 [W] と ER [dB] | `nrz_levels_from_average_er` |
| 光 1 [W] と ER [dB] | `nrz_levels_from_p1_er` |

- `OpticalInput` は指定値、基準面、目的を保存します。`source_plane="tx"` のときだけ
  `losses_db=(3.0,)` などで両端に共通の物理損失を指定できます。
  一定の背景光 `background_power_w` は PD 入力端で両端に加えます。
  `pd_input_oma_dbm` で感度余裕を引いた予算値は高入力の検査には使いません。
- `PDLevel` の `photocurrent_a` は暗補正後、`total_current_a` は暗電流を含みます。
  光・暗のショット雑音は独立な白色源と仮定し、片側 PSD [A²/Hz] を個別に返します。
- `PDCase` の `delta_i_a` は帯域適用前の DC 光電流差です。上例の入射 OMA は
  0.748811 mW、圧縮後の電流差を 0.9 A/W で割った表示用の換算 OMA は 0.642089 mW です。
  `PDResponse` の `signal_gain` は平均光入力での信号振幅利得です。
  `frequency_hz=None` は帯域評価を省略し、0 Hz は帯域データを必要とします。
- 新しい `Connection` は 9 項目を明示します。旧 API で未指定だった条件を自動補完しません。
  光量の相対許容差は通常 10⁻¹² です。差の丸めと接続条件の詳細は
  [3 層化計画の 3.1 節・5.1 節](docs/execplans/OMA_BER_THREE_LAYER_EXECPLAN.md) にあります。

## RX の単点評価（3 層化の C）

[例 15](examples/15_receiver_analysis.py) では、同じ PD の端子値を使って TIA 雑音を比較し、
続いて固定暗電流だけを変えます。次のコードは上の例 14 の `provider` を使います。
取得条件と照合する `expected` は RX の試験仕様から別途指定します。

```python
from oma_ber import Receiver, dbm_to_watt, evaluate_receiver, receiver_noise_budget

expected = Connection(
    optical_plane="PD input", electrical_plane="load current",
    circuit_id="synthetic-80GHz", bias_v=1.5,
    dc_path_resistance_ohm=10, series_resistance_ohm=10, load_ohm=50,
    temperature_k=300, wavelength_m=1550e-9,
)
rx = Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
trial = OpticalInput(source_plane="pd", purpose="RX 単点", oma_w=dbm_to_watt(-8), er_db=6)
budget = receiver_noise_budget(provider.evaluate(trial), rx, expected=expected)
case = provider.evaluate(trial, frequency_hz=50e9)
result = evaluate_receiver(case, rx, expected=expected)
print(budget.level0.total_rms_a, result.threshold_a, result.q_rx, result.ber)
```

- `receiver_noise_budget` は信号応答を使わず、光・暗ショット、TIA、RIN の独立な
  白色雑音を各レベルで分散加算します。`NoiseBudget.level0` と `level1` は A RMS です。
  PD 電流源から TIA 入力への雑音伝達は 1 と仮定し、RIN は各端点の微分受光感度で換算します。
  両入口とも接続の欠落・不一致を拒否します。[F の測定 PSD](#measured-pd) を渡す場合は、
  含有成分を白色モデルから外してから残りの分散を加算します。
- `evaluate_receiver` は、100 GBd なら 50 GHz の信号振幅利得を DC 電流差に 1 回掛けます。
  信号帯域評価を省略する場合はレートと評価周波数をともに省略します。帯域表付きの BER は
  レートが必須です。明示した 0 Hz は省略扱いになりません。
- `ReceiverResult` は `noise_budget`、判定電流としきい値 [A]、Q、BER、Q 換算 BER を返します。
  `optimize_threshold=False` で中点判定を選べます。深い飽和時は `effective_delta_i_a` を
  参照してください。数値計算で BER が 0 になった場合は `ber_underflow` または
  `ber_from_q_underflow` で識別できます。

上例の総雑音は光 0 で 2.424991 µA RMS、光 1 で 3.128426 µA RMS、
最適しきい値は 111.025744 µA です。Q は約 21.62 で、TIA 雑音密度を 10 から
20 pA/√Hz に変えると約 12.57 まで低下します。固定負荷での Gaussian 近似による試算です。

## TransportPD の単点評価（3 層化の E）

[例 16](examples/16_transport_receiver.py) は例 12 の仮想 A・B を各 1 回校正し、
同じ RX で比較します。リポジトリのルートで次のように実行できます。

```python
from examples._transport_demo import devices
from oma_ber import Connection, Receiver, TransportPDProvider, evaluate_receiver
from oma_ber import dbm_to_watt, nrz_levels_from_oma_er

pd = devices()["A"]
c = pd.conditions
acquired = Connection(
    optical_plane="PD input", electrical_plane="load current", circuit_id="20fF",
    bias_v=c.bias_v, dc_path_resistance_ohm=c.dc_path_resistance_ohm,
    series_resistance_ohm=c.series_resistance_ohm, load_ohm=c.load_ohm,
    temperature_k=300, wavelength_m=c.wavelength_m,
)
expected = Connection(
    optical_plane="PD input", electrical_plane="load current", circuit_id="20fF",
    bias_v=1.5, dc_path_resistance_ohm=10, series_resistance_ohm=10,
    load_ohm=50, temperature_k=300, wavelength_m=1550e-9,
)
levels = nrz_levels_from_oma_er(dbm_to_watt(-8), 6)
case = TransportPDProvider(pd, acquired).evaluate(levels, frequency_hz=50e9)
rx = Receiver(50e9, 10e-12, -150.0, symbol_rate_baud=100e9)
result = evaluate_receiver(case, rx, expected=expected)
print(result.signal_method, result.q_rx, result.ber)
```

両モデルの暗電流は 0 A です。基準面、20 fF の回路 ID、温度 300 K は照合用の仮定です。
光 0・光 1 の定常光電流と局所微分を雑音計算に使います。信号利得は、平均光入力での
負荷込み複素応答の大きさを同じ動作点の DC 微分で割った値です。輸送と RC の効果を
含むので、半電力帯域を使った追加の減衰は不要です。

| 受信 OMA −8 dBm、ER 6 dB | 50 GHz 利得 | 判定電流差 [µA] | Q | 最適 BER |
|---|---:|---:|---:|---:|
| 仮想 A | 0.845384 | 117.874274 | 21.295270 | 6.230569 × 10⁻¹⁰¹ |
| 仮想 B | 0.832293 | 116.947972 | 21.090105 | 4.863497 × 10⁻⁹⁹ |

これらは Gaussian 近似の数値例です。平均 0.5 mW の別条件では両者の最適 BER が
アンダーフローします。測定での無誤りを意味しません。実機精度は未評価です。

- `TransportPointError` は物理解が存在しない入力、`TransportConvergenceError` は
  数値的に未解決の入力を示します。`stage` と `optical_power_w` で失敗箇所を確認できます。
- DC 経路と RF 経路の違いで利得が 1 を超えると、受動減衰を仮定する NRZ 判定では
  `NRZDomainError` を返します。複素応答と白色雑音は引き続き確認できます。
- 逆算は下の [例 18](examples/18_transport_oma_search.py) で同じ輸送係数を使って実行できます。

## 受信 OMA の掃引と逆算（3 層化の D）

[例 17](examples/17_receiver_oma_search.py) では、例 11 の仮想 PD を使い、
目標 BER $10^{-12}$ を満たす受信 OMA と高入力側の制約を調べます。
上の B・C で作成した従来型の `provider`、`rx`、`expected` を使う例です。

```python
from oma_ber import receiver_sweep_oma, receiver_oma_intervals_dbm

rows = receiver_sweep_oma([-15, -13, -8], 6, provider, rx, expected=expected)
for row in rows:
    print(row.oma_dbm, row.case.delta_i_a, row.result.ber)

search = receiver_oma_intervals_dbm(
    1e-12, 6, provider, rx, expected=expected, max_modulation_compression_db=1.0
)
print(search.status, search.intervals, search.required_oma_dbm)
print(search.excluded_ranges, search.unresolved_ranges, search.failures)
```

単純掃引は各点の指定順と重複を保ち、定格超過も余裕 [dB] で確認できます。
逆算は光 1・平均光の定格と帯域表の有効域を常に適用します。
次の 3 行は ER 6 dB、100 GBd、暗電流 1 nA、雑音帯域 50 GHz での試算です。

| 選んだ制約 | 成立区間 [dBm] | 高入力側を決めた条件 |
|---|---|---|
| `max_modulation_compression_db=1` | [−13.603573, −1.939813] | 光電流差が線形値から 1 dB 低下 |
| `limit_to_saturation=True` | [−13.603573, −1.256276] | 光 1 が静的な圧縮点 1 mW に到達 |
| 両方省略 | [−13.603573, +10] | 指定した探索範囲の終端 |

この例で両方を選ぶと電流差の制約が先に効きます。+10 dBm まで探索した結果から
実機の許容入力は決められません。RF 基本波の 1 dB 点はこの逆算に使いません。

- 各区間の `lower_closed`・`upper_closed` は端を含むかを示します。端の理由は
  `lower_reasons`・`upper_reasons` に重なった制約も含めて残ります。
- `completed` は指定した手順の完了です。既定の候補間隔は最大 0.25 dB で、
  任意の狭い成立域の検出は保証できません。節点、最大刻み、試行数は
  `knots_dbm`、`max_step_db`、`evaluations` で確認できます。
- `no_domain` は評価可能な範囲が空です。未収束や試行予算（既定 10,000 点）の
  超過は `partial` です。未解決域より低い側で最小値が確定する場合があります。
  低側が未解決なら `infimum_oma_dbm` と `required_oma_dbm` はともに `None` です。
  最初の下端が開いている場合は下限だけを返し、必要 OMA は `None` です。
- 従来の `oma_intervals_dbm`・`required_oma_dbm` は戻り値と例外を維持します。
  詳しい判定例は [実装計画 10.2 節](docs/execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#search-check) にあります。

## TransportPD の逆算と暗電流掃引（3 層化の E）

[例 18](examples/18_transport_oma_search.py) は例 12 の仮想 A・B を暗電流 0 A で各 1 回校正し、
同じ探索で従来型と比較します。上の例 16 相当の `pd`、`acquired`、`expected`、`rx` を使えます。

```python
from oma_ber import TransportPDProvider, receiver_oma_intervals_dbm

transport = TransportPDProvider(pd, acquired)
search = receiver_oma_intervals_dbm(1e-12, 6, transport, rx, expected=expected)
print(search.status, search.required_oma_dbm, search.intervals)
```

目標 BER $10^{-12}$、ER 6 dB、100 GBd、暗電流 0 A、外部逆バイアス 1.5 V、
DC 経路 10 Ω、RF 経路 60 Ω、雑音帯域 50 GHz での計算例です。

| 仮想 PD | BER で決まる成立区間 [dBm] | 電流差圧縮 ≤ 1 dB の上端 [dBm] | 光 1 ≤ 静的 1 dB 点の上端 [dBm] |
|---|---:|---:|---:|
| A | [−13.627557, +9.783346] | −2.058455 | −1.256276 |
| B | [−13.621414, +4.058822] | −1.842095 | −1.256276 |

高入力では DC 光電流差の圧縮と負荷込み信号利得の低下により BER が再び増加します。
表の右 2 列は `max_modulation_compression_db=1` と `limit_to_saturation=True`
を個別に選んだ結果です。静的 1 dB 点はその動作条件で再計算します。
光 1・平均光の定格が既知なら `TransportPDProvider` に `max_level1_power_w`、
`max_average_power_w` を指定します。定格も実測の校正範囲も与えていないため、
この例の高入力側はモデルによる試算です。

暗電流を 0 A から 100 µA に増やすと、必要 OMA の増分は従来型 0.576747 dB、
A 0.583282 dB、B 0.584304 dB でした。従来型では暗ショット雑音だけが変わります。
A・B では暗時の接合逆バイアスも 1 mV 低下します。各モデルで外部電圧を 1 mV 上げて
暗時の接合電圧を復元した対照計算との差は、A 0.000215 dB、B 0.000185 dB です。
[計画書 9.2 節](docs/execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#dark-sweep) に 5 条件の結果を示します。

非正の接合逆バイアスや有限電荷を保てない境界は `physical_limit` の開端です。
利得 1 の等号を許す `nrz_limit` と区別します。予測外の `PDPointError` は発生点だけを
除外し、その両隣の未確認範囲を `unresolved_ranges` に残します。
[モデルガイド](docs/PD_LEVEL2_MODEL.md) に境界の算出方法があります。

<a id="measured-pd"></a>

## 実測特性の受け入れ（3 層化の F）

[例 19](examples/19_measured_pd.py) は仮想 A・B の順算から端子表を作り、
校正に使わない光入力で表の補間と元の順算を照合します。**実測データは未提供です。**

```bash
uv run python examples/19_measured_pd.py
```

ER 6 dB、受信 OMA −8 dBm、100 GBd、負荷 50 Ω、雑音帯域 50 GHz、
固定暗電流 0 A の結果です。小信号 1 dB 点は 50 GHz での平均光入力です。

| 仮想 PD | 小信号 1 dB [mW] | 表の DC 電流差 [µA] | 表の信号利得 | 順算 BER | 表と合成 PSD の BER |
|---|---:|---:|---:|---:|---:|
| A | 0.330084 | 139.432886 | 0.845384 | 6.23057 × 10⁻¹⁰¹ | 6.23070 × 10⁻¹⁰¹ |
| B | 0.262325 | 140.512976 | 0.832293 | 4.86350 × 10⁻⁹⁹ | 4.86380 × 10⁻⁹⁹ |

表の Q の相対差は A で −4.51 × 10⁻⁸、B で −1.41 × 10⁻⁷ です。
Q が約 21 のガウス分布の裾ではわずかな Q の変化でも BER の相対差が大きくなります。
同じ端子表で光・暗の白色ショット項を、それらの和から作った PSD に置換すると BER は一致します。
この比較は合成表の補間と雑音計算の確認に限ります。

### 入力表の作り方

- `Acquisition` に素子 ID、出典、校正・検証の区分と実際の `Connection` を記録します。
  1 表は 1 条件です。予測に使えるのは `role="calibration"` のみです。
  機器ごとの形式変換、単位の換算、条件ごとの仕分けは表を作る前に行います。
- `MeasuredPDProvider` には `dc_kind="terminal_fixed_dark"` を指定し、
  `TerminalSample` を光入力 [W] の昇順で渡します。0 W の行が暗電流です。
  各行に電圧降下込みの端子総電流の大きさ [A] とその微分 [A/W] を 1 回記録します。
  DC は電流と微分を通る区分 3 次式で補間し、負の微分を生じる区間を拒否します。
- RF は `rf_kind="loaded_absolute"` と周波数列 [Hz] を指定し、
  各行に同じ順序で負荷込みの絶対複素応答 [A/W] を渡します。実部・虚部を光入力に対して
  線形補間します。周波数の補間、生の S21 や正規化 S21 の使用、極の追加はできません。
  RF 列がない表は `rf_kind="none"` とします。明示した 0 Hz は RF 負荷での値です。
- DC 欠測後の最初の行に `gap_before=True`、RF の欠測セルに `None` を指定します。
  欠測の両側をつなぐ補間と外挿は行いません。光 1・平均光定格と静的 1 dB 点は別項目です。
  この表は [既存の掃引と逆算](examples/17_receiver_oma_search.py) にも渡せます。節点が多いと
  評価回数が増えるため、探索範囲と `status`、`unresolved_ranges` を確認してください。

### 雑音と電圧依存の暗電流

単点の `receiver_noise_budget` と `evaluate_receiver` には、各光レベルの
`CurrentPSD` をまとめた `MeasuredPSD` を渡せます。電流 PSD [A²/Hz] は平均電流を除き、
0 Hz から雑音帯域まで連続した片側、または正負対称の両側の表にします。
成分・基準面・雑音床・適用済みの極を明示します。PD 面で残る単一極だけを積分時に適用できます。
光入力の異なる照射時 PSD は流用できません。掃引と逆算の雑音は従来の独立白色近似です。

| `components` | 置換する項 | 別に計算する白色項 |
|---|---|---|
| `dark` | 照射時にも変わらないと確認した暗雑音 | 光ショット、RIN、TIA |
| `photo_dark` | 光＋暗 | RIN、TIA |
| `photo_dark_rin` | 光＋暗＋電流換算した RIN | TIA |
| `system` | 同一 RX の全系 | なし |

`measured_rms_a` に含まれる各内訳は `None` です。実測でゼロという意味はありません。
[計画書 4.3 節](docs/execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#noise) に積分と置換の数値例があります。

`DarkIVTable` は温度ごとに電圧基準面、逆電流の符号、逆電圧 [V] と電流 [A] を記録します。
`current_a` で暗時の大きさを取得できます。接合電圧の表に限り `solve_linear_dc` で
線形光電流源と DC 経路を連立し、純光電流、共通暗時補正後の電流、DC 微分、RF の 0 Hz 極限を
比較できます。下の G では接合表から 1 区間を選んで輸送モデルに接続できます。

<a id="dark-physics"></a>

## 暗電流の面積・周長依存性と輸送モデルへの接続（3 層化の G）

[例 20](examples/20_dark_current_physics.py) は合成データで暗電流の寄与を推定し、
仮想 A・B に同じ暗電流枝を接続します。実測データによる精度検証は未実施です。

```bash
uv run python examples/20_dark_current_physics.py
```

### 面積と周長を分けられる条件

[層 3 の計算](src/oma_ber/dark_current.py) は接合逆電圧 [V]・温度 [K]・工程をそろえ、
暗電流 [A] を **面積密度 [A/m²] × 接合面積 [m²] ＋ 周長密度 [A/m] × 周長 [m]** と仮定します。
`JunctionGeometry` で幾何と ID、`DarkSample` で接合電圧・温度・電流の大きさ・
標準不確かさ・測定下限・校正と検証の区分を指定します。

`fit_dark_geometry` は標準不確かさで重みを付け、列の大きさをそろえて特異値とランクを計算します。
校正用の観測だけを使い、測定下限以下の打ち切り値をゼロとして回帰することはありません。
標準不確かさは受信雑音に加算しません。

| 系列 | ランク | 言えること |
|---|---:|---|
| 幅と長さを変えた長方形 5 種 | 2 / 2 | 2 項の非負最小二乗推定が可能 |
| 同じ接合の並列数を変更 | 1 / 2 | 同じ面積・周長比の合計のみ推定可能。各係数は `None` |
| 幅固定で長さだけ変更し、定数漏れも未知とする | 2 / 3 | 3 項の分離は不能。`rank_with_offset` で診断 |

`DarkCurrentModel.from_fits` で同じ温度の 2 電圧間を線形補間します。
合成例では 0.5 V と 2 V を校正に使い、別素子（24 µm²、20 µm）の接合 1.5 V で照合しました。

| 温度 | 面積分 [µA] | 周長分 [µA] | 合計 [µA] |
|---|---:|---:|---:|
| 300 K | 9.60 | 25.00 | 34.60 |
| 330 K | 17.28 | 45.00 | 62.28 |

各温度は別々に校正しています。330 K の倍率 1.8 は合成用の仮定です。
この分離だけでバルクや表面での発生機構、トンネル電流の割合は決まりません。

### 暗電流の供給元と受信計算

既存の固定暗電流を使う場合は `TransportConditions.dark_current_a` [A] を指定します。
接合 I–V の 1 区間または層 3 のモデルを使う場合は、以下のように供給元を切り替えます。
`pd` は校正済みの `TransportPD`、`connection` は実際の接続条件です。

```python
from dataclasses import replace
from oma_ber import DarkCurrentModel, TransportPDProvider

branch = DarkCurrentModel(
    device_id="A",
    source="合成例 300 K",
    temperature_k=300,
    voltages_v=(0.5, 2.0),
    currents_a=(19.8e-6, 42.0e-6),
)
# 接合表を使う場合は branch = table.junction_model(segment=0)
conditions = replace(pd.conditions, dark_current_a=None, dark_source=branch)
provider = TransportPDProvider(replace(pd, conditions=conditions), connection)
level = provider.evaluate_dc(0.5e-3)
print(level.photocurrent_a, level.dark_current_a, level.decision_current_a)
```

- 固定値と暗電流枝の併用、端子電圧表の再補正、校正電圧外への外挿、温度の混用を拒否します。
  従来の輸送係数の校正は固定暗電流で行い、接続後は係数を固定します。
- `photocurrent_a` は純光電流、`dark_current_a` は照射時の接合電圧における暗電流、
  `decision_current_a` は端子総電流から共通の無照射時電流を引いた値です。
  光・暗ショット雑音は各局所電流で求め、RIN は総電流の微分で換算します。
- 暗電流枝は蓄積電荷に寄与しない独立な並列枝と仮定します。信号には DC と RF それぞれの
  電圧帰還を含めます。ショット雑音には従来の独立白色・伝達 1 の近似を維持します。
  光レベルによって暗電流が変化する場合、暗時 PSD の一律流用はできません。

例 20 の外部バイアスは 1.5 V です。暗時にも DC 経路 10 Ω に電圧降下があるため、
接合 1.5 V での 34.600 µA に対して無照射時の電流は 34.594880 µA です。
これと同じ電流を固定した対照と、照射に応じて変化させた結果を比較します。

| 仮想 PD | 純光電流差 [µA] | 端子電流差 [µA] | 固定時の必要 OMA [dBm] | 連立時の必要 OMA [dBm] |
|---|---:|---:|---:|---:|
| A | 139.430675 | 139.410043 | −13.407515 | −13.403937 |
| B | 140.511676 | 140.490883 | −13.401010 | −13.397425 |

電流差は受信 OMA −8 dBm、必要 OMA は目標 BER 10⁻¹² の感度側です。
ER 6 dB、100 GBd、RF 経路 60 Ω、雑音帯域 50 GHz としました。
構造変更に伴う容量・輸送係数の変化は含めていません。
[計画書 8.1 節](docs/execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#dark-validation) に検算と実測に向けた課題を示します。

## Physical Model

OMA is the optical modulation amplitude in watts or dBm. For NRZ/OOK it is the difference between the optical 1 level and optical 0 level:

```text
OMA = P1 - P0
```

ER is the extinction ratio:

```text
ER = P1 / P0
```

Given OMA and ER, the model calculates:

```text
P0 = OMA / (ER - 1)
P1 = ER * OMA / (ER - 1)
Pavg = (P0 + P1) / 2
```

In the default linear model, photodiode responsivity converts optical power to current.

```text
I0 = Rpd * P0
I1 = Rpd * P1
Delta_I = Rpd * OMA
```

The receiver combines independent RMS noise currents at each optical level.
The equivalent noise bandwidth `Bn` in Hz sets how much noise is integrated.
Shot noise depends on photocurrent and dark current. The transimpedance
amplifier (TIA) contributes input-referred current noise at both levels.
Relative intensity noise (RIN) describes fractional optical power fluctuations
per unit bandwidth. Its RMS current increases with optical power in linear mode.

```text
shot noise = sqrt(2 * q * (I + I_dark) * Bn)
TIA noise = input_current_noise_density * sqrt(Bn)
RIN noise = Rpd * P * sqrt(RIN_linear * Bn)
total noise = sqrt(shot^2 + TIA^2 + RIN^2)
```

BER is the average probability of a wrong decision for equally likely 0 and 1
bits. Each current level has a Gaussian distribution with mean `mu` and RMS
noise `sigma`. A current above the threshold `gamma` is decoded as 1.

```text
BER = 0.5 * [Q((gamma - mu0) / sigma0) + Q((mu1 - gamma) / sigma1)]
Q(x) = 0.5 * erfc(x / sqrt(2))
```

By default, `ber` uses the single threshold that minimizes BER between
`mu0` and `mu1`. The solver locates the crossing of the two log densities
on a normalized interval. It selects the best endpoint if there is no
crossing, and the midpoint for equal noise. Use `optimize_threshold=False`
in `calculate_ber_from_oma` to force midpoint detection.

The dimensionless receiver Q measures current separation relative to the
sum of the RMS noise currents. The separate `ber_from_q` estimate is
independent of the threshold setting. It agrees with the optimum BER for
equal noise and can differ when the noise levels are unequal.

```text
Q_rx = (mu1 - mu0) / (sigma1 + sigma0)
BER_Q = 0.5 * erfc(Q_rx / sqrt(2))
```

At −17 dBm with the example parameters, the optimized threshold is
13.2341 µA and BER is 3.94887 × 10⁻⁷. Midpoint detection gives
4.14667 × 10⁻⁷, while the Q estimate gives 3.94923 × 10⁻⁷.

## Static photodiode saturation

The default `saturation_model="linear"` keeps `saturation_power_w` as metadata.
Select `"static_1db"` and supply one PD-input optical power `Pc` in watts.
This simplified model defines Pc by a 1 dB reduction in dark-subtracted DC
photocurrent relative to the low-power extrapolation, using a current amplitude
ratio of `10**(-1/20)`. Optical power ratios still use `10 log10`.

For equally likely NRZ bits, the same point determines all reference levels.
With `E = 10**(er_db/10)`, the optical powers in W are

```text
P1 = Pc
P0 = Pc / E
Pavg = Pc * (1 + 1/E) / 2
OMA = Pc * (1 - 1/E)
```

```python
from oma_ber import Photodiode, Receiver, oma_intervals_dbm, saturation_levels

pd = Photodiode(
    responsivity_a_per_w=0.8,
    dark_current_a=1e-9,
    saturation_model="static_1db",
    saturation_power_w=100e-6,
)
rx = Receiver(25e9, 10e-12, -150)
levels = saturation_levels(er_db=6.0, pd=pd)
print(levels.p1_w, levels.pavg_w, levels.oma_w)
print(oma_intervals_dbm(1e-12, 6.0, pd, rx))
print(oma_intervals_dbm(1e-12, 6.0, pd, rx, limit_to_saturation=True))
```

Here P1 reaches **100 µW** at Pavg **62.56 µW** and OMA **−11.256 dBm**.
Changing ER changes both the average and the OMA at that same P1.
`saturation_levels` returns `None` in linear mode.

### Current, noise and headroom

For each optical level P in W, the static response uses low-power
responsivity R0 in A/W and the following smooth approximation.

```text
u(P) = 1 + (10**0.1 - 1) * (P / Pc)**2
I(P) = R0 * P / sqrt(u(P))
dI/dP = R0 / u(P)**1.5
```

Shot noise uses the compressed photocurrent plus dark current. Small RIN
fluctuations use the local slope `dI/dP` in place of R0. TIA noise and noise
bandwidth stay fixed. `calculate_ber_from_oma` reports
`modulation_compression_db = 20 log10(R0 * OMA_W / (I1 - I0))`. At P1 = Pc
in the example, the modulation current has already compressed by 1.336 dB
because both optical levels contribute.

`saturation_margin_db` is `10 log10(Pc / P1)`. The corresponding
`average_margin_db` and `level1_margin_db` coincide at fixed ER. If the
device has additional optical ratings, supply `max_average_power_w` or
`max_level1_power_w` in W to tighten the respective margin.
`input_margin_db` gives the tighter margin. Negative values indicate
excess power and `None` means no applicable limit. No level is clipped.

### BER intervals and optical limits

At high OMA both photocurrents can approach the same value and BER can rise
again. `oma_intervals_dbm` returns the intervals meeting the target within
the search bounds and any explicit optical ratings. `required_oma_dbm`
returns the first lower endpoint or raises `ValueError` for an empty result.
Endpoint sources distinguish BER crossings, search bounds, device ratings
and the optional compression constraint.

- With the parameters above, BER ≤ 10⁻¹² from **−15.306 to −0.870 dBm**.
  The required OMA increases by 0.113 dB over the linear case.
- Set `limit_to_saturation=True` on either search to require P1 ≤ Pc.
  This leaves **−15.306 to −11.256 dBm**, a **4.050 dB** span.
- `oma_power_limit_dbm` reports the optical ceiling including Pc by default.
  Use `limit_to_saturation=False` there to consider only separate ratings.

The high-power BER crossing is an extrapolation. Establishing a device's
allowable input requires separate measurements or ratings. See the
[model assumptions and numerical references](docs/execplans/OMA_BER_SATURATION_EXECPLAN.md).

## Power-dependent PD bandwidth

Phase 3 uses a separate small-signal bandwidth curve for the same PD.
In [Ge-on-Si measurements, Fig. 2](https://www.mdpi.com/2079-4991/15/5/398),
bandwidth fell while DC responsivity remained approximately constant.
Supply bandwidth data at the same bias, wavelength, temperature and load as
the DC parameters. The model makes no inference about bandwidth from Pc.

Set `Receiver.symbol_rate_baud` to enable a simplified one-pole response.
`Photodiode.bandwidth_3db_hz` is the low-power value at the 0 W anchor.
With an empty `bandwidth_curve` the bandwidth stays fixed. Omitting both
the symbol rate and the curve preserves the original results, including
when a nominal PD bandwidth was already supplied.

```python
from oma_ber import (
    BandwidthPoint, Photodiode, Receiver, calculate_ber_from_oma, oma_intervals_dbm,
)

pd = Photodiode(
    responsivity_a_per_w=0.8,
    dark_current_a=1e-9,
    saturation_model="static_1db",
    saturation_power_w=100e-6,
    bandwidth_3db_hz=40e9,
    # Illustrative (average PD input in W, 3 dB bandwidth in Hz).
    bandwidth_curve=(
        BandwidthPoint(10e-6, 40e9), BandwidthPoint(50e-6, 32e9),
        BandwidthPoint(100e-6, 20e9), BandwidthPoint(200e-6, 10e9),
        BandwidthPoint(500e-6, 6e9), BandwidthPoint(1e-3, 4e9),
    ),
)
rx = Receiver(25e9, 10e-12, -150, symbol_rate_baud=50e9)
row = calculate_ber_from_oma(-15.0, 6.0, pd, rx)
print(row["effective_bandwidth_hz"], row["effective_delta_i_a"], row["ber"])
print(oma_intervals_dbm(1e-12, 6.0, pd, rx))
```

`effective_bandwidth_hz` interpolates linearly in W and Hz at
`Pavg = (P0 + P1) / 2`. Supply strictly increasing positive powers and
positive, nonincreasing bandwidths. Direct evaluation beyond the last
point raises `ValueError`. Both OMA searches stop at the end of the data
and consider each segment separately. An interval ending there carries
`upper_source="bandwidth_data"` when BER still meets the target.

The one-pole response at the NRZ Nyquist frequency estimates the decision
current separation. For symbol rate Rs in baud and bandwidth B in Hz,

```text
B = effective_bandwidth_hz(Pavg, pd)
G = 1 / sqrt(1 + (Rs / (2 * B))**2)
bandwidth_penalty_db = -20 log10(G)
effective_delta_i_a = G * (I1 - I0)
mu0 = (I0 + I1 - effective_delta_i_a) / 2
mu1 = (I0 + I1 + effective_delta_i_a) / 2
```

`i0_a`, `i1_a` and `delta_i_a` retain their DC values. The threshold,
Q and BER use `mu0_a` and `mu1_a`. The noise model keeps the original
DC currents, RIN slopes and receiver noise bandwidth. The amplitude loss
includes the nominal bandwidth response. To find the extra required OMA
in dB, subtract the required OMA in dBm with fixed bandwidth at the same
rate. For the illustrative curve above the extra OMA is **0.162 dB**.

## Units and Conventions

Use finite numerical inputs. Set `rin_db_per_hz=None` to disable RIN.
The functions reject NaN and infinite inputs with a named `ValueError`.

- `oma_dbm`: OMA in dBm.
- `oma_w`, `p0_w`, `p1_w`, `pavg_w`: optical powers in watts.
- `er_db`: extinction ratio in dB.
- `er_linear`: extinction ratio as a linear power ratio.
- `responsivity_a_per_w`: photodiode responsivity in A/W.
- `dark_current_a`, `i0_a`, `i1_a`, `delta_i_a`, `sigma0_a`, `sigma1_a`: currents or RMS current noise in amperes.
- `noise_bandwidth_hz` is the receiver noise bandwidth in Hz. `bandwidth_3db_hz` and `effective_bandwidth_hz` describe PD signal bandwidth in Hz.
- `symbol_rate_baud` is the NRZ symbol rate in symbols/s. `BandwidthPoint.average_power_w` is average PD optical input in W.
- `input_current_noise_density_a_per_sqrt_hz`: TIA input-referred current noise density in A/sqrt(Hz).
- `rin_db_per_hz`: relative intensity noise in dB/Hz.

Conversions use:

```text
W = 1e-3 * 10 ** (dBm / 10)
linear = 10 ** (dB / 10)
RIN_linear = 10 ** (RIN_dB_per_Hz / 10)
```

## How to Run Examples

Run examples from the repository root:

```bash
uv run python examples/01_nrz_oma_to_ber.py
uv run python examples/02_sweep_oma.py
uv run python examples/03_sweep_responsivity.py
uv run python examples/04_required_oma.py
uv run python examples/05_plot_oma_sweep.py
uv run python examples/06_plot_responsivity_sweep.py
uv run python examples/09_plot_pd_saturation.py
uv run python examples/10_plot_pd_bandwidth.py
uv run python examples/11_plot_pd_rf.py
uv run python examples/12_pd_transport.py
uv run python examples/12_plot_pd_transport.py
uv run python examples/13_fit_pd_transport.py
uv run python examples/14_pd_characteristics.py
uv run python examples/15_receiver_analysis.py
uv run python examples/16_transport_receiver.py
uv run python examples/17_receiver_oma_search.py
uv run python examples/18_transport_oma_search.py
```

These commands print summaries without saving files. The plotting examples
accept `--show` and `--save [path.png]`. Relative paths start at the repository root.

### BER and Q versus OMA

For example 05, `--save` without a path writes `tmp/oma_sweep.png`.

```bash
uv run python examples/05_plot_oma_sweep.py --show
uv run python examples/05_plot_oma_sweep.py --save tmp/oma_sweep.png
```

![BER and receiver Q versus PD-input OMA for the example parameters](tmp/oma_sweep.png)

At high OMA, a tiny Gaussian tail probability can underflow to `0.0` in
floating-point arithmetic. This does not establish error-free reception.
The calculation preserves that zero. The logarithmic BER plot rejects
nonpositive values, so narrow the OMA range to keep all plotted BER values
positive. The example uses −24 through −8 dBm.

### Required OMA versus responsivity

Example 06 varies photodiode responsivity from 0.30 to 1.10 A/W in 0.05 A/W
steps. It solves for the PD-input OMA at each point with ER fixed at 6 dB
and the same noise parameters as the minimal example. The default target
BER is `1e-12`. The highlighted point at 0.80 A/W requires **−15.420 dBm**.
Use `--target-ber` to choose another target between 0 and 0.5, exclusive.

```bash
uv run python examples/06_plot_responsivity_sweep.py --show
uv run python examples/06_plot_responsivity_sweep.py --save
uv run python examples/06_plot_responsivity_sweep.py --target-ber 1e-6 --save tmp/responsivity_1e-6.png
```

For example 06, `--save` without a path writes `tmp/responsivity_sweep.png`.

![Required PD-input OMA versus responsivity at BER 1e-12](tmp/responsivity_sweep.png)

In this simplified model, the same target BER requires the same current
separation when only responsivity changes. Doubling responsivity halves the
required OMA in watts, a reduction of about 3.01 dB. The example extends
the search down to −200 dBm for targets near 0.5 and checks each solution
by recalculating BER before plotting.

### Photodiode compression and BER window

Example 09 compares linear and static photocurrent, modulation compression,
BER and the extra OMA needed at each responsivity. It compares holding Pc
fixed with holding the compressed current `Ic = R0 * Pc * 10**(-1/20)`
fixed. In the second case Pc scales inversely with R0. The BER panel shows
values down to 10⁻¹⁸ and masks numerical zeros only for display.

```bash
uv run python examples/09_plot_pd_saturation.py --show
uv run python examples/09_plot_pd_saturation.py --save
```

![Static PD compression, BER intervals and required OMA penalty](tmp/pd_saturation.png)

### High-input bandwidth degradation

Example 10 compares the same static PD with no signal filtering, a fixed
40 GHz response and the illustrative bandwidth curve above. At 50 GBd,
the BER ≤ 10⁻¹² interval changes from **−14.515 to −1.381 dBm** with
fixed bandwidth to **−14.353 to −5.623 dBm** with the curve. At 100 GBd
the curve gives **−12.088 to −8.656 dBm**. The orange line marks P1 = Pc.
These comparisons include the modeled behavior above Pc.

```bash
uv run python examples/10_plot_pd_bandwidth.py --show
uv run python examples/10_plot_pd_bandwidth.py --save
```

![PD bandwidth, effective modulation current, BER and OMA ranges](tmp/pd_bandwidth.png)

### Single-tone RF compression and NRZ design

[Example 11](examples/11_plot_pd_rf.py) uses a 0.9 A/W PD with fixed 80 GHz
bandwidth and a static 1 dB point of 1 mW. `rf_response` projects the static
photocurrent onto the fundamental of a sinusoidal optical input, then
applies the one-pole response at the tone frequency. Compression is the
RF power deficit from the low-input extrapolation at that frequency.
`rf_1db_input_power_w` returns the average optical input in W at 1 dB
compression, or `None` if the model never reaches it within its domain.

At 50 GHz with 59.85% modulation, the estimated RF 1 dB point is
**0.540 mW** of average optical input and **−29.19 dBm** into an ideal
50 Ω load. The static curve and fixed bandwidth are modeling assumptions.
The NRZ calculation uses the two-level current difference independently.
See the [design note](docs/PD_DESIGN_80GHZ.md) for conditions and limitations.

```bash
uv run python examples/11_plot_pd_rf.py --save
```

![RF output, RF and DC compression, and NRZ operating ranges](tmp/pd_rf.png)

### Level 2 PIN transport and small-signal RF

[Example 12](examples/12_pd_transport.py) reproduces two **synthetic** PIN
photodiodes with 0.9 A/W low-light responsivity, 80 GHz loaded bandwidth
and 1 mW static 1 dB input. It prints charge, effective field, bandwidth,
complex response as magnitude and phase, and RF compression thresholds.

```bash
uv run --frozen python examples/12_pd_transport.py
```

Use `TransportPD` for this opt-in model. Construct it directly or supply
`TransportConditions`, `TransportTargets` and exactly one independent
`loss_rate_per_s` or `extraction_length_m` to `calibrate_transport_pd`.
The three targets alone do not identify a unique device. At 50 GHz the
two examples reach 1 dB at 0.330084 and 0.262325 mW average optical input.

The [model guide](docs/PD_LEVEL2_MODEL.md) describes the equations and
search limits. The static and small-signal calculations share a stored
charge and field. The RF load may differ from the DC bias path. This
model supports single-point NRZ estimates in [example 16](examples/16_transport_receiver.py)
and constrained OMA searches in [example 18](examples/18_transport_oma_search.py).
Finite-depth tone analysis remains future work.
Example 11 continues to use the separate static transfer curve.

### Level 2 multipoint calibration with synthetic data

[The comparison](examples/12_plot_pd_transport.py) evaluates both PINs and
the legacy model in the small-signal limit. At 0.5 mW the two PINs differ
by 14.93 GHz in bandwidth despite a DC photocurrent difference of only 5.25 µA.

[The calibration example](examples/13_fit_pd_transport.py) fits four shared
transport parameters at 1.2 and 1.8 V and checks prediction errors against
noise-free synthetic truth at 1.5 V. The examples print results by default.
Use `--show` to display figures or `--save [path]` to save them.

```bash
uv run --frozen python examples/12_plot_pd_transport.py --save
uv run --frozen python examples/13_fit_pd_transport.py --save
```

Pass `fit_transport_pd(samples, initial_pds)` one `TransportSample` per
bias and power, with one DC current in A and a tuple of `TransportResponse`
values in absolute complex A/W. Each residual uses the supplied standard
uncertainty for DC, real or imaginary response. Inspect `pd`, `trials`,
`weighted_rms`, `singular_values` and `rank` on the result. The optional
`fit_parameters` tuple selects the free coefficients. Geometry, circuit
and velocity law stay fixed. These tests establish numerical recovery on
synthetic data. Device accuracy awaits measurements.

See the [comparison figure](tmp/pd_transport.png), [held-out errors](tmp/pd_transport_fit.png)
and [Japanese calibration notes](docs/PD_LEVEL2_PHASE3.md).

## How to Run Tests

```bash
uv run pytest
uv run ruff check .
```

## Limitations

- The MVP assumes scalar Gaussian noise.
- The MVP does not include time-domain intersymbol interference directly.
- The MVP does not implement PAM4.
- Noise bandwidth is supplied by the user; it is not automatically derived from baud rate.
- Photodiode capacitance, return loss and bias are stored as parameters. Their effects must be reflected in the supplied characteristics.
- The one-pole approximation omits pattern-dependent eye closure, phase response, equalization and frequency-dependent noise filtering. TIA overload and damage limits require separate assessment.
- This tool does not claim standards compliance such as TDECQ.

## Planned Extensions

Planned next steps after the MVP:

1. Dark-current sweep and required OMA versus dark current.
2. TIA input noise sweep.
3. Frequency-dependent signal and noise transfer functions.
4. Photodiode capacitance and TIA input capacitance model.
5. Extract bandwidth curves from measured frequency responses.
6. PAM4 outer OMA and 4-level BER.
7. Measurement import for IV, CV, S21, responsivity, and saturation CSV data.
8. Process, temperature, and bias corners.
9. Monte Carlo and yield views.
