# RX_System_PD　改訂計画 v0.5 と P1a〜P1d の実装レビュー

> **完了資料**　作成時の記録です。現在の実装状況は [実装と試験の一覧](../../execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#revision-v06)、移動前の場所は [完了資料一覧](../README.md) を参照してください。

2026-12-31 ｜ [改訂計画 v0.6](../../execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#revision-v06) ｜ [追加試験案](../../execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#regression-v06) ｜ [前回の反例 R01〜R09](OMA_BER_THREE_LAYER_REVIEW_V04.md)

**結論**　P1a〜P1d の指定反例は合格。計算結果を設計や検証に採用する段階に課題が残る。合成表を実測扱いできる R10 を先に防ぎ、境界理由と閉端の判定をそろえる。既存の探索刻み・予算、3 層の責務、光入力・雑音・BER の式は維持する。実機精度、設計適合、素子の優劣は保留。

| 指摘 | 重大度 | 再現した影響 | 先に必要な対応 |
|---|---|---|---|
| [R10](#r10) | High | 取得側が合成でも手入力を実測にすると設計用 H が出る | 設計判断を保留し、P2a で根拠を結合 |
| [R12](#r12) | Medium | 校正端と BER 端の近接時、単点にある校正理由が逆算から消える | 同時制約の判定を統一 |
| [R11](#r11) | Medium | 逆算の閉端で追加の静的診断だけが例外になる | W と dBm の往復に対応 |
| [R13](#r13) | Medium・条件変更時 | 登録範囲から外した感度端に例 21 が誤差を出す | 予測と集計に同じ比較範囲を使う |

R10 は v0.5 が P2a に残した出典照合の一部が、現行 API の戻り値に及ぼす影響。R13 は例の登録条件を変えた検査で、既定の A・B の結果は維持する。R09 は既知の未実装項目として再確認した。今回の変更は文書のみ。

## 1. 対象と確認結果

`feature/oma-ber-mvp` の `b7d1861` にローカルの実装・試験・文書を重ねた作業ツリー。開始時に追跡済みの変更 24 件、ステージ済み 0 件。未追跡の [適用範囲](../../../src/oma_ber/applicability.py)、[試験](../../../tests/test_applicability.py)、[前回レビュー](OMA_BER_THREE_LAYER_REVIEW_V04.md) も対象に含めた。コミット単体の評価とは区別する。

| 工程 | 実装で確認したこと | 再実行結果と留保 |
|---|---|---|
| P1a　R01 | [探索の履歴照合と再分割](../../../src/oma_ber/oma_search.py) が格子外の試行を保持。局所的な未解決域と最小値の扱いを分離 | 0.25・0.01 dB とも [−13.742998, −2.192588]、[−2.180008, −1.256276] dBm。−2.186289974 dBm は区間外。未評価の谷の検出幅は保証しない |
| P1b　R07 | [零点での単点処理](../../../src/oma_ber/rx_analysis.py) と探索の分割。雑音を保持し、欠測や異常値と区別 | −10 dBm が `nrz_limit`、[−11, −10.472663959]、[−9.552132749, −9] dBm を保持。既定 514 点、0.01 dB で 572 点 |
| P1c　R04 | [静的制約](../../../src/oma_ber/pd_range.py) の不明・未到達・適用不要を区別。線形互換と輸送単点の従来値を維持 | 不明で要求なら 0 評価で拒否。要求なし +1.754024 dBm、1 mW 指定時 −1.256276 dBm。追加診断の閉端は R11 |
| P1d　R02 | 物理解・校正・独立検証・定格・探索を区別。条件の組ごとに光 0・1・平均を射影。単点と逆算で用途を指定 | 手入力の範囲制限、穴、温度の付替え、登録した未使用負荷を確認。宣言と実体の照合は R10、近接境界は R12、集計は R13 |

**追加の予算試験**　[探索試験の合成表](../../../tests/test_oma_search.py) を使い、既定刻みで `max_evaluations` を 1 から完走時の点数まで 1 ずつ増やした。R01 は −20〜0 dBm で 261 通り、R07 は −11〜−9 dBm で 514 通り、R04 は静的制約なしで −15〜+3 dBm の 370 通り。計 1,145 通りで、成立・除外・未解決の重複、成立点の説明のない消失、既知の不成立点の混入、BER 評価不能点の除外漏れを検出しなかった。BER 根に限り相対差 10⁻⁶ を認めた。

これはプロセス内で同一入力の順算を再利用し、各探索の `_Scan.cache` と返却域を照合した追加調査。独立した物理式の検算や未評価点を含めた全域の証明には使わない。1,145 は pytest の件数に含めない。

**例 18 と例 21 の比較**　ER 6 dB、1.5 V、50 Ω、100 GBd、目標 BER 10⁻¹²。単位は dBm。例 18 は元の仮想 PD、例 21 は各 14 点から再推定したモデル。

| PD | 例 18 圧縮制約なし | 例 21 数値試算 | 例 21 登録した検証用予測 | 設計用 H |
|---|---|---|---|---|
| A | [−13.627557, +9.783346] | [−13.628598, +9.789357] | [−13.628598, −1.256276] | 保留 |
| B | [−13.621414, +4.058822] | [−13.622354, +4.041685] | [−13.622354, −1.256276] | 保留 |

例 18 の静的制約と例 21 の検証用予測の上端はどちらも −1.256276 dBm。理由は順に `static_p1` と `calibration`。登録した 75 Ω の検証用予測も上端は校正端で、下端は A −13.352559、B −13.345722 dBm。光 1 が 1 mW を超えるモデル上の H と模擬計数の高側境界は実機の許容入力を与えない。

## 2. 新しい反例と原因

以下はリポジトリ直下から `PYTHONPATH=src:tests:. python` で共通部と各項を実行する。依存パッケージは試験時と同じ。試験用の表と条件を再利用し、値はすべて合成。`measured` は誤指定と境界条件を検査するための模擬宣言。

```python
from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import conftest
import oma_ber as ob
import test_applicability as a
import test_oma_search as o

d = import_module("examples.21_t12_validation")
acq = conftest.acquisition.__wrapped__()
r07 = conftest.r07_table.__wrapped__(acq)  # R10 で共用化。修正前は o.r07_table
ev = a.evidence(d, model_id="A", source="measured")

def search(p, lo=-11, hi=-10.1, **options):
    return ob.receiver_oma_intervals_dbm(
        1e-12, 6, p, d.RX, lo, hi, expected=d.EXPECTED, **options
    )
```

<a id="r10"></a>

### R10　取得側の出典と設計用 H の矛盾

[合成の R07 表](OMA_BER_THREE_LAYER_REVIEW_V04.md#r07) の左側の BER 交点だけを含む範囲を指定した。取得側は素子 A、`source="synthetic"`、校正用。手入力側は接続・周波数が一致し、検証は BER 適合、光 1・平均の定格は各 20 mW。

```python
for e in (replace(ev, source="synthetic"), ev,
          replace(ev, model_id="B", revision="rev-other", branch_id="wrong")):
    s = search(r07, purpose="design", applicability=e)
    one = a.point(d, r07, -10.8, purpose="design", applicability=e)
    print(one.point.case.acquisition.source, e.source, e.model_id,
          s.status, s.design_high_dbm)
```

| 取得側 | 手入力の出典とモデル | 数値状態 | `design_high_dbm` |
|---|---|---|---|
| 合成 | 合成 A | `completed` | `None` |
| 合成 | 実測 A | `completed` | −10.472663958814758 |
| 合成 | 実測 B、版と枝も変更 | `completed` | −10.472663958814758 |

[適用判定](../../../src/oma_ber/applicability.py) の `PDApplicability` と `_report` は宣言と条件を検査する。[逆算](../../../src/oma_ber/oma_search.py) の `evaluate` は取得情報を `_Sample` に渡さず、`SearchResult.design_high_dbm` は宣言側の出典を使う。現行 [T08b](../../../tests/test_applicability.py) の正常例も手入力による模擬実測である。

直接確認できる矛盾は合成と実測の食い違い。モデル ID と素子 ID は別の識別子であり、文字列が違うだけで不正とは判定できない。対応関係は P2a で記録する。現状で宣言だけから得た H は設計根拠に使わない。 [取得情報](../../../src/oma_ber/pd_types.py) の `source` は自由記述で、例 19 には「例12 合成端子表」もある。手入力側の 2 値と単純比較せず、来歴を特定できなければ未確認と扱う。

<a id="r11"></a>

### R11　閉じた校正端で静的診断だけが失敗

```python
for table, pc in ((r07, 1e-3), (o.r04_table.__wrapped__(acq), 2e-3)):
    p = replace(table, static_p1_w=pc)
    w = search(p, -14, 3, limit_to_saturation=True).intervals[-1]
    one = a.point(d, p, w.upper_dbm, limit_to_saturation=True)
    levels = one.point.case.levels
    print(w.upper_closed, w.upper_dbm, one.boundary_reasons, levels.p1_w)
    try:
        ob.static_p1_diagnostics(levels, p, expected=d.EXPECTED, frequency_hz=50e9)
    except ValueError as exc:
        print(exc)
```

逆算と単点は `calibration`・`static_p1` の閉端を含み、静的余裕 0 dB。1 mW では −1.2562757749181508 dBm から 0.0010000000000000002 W、2 mW では +1.754024181721661 dBm から 0.0020000000000000005 W に戻る。どちらも上限の 1 浮動小数点刻み上で `p1_w [W] is outside the declared level1 domain.` となる。

[端子表の参照](../../../src/oma_ber/measured_pd.py) は `_lookup` で校正片の外側から閉端への丸めを認める。[静的診断](../../../src/oma_ber/pd_range.py) の `StaticP1Diagnostics.__post_init__` は W の大小と完全一致を使う。同じ入力の往復で判定をそろえ、開端、欠測内部、異なる連続域の間は補わない。

<a id="r12"></a>

### R12　近接した BER 端と校正端の理由が一致しない

R10 の出典の食い違いを除くため、取得・宣言とも模擬実測にそろえた。切り詰め前の BER 根を x とし、x + δ に対応する光 1 を校正上限とした。

```python
p = replace(r07, acquisition=replace(acq, source="measured"))
x = search(p, purpose="design", applicability=ev).intervals[0].upper_dbm
for delta in (0, 5e-13, 1e-10):
    cap = a.domain(high=a.pair(x + delta).p1_w)
    e = replace(ev, calibration=(a.row(d, level1=cap),))
    s = search(p, purpose="design", applicability=e)
    w = s.intervals[0]
    one = a.point(d, p, w.upper_dbm, purpose="design", applicability=e)
    print(delta, w.upper_reasons, one.boundary_reasons, s.design_high_dbm)
```

| δ [dB] | 逆算の上端理由 | その位置での単点の境界理由 | 設計用 H [dBm] |
|---:|---|---|---|
| 0 | ber・calibration | calibration | 保留 |
| 5 × 10⁻¹³ | ber | calibration | −10.472663958814758 |
| 10⁻¹⁰ | ber | なし | −10.472663958814758 |

単点には目標 BER を渡さないので、比較対象は校正理由の有無。[単点](../../../src/oma_ber/receiver_sweep.py) は [射影域との交差](../../../src/oma_ber/_oma_domain.py) で `_BOUND_DB = 1e-12` を使う。[探索](../../../src/oma_ber/_oma_solver.py) の `_windows` は内側で求めた根に当該制約の理由だけを付ける。数値差自体は小さいが、同時制約とみなすかで設計用 H の有無が変わる。範囲外の BER や物理的な差を示す反例ではない。

<a id="r13"></a>

### R13　登録範囲を狭めても感度側の比較が残る

[例 21](../../../examples/21_t12_validation.py) の A で登録した対象の光 1 下限だけを −12 dBm 相当に変える。予測の選択をプロセス内だけで差し替え、元に戻す。

```python
from unittest.mock import patch

raw = d.prediction_scope("A")
plans = tuple(
    replace(plan, target=replace(plan.target, level1=a.domain(low=a.pair(-12).p1_w)))
    for plan in raw.predictions
)
scope = replace(raw, predictions=plans)
_, p = a.fitted.__wrapped__(SimpleNamespace(param="A"), d)
truth = d.fit_demo.demo.devices()["A"]
print(search(p, -14, 10, purpose="validation", applicability=scope).intervals)
with patch.object(d, "prediction_scope", return_value=scope):
    result = d.ber_trial({"ber": []}, "A", truth, p.pd, 2120)
print(result["in_range_brackets"], result["low_error_interval_db"])
```

検証用区間は [−12, −1.256276] dBm、理由は `prediction` と `calibration`。一方、`ber_trial` は光入力表の最小・最大だけで行を選び、`window(estimate)` の制約なしの下端 −13.628598 dBm を比較する。検証対象外の [−13.7, −13.5] dBm に対して [−0.128598, +0.071402] dB の誤差が残る。

既定の合成演習では感度端が範囲内。将来の条件変更や実測への転用時は、登録した比較域、BER 端の可否、模擬計数の全域表示を分ける。比較域は成立区間の外側にある不成立の観測も含み得る。成立区間だけで観測を選ぶと両側からの挟み込みができない。

## 3. 従来からの残件

**R09 を再現**　[既知の極小目標](OMA_BER_THREE_LAYER_REVIEW_V04.md#r09) について、上記と同じ接続と RX で `StaticPDProvider(Photodiode(0.9, 1e-9, 80e9), …)` を使用。目標 10⁻³¹² で [−4.4, −4.0] dBm 全体が `completed` の成立区間となる。下端の表示 BER は 0。順算のしきい値とレベル別 RMS から左右裾の対数を `scipy.special.log_ndtr` で計算し、`numpy.logaddexp` で加えて log(2) を引くと下端は約 2.629217 × 10⁻³¹¹。対数で求めた根は −4.381668644 dBm。P1e まではこの領域の逆算を利用しない。

**その他の残件も前回の条件で再現**　検出した影響と対応先を示す。実測データ、独立した予測ファイル、実機の定格確認は今回の試験に含まない。

| 項目 | 今回の再現値と解釈 | 対応先 |
|---|---|---|
| [R03 親系列](OMA_BER_THREE_LAYER_REVIEW_V04.md#r03) | A の 14 点に検証 75 Ω の 50 点を混入しても推定が通り、重み付き RMS は 0.962517 → 10.370950。A の 50 Ω の親に A の 75 Ω、B の 50 Ω の行を付けても複素 RMSE 0.074565、0.123096 A/W を返す。通常の例 21 での混入は認めていない | P2a |
| [R05 背景光](OMA_BER_THREE_LAYER_REVIEW_V04.md#r05) | 100 µW の一定背景で送信 ER を固定。現行の総光基準で L は −12.852597 dBm。順算の分散中の RIN 項だけを送信光基準に替えると −13.081156 dBm。差は 0.228559 dB。どちらを使うかは入力の定義に依存 | P2b |
| [R06 PSD](OMA_BER_THREE_LAYER_REVIEW_V04.md#r06) | RIN 込み PSD を −150 から −130 dB/Hz に変えた RX に流用でき、BER は 7.409302 × 10⁻¹³ のまま。白色再計算では 5.204976 × 10⁻⁷。平均 0.5 mW、ER 10⁻¹² dB の PSD 端点入替も受理 | P2c |
| [R08 実測区間](OMA_BER_THREE_LAYER_REVIEW_V04.md#r08) | 欠測と 2 個の谷では両端なし。内部未確定では外側 [0, 0.1] と [0.3, 0.4] dBm を返す。単一谷用の合成演習から連続性を断定できない | P3 |

## 4. 再実行の範囲

Python 3.12.16、NumPy 2.4.5、SciPy 1.17.1、Ruff 0.15.13。既存環境で `MPLBACKEND=Agg`、保存オプションなし。全 764 件合格（基準 683 ＋ P1a 18 ＋ P1b 13 ＋ P1c 19 ＋ P1d 31）。Ruff、変更・未追跡 Python 計 18 ファイルの書式、例 13〜21 の 9 本、差分検査が成功。今回の反例は試験追加前の観測値である。

```bash
python -m pytest -q -p no:cacheprovider
ruff check --no-cache .
{ git diff --name-only HEAD -- '*.py'
  git ls-files --others --exclude-standard -- '*.py'
} | xargs ruff format --check --no-cache
for example in examples/1[3-9]_*.py examples/2[01]_*.py; do
  MPLBACKEND=Agg python "$example" || break
done
git diff --check
git diff --cached --check
```
