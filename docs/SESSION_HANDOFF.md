# RX_System_PD の実装完了範囲と次工程

2027-01-01 ｜ [README](../README.md) ｜ [実測開始条件](T12_MEASUREMENT_VALIDATION.md#readiness) ｜ [v0.6 の実装結果](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#revision-v06) ｜ [完了資料](completed/README.md) ｜ [作業ルール](../AGENTS.md)

**現在地**　NRZ/OOK で受信 OMA と ER から端子電流・雑音・BER と成立範囲を計算する。A〜G、T12 の合成演習と改訂計画 v0.6 の P3 までを同じ作業ツリーで検証済み。実機については [予備測定前の資料](T12_MEASUREMENT_VALIDATION.md#readiness) が未照合。予備測定を開始できる範囲は未確定で、T12 本試験、実機精度、設計適合、素子の優劣は保留。

## 1. 作業対象を固定する

作業ブランチは `feature/oma-ber-mvp`。旧基準 `b92ad40` から [`b7d1861`](https://github.com/ymed1984/Rx_System_PD/commit/b7d18616ef8b01f401095b0ea3160863d34412f1) までに RF、Level 2、3 層化と例 21 を追加した。以降の v0.6 の変更には、P3 までの適用域・校正・予測・区間集計の実装、対応試験、例 22 と文書整理が含まれる。

```bash
pwd
git status --short --branch --untracked-files=all
git log -1 --oneline
git diff --stat b92ad40 b7d1861
git diff --stat b7d1861 HEAD
git diff --stat
git diff --cached --stat
```

コミット済みの変更は上記の基準間の差分で、未追跡ファイルは `git status` で確認する。既存の `.DS_Store` と `docs/.DS_Store` はレビュー対象外。作業ツリーを復元・削除せず保持する。

実測準備は [AGENTS.md](../AGENTS.md) → 本書 → [T12 の開始条件](T12_MEASUREMENT_VALIDATION.md#readiness)・[事前記入票](T12_MEASUREMENT_VALIDATION.md#decision)・[確認票](T12_MEASUREMENT_VALIDATION.md#checklist) の順に読む。[旧計画・レビュー・依頼文](completed/README.md) は完了資料に移した。作業を再開するときは、採用する実機条件と根拠を先に確認する。

## 2. 光から BER までの流れ

たとえば「同じ入射光で TIA 雑音だけ変える」場合は層 2 の同じ出力を使う。「負荷を変える」場合は層 2 の電気応答も再評価する。「素子の形状を変える」場合は層 3 の暗電流を更新し、必要なら容量・受光感度などの変化も別途指定する。形状だけから全特性を推定する機能はない。

| 担当 | 何を計算するか | 主な入口と実行例 |
|---|---|---|
| 共通の光入力 | OMA と ER、光 1 と ER、平均光と ER、光 0 と光 1 から PD 入力を復元。物理損失と設計余裕を分ける | [modulation.py](../src/oma_ber/modulation.py)、[link_budget.py](../src/oma_ber/link_budget.py)、[例 14](../examples/14_pd_characteristics.py) |
| 層 3　デバイス物理 | 固定温度で面積・周長の寄与を推定。接合電圧に応じて合計電流と局所傾きを供給。機構別の起源は未同定 | [dark_current.py](../src/oma_ber/dark_current.py)、[dark_iv.py](../src/oma_ber/dark_iv.py)、[例 20](../examples/20_dark_current_physics.py) |
| 層 2　PD 特性 | 光 0・1 の端子電流、平均光での応答、微分受光感度、光・暗ショット PSD、光入力の有効域を返す。固定暗電流なら層 3 は不要 | [従来型](../src/oma_ber/pd_characteristics.py)、[輸送モデル](../src/oma_ber/transport_provider.py)、[端子表](../src/oma_ber/measured_pd.py)、[共通型](../src/oma_ber/pd_types.py) |
| 層 1　回路・受信器 | 接続条件を照合。レベル別 RMS 雑音、判定しきい値、Q、BER を計算。ER 固定で OMA を変えて成立区間と制約理由を求める | [単点](../src/oma_ber/rx_analysis.py)、[掃引](../src/oma_ber/receiver_sweep.py)、[逆算](../src/oma_ber/oma_search.py)、例 15〜18 |

**モデルの呼び分け**　「層 2」は PD 特性を提供する役割。「Level 2」はその実装の一つ `TransportPD` の名称。既存の `Photodiode` と旧 API も保持している。物理式は [基礎](OMA_BER_PHYSICS.md) と [Level 2](PD_LEVEL2_MODEL.md)、使い分けは [README](../README.md) を参照。

| 作業と試験 | 実装済みの内容 | 確認する資料 |
|---|---|---|
| A〜C、T00〜T07 の該当部 | 旧 API 固定、共通光入力、従来 PD の単独評価と RX 単点 | [T00](../tests/test_rx_reference.py)、[例 14](../examples/14_pd_characteristics.py)・[15](../examples/15_receiver_analysis.py) |
| E 単点 → D → E 逆算、T03・T06〜T09・T11 の該当部 | 従来型と輸送モデルの共通探索。開端、欠測、未収束、複数制約を区別 | [例 16](../examples/16_transport_receiver.py)・[17](../examples/17_receiver_oma_search.py)・[18](../examples/18_transport_oma_search.py)、[H04](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#search) |
| F・G、T05・T10・T11 の該当部 | 合成端子表、PSD 置換、暗電流の識別性、可変暗電流と輸送の連立 | [例 19](../examples/19_measured_pd.py)・[20](../examples/20_dark_current_physics.py)、[連立試験](../tests/test_coupled_transport.py) |
| P1a〜P1e・R10〜R12 | 既知の不成立点、応答の零点、閉端と同時制約、出典の矛盾を区別。逆算の目標 BER の下限は 10⁻²⁹⁰ | [探索と端点理由](RECEIVER_GUIDE.md#search)・[回帰試験](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#regression-v06) |
| P2a〜P2c | 親系列と適用範囲、予測の保存・読出し、背景光・RIN 基準、PSD の含有項と端点 | [出典・設計用 H](RECEIVER_GUIDE.md#evidence)、[例 19](../examples/19_measured_pd.py)・[21](../examples/21_t12_validation.py) |
| P3・T12 準備 | 単一谷の予測照合と複数区間の観測集計を分離。欠測と分離域を越える比較を保留 | [例 22](../examples/22_observed_ber_windows.py)、[区間試験](../tests/test_observed_ber.py)、[事前記入票](T12_MEASUREMENT_VALIDATION.md#decision) |

[Level 2 計画](execplans/OMA_BER_PD_LEVEL2_EXECPLAN.md) の Phase 1・2 は定常解と小信号 RF、Phase 3 は [多点校正と可視化](PD_LEVEL2_PHASE3.md) を合成データで確認。Phase 5 のスカラー NRZ 単点・逆算は実装済み。Phase 4 の輸送モデルによる有限正弦波の周期解は未実装で独立した開発候補。従来型の正弦波評価、例 21 の振幅・電力換算、実符号列での測定はそれぞれ別の検証になる。

<a id="pd-design-values"></a>

## 3. ユーザー確認済みの設計値と照合値

設計値は **0.9 A/W、3 dB 帯域 80 GHz、静的 1 dB 圧縮点 1 mW**。1 mW は一定光で暗電流を引いた光電流が線形外挿から 1 dB 下がる PD 入力。電流は 0.802126 mA。RF の平均入力上限や絶対最大定格としては使わない。80 GHz は負荷込みと仮定中で、測定基準面は未確認。

| 例 12 の数値照合項目 | 仮想 PD A | 仮想 PD B |
|---|---:|---:|
| 仮定した損失時間 | 8 ps | 20 ps |
| 平均光入力 0.5 mW の帯域 | 62.376 GHz | 47.451 GHz |
| 小信号 RF 1 dB 平均光入力、25 GHz | 0.445303 mW | 0.409500 mW |
| 同、50 GHz | 0.330084 mW | 0.262325 mW |
| 同、80 GHz | 0.243930 mW | 0.177626 mW |

両例とも同じ 3 値を再現する。違いは仮定の違いで、実機の予測範囲は未確定。例 11 の 0.53957 mW は 50 GHz、変調度 59.85%、固定帯域での従来モデルの値。比較時は変調条件を合わせる。Level 2 に既存の静的圧縮係数や 80 GHz のフィルタを重ねない。

## 4. 再現時に区別する数値と条件

**R01 の修正結果**　合成端子表で既定刻みの返却区間内に残った既知の不成立点は 11 点から 0 点になった。0.25 dB と 0.01 dB の両方で 2 区間を再現。未評価の狭い谷を検出できる保証はない。

**R07 の修正結果**　複素応答 `0j` でも DC と雑音を評価できる。単点 BER は `NRZDomainError`。逆算では合成表の −10 dBm を除外し、−11 dBm と −9 dBm の成立を別々の区間で保持した。欠測 `None` は補間対象から除く。

**R04 の修正結果**　逆算で静的制約を要求し、圧縮点が不明なら OMA 評価前に理由付きで拒否する。R04 の合成表では要求なしで上端 +1.754024 dBm、静的点 1 mW を明示して要求すると −1.256276 dBm。輸送単点は従来どおり余裕 `None`。[例 16](../examples/16_transport_receiver.py) の追加診断では A・B とも −8 dBm で +6.743724 dB。

**R02 の修正結果**　[適用範囲](../src/oma_ber/applicability.py) を単点 `receiver_point_dbm` と逆算で共用。例 21 で再推定した 50 Ω の制約なしの数値上端は A +9.789357、B +4.041685 dBm。DC・RF は未使用の 50・75 Ω、BER 計数の登録予測は 50 Ω に限定する。両素子とも BER の検証用予測は −1.256276 dBm（校正端）で打ち切り、設計用の `design_high_dbm` は `None`。固定暗電流の条件表示だけを 330 K に替えても設計に使えない。

**再レビュー後の変更**　[R10](completed/reviews/OMA_BER_THREE_LAYER_REVIEW_V05.md#r10) の合成表 A で −10.472663959 dBm は数値上端に残り、手入力の実測宣言を重ねても設計用 H は保留。親系列の分離（R03）、校正端と BER 根の近接（R12）、閉端の追加診断（R11）、例 21 の比較域変更（R13）も [回帰試験](execplans/OMA_BER_THREE_LAYER_EXECPLAN.md#regression-v06) で確認した。

| 条件 | 再現目安 | 解釈上の注意 |
|---|---|---|
| 例 18　仮想 A・B、固定暗電流 0 A、ER 6 dB、100 GBd、目標 10⁻¹² | BER のみの数値解は A [−13.627557, +9.783346]、B [−13.621414, +4.058822] dBm。光 1 の静的制限を課すと両方とも上端 −1.256276 dBm | 他の制約を加えた結果と分ける。`completed` は指定手順の終了を表す。狭い谷をすべて検出できる保証はない |
| 例 20　形状 24 µm²・周長 20 µm、接合 1.5 V、300 K | 9.6 + 25.0 = 34.6 µA。供給 1.5 V・DC 10 Ω に連立した暗時は 34.594880 µA。固定値との必要 OMA 差は A +0.003578、B +0.003586 dB | 電圧の基準面が異なる。微小差の実機での有意性は不明。330 K は同温度の校正系列を用いた結果 |
| 例 21　模擬 BER 計数、固定暗電流 0 A | A・B の感度側はともに [−13.7, −13.5] dBm。−13.6 dBm の誤り率区間は目標をまたぐ。校正範囲内の `high_dbm` は両方 `null` | 10 µW〜1 mW の光範囲から得る上端も −1.256276 dBm。例 18 の静的制限とは根拠が異なる。330 K は未校正で適用外 |

例 21 の輸送係数は各素子の 1.2・1.8 V、50 Ω で校正し、同じ素子の 1.5 V、50・75 Ω で検証した。別個体の輸送特性を当てた結果ではない。可変暗電流と PSD の検証、圧縮量を与えた正弦波の換算、固定暗電流の BER は独立した系列。素子名だけで結合しない。

## 5. 再現手順と残る判断

Python 3.12 以上、`uv.lock` を使用する。前回の一時環境のパスには依存しない。リポジトリ直下で実行し、図の表示・保存は省く。

```bash
export MPLBACKEND=Agg
uv run --frozen pytest -q -p no:cacheprovider
uv run --frozen ruff check --no-cache .
for example in examples/[0-9]*.py; do
  uv run --frozen python "$example" || break
done
git diff --check b92ad40 b7d1861
git diff --check
git diff --cached --check
```

`b7d1861` は全 683 件、v0.5 は 764 件。2027-01-01 に P3 までの全 1,032 件、Ruff、変更 Python 38 ファイルの書式、番号付きの全 21 例を確認した。文書整理では Python の変更なし。

**次工程**　対象素子と接続を絞り、設計要求、光・電気基準面、80 GHz の負荷、定格・保護・停止条件、機器校正と独立した予備系列の記録を照合する。Phase 4 は独立した後続候補。

確認した範囲での [予備測定](T12_MEASUREMENT_VALIDATION.md#pilot) を経て、[事前記入票](T12_MEASUREMENT_VALIDATION.md#decision) と分割を本番取得前に固定する。校正と予測保存の後に未使用群を開く。[例 22](../examples/22_observed_ber_windows.py) で複数区間の集計を試せる。実測用の汎用読込みと複数区間による設計承認は未対応。

日本語で報告する。コミット・Push はその作業について明示的な依頼がある場合に限る。
