# 永久磁石温度の予測とデータ分割

[一覧](../README.md)　·　[レポート付録から復元したプログラム](train.py)　·　[当時の表](legacy.csv)　·　[追加の検証](validate.py)

## 当時の実験

授業レポートでは運転記録から50,000行を抽出し、電圧・電流の大きさや固定子と冷却液の温度差などを含む27列を用意した。目的変数は pm。profile_id をカテゴリ変数として利用し、行単位で学習80%、評価20%に分割した。以下は当時のレポートに記載された数値で、元データがないため再計算はできていない。

| モデル | MAE（°C） | RMSE（°C） | R² |
|---|---:|---:|---:|
| 線形回帰 | 4.7228 | 8.2737 | 0.8066 |
| ランダムフォレスト | 1.4603 | 2.5942 | 0.9810 |
| ヒストグラムベースの勾配ブースティング | 1.8390 | 2.6064 | 0.9808 |

## 未知の運転条件への汎化

行単位の分割では同一運転系列のサンプルが両側に入る可能性がある。追加の validate.py は profile_id を入力から除き、11個の測定値と4個の派生量を使う簡略モデルで、行単位の分割と系列単位の5分割を比較する。元の27列モデルとは入力と設定が異なる。

```bash
python thermal/smoke.py
python thermal/validate.py --self-test
```

上のコマンドは合成データを使う。前者は3モデルの学習・ファイル出力・予測を一時ディレクトリで確認し、後者は各分割で系列の重複がないことを検査する。実データでの5分割スコアは未取得。

### 同じ形式のデータが手元にある場合

次の13列を持つCSVを用意する。系列単位の検証には少なくとも5種類の profile_id が必要となる。

```text
u_q,u_d,i_q,i_d,motor_speed,torque,ambient,coolant,stator_winding,stator_tooth,stator_yoke,profile_id,pm
```

```bash
python thermal/train.py --data data.csv
python thermal/validate.py thermal/data.csv
```

どちらも thermal/data.csv を読む。前者は既定で最大50,000行を抽出し、後者は入力の全行を使用する。追加検証では group_results.csv の common_profiles が系列単位の各分割で0になることを確認する。
