# NSLM-2

[![GitHub Repo stars](https://img.shields.io/github/stars/AmanoShizukikun/NSLM-2?style=social)](https://github.com/AmanoShizukikun/NSLM-2/stargazers)
[![GitHub last commit](https://img.shields.io/github/last-commit/AmanoShizukikun/NSLM-2)](https://github.com/AmanoShizukikun/NSLM-2/commits/main)
[![GitHub release](https://img.shields.io/github/v/release/AmanoShizukikun/NSLM-2)](https://github.com/AmanoShizukikun/NSLM-2/releases)

\[ [中文](../../README.md) | [English](README_en.md) | 日本語 \]

> このページは中国語版 README の簡略版です。正確な内容は中国語版を参照してください。

## 紹介
**NSLM-2**（Nagato Sakura Language Model 2、長門櫻言語モデル第 2 世代）は、ゼロから学習した小型言語モデルと、その学習パイプライン、推論ランタイム、チャット画面をまとめたプロジェクトです。**繁体字中国語（台湾）でのロールプレイと雑談**を主な対象とし、英語と日本語にも対応します。パラメータ数は 9,000 万で、量子化するとメモリ 2 GB の開発ボードでもリアルタイムに会話できます。

- **独自アーキテクチャ**：pre-norm の decoder-only Transformer。各部品は個別に無効化でき、採用するかどうかはアブレーションで決めます。
- **エッジデバイスで動作**：ONNX Runtime int8 で配備。RK3399 ボード（A72 2 コア）で毎秒約 28 トークン。
- **独自の tokenizer とチャットプロトコル**：繁体字向けに調整した 32k byte-level BPE と `nslm-chat/1.1`（キャラクターカード、思考、動作、表情、記憶ツール、推論強度）。
- **同じ画面を 4 つの形で**：デスクトップ WebUI、推論サーバーの Web ページ、Windows アプリ、Android アプリ。

## 現在の状況
- 開発中です。**重みはまだ公開していません**。最新の対話モデル（r4）は、モデル単体では公開のための安全基準に達していません。
- 新しいベースモデル **Base2**（ローカル:グローバル注意と Muon）を学習中です。
- 旧世代（v1 アーキテクチャ、NS-LM 1.x）は [Nagato-Sakura-Language-Model](https://github.com/AmanoShizukikun/Nagato-Sakura-Language-Model) にあります。モデルに互換性はありません。

![preview](../preview/2.0.0-dev.jpg)

## モデル一覧
| モデル | 種類 | コンテキスト長 | 規模 | 状態 |
|---|---|---|---|---|
| NSLM-2-90M | Chat | 2048 | 90M | 開発中（r4）、未公開 |
| NSLM-2-90M-Base | Base | 2048 | 90M | 完了、未公開 |
| NSLM-2-90M-Base2 | Base | 学習時 32768 → 65536 | 90M | 学習中 |

## クイックスタート
Python 3.11 以上と、GPU に合った PyTorch（https://pytorch.org/）を入れてから実行します。
```shell
git clone https://github.com/AmanoShizukikun/NSLM-2.git
cd NSLM-2
pip install -r requirements.txt
python -m pytest tests
```

### 推論
```shell
python inference.py --model モデルのフォルダ                       # 対話モード
python scripts/deploy/export_onnx.py --model モデルのフォルダ      # int8 ONNX を書き出す → <モデル>/onnx-int8
python inference.py --model モデルのフォルダ/onnx-int8             # ONNX Runtime で推論
python webui/app.py                                               # デスクトップ WebUI（http://127.0.0.1:7860）
python scripts/deploy/nslm_server.py --model モデルのフォルダ/onnx-int8 --port 8080 --preload   # 推論サーバー
```
推論サーバーは Python と ONNX Runtime だけで動きます。`/` で Web ページを、OpenAI および llama.cpp 互換の API（`/v1/chat/completions`、`/v1/models`、`/completion`、`/props`、`/health`）を提供します。推論時の保護（未成年者の保護、自傷に関する相談窓口の案内）は常に有効です。

### アプリ（Windows／Android）
`apps/nslm-app` は Tauri 2 のアプリで、コアは Rust です。現在は推論サーバーに接続して使います。端末上での推論、モデルのダウンロードページ、音声通話とビデオ通話は開発中です。ビルド方法は [apps/nslm-app/README.md](../../apps/nslm-app/README.md)（中国語）を参照してください。

### 学習
```shell
python scripts/data/pack_pretrain.py --config pretrain_example  # 事前学習コーパスをまとめる（先にパスを書き換える）
python train.py                                                 # 事前学習 → models/NSLM-2-90M-Base
python train.py --preset sft --init models/NSLM-2-90M-Base --data 自分の設定   # 自分で用意した対話データで SFT
```
対話データの生成と選別のパイプラインは、このリポジトリには含まれていません。同じコマンドをもう一度実行すると、最新のチェックポイントから再開します。出力フォルダに `PAUSE` という空のファイルを置くと、現在のステップの後で保存して終了します。

## ドキュメント
アーキテクチャの設計と実験結果は [docs/](../../docs/README.md) にあります（繁体字中国語）。[更新履歴](Changelog.md)もあります。

## ライセンス
Apache-2.0。[LICENSE](../../LICENSE) を参照してください。
