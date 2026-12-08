# NSLM-2

[![GitHub Repo stars](https://img.shields.io/github/stars/AmanoShizukikun/NSLM-2?style=social)](https://github.com/AmanoShizukikun/NSLM-2/stargazers)
[![GitHub last commit](https://img.shields.io/github/last-commit/AmanoShizukikun/NSLM-2)](https://github.com/AmanoShizukikun/NSLM-2/commits/main)
[![GitHub release](https://img.shields.io/github/v/release/AmanoShizukikun/NSLM-2)](https://github.com/AmanoShizukikun/NSLM-2/releases)

\[ [中文](../../README.md) | [English](README_en.md) | 日本語 \]

> [!TIP]
> **インストール不要、ブラウザですぐ試せます：[長門櫻とチャット](https://amanoshizukikun.github.io/apps/sakura-chat/)**
>
> 初回は NSLM-2-90M-1206（fp16、約 190 MB）をブラウザにダウンロードし、その後はお使いの端末上で動きます。WebGPU に対応していれば GPU、対応していなければ CPU で推論します。会話・記憶・リマインダーはブラウザの中だけに保存され、ネット検索を使うときだけウィキペディアに接続します。画面は繁体字中国語です。

> このページは中国語版 README の簡略版です。正確な内容は中国語版を参照してください。

## 紹介
**NSLM-2**（Nagato Sakura Language Model 2、長門櫻言語モデル第 2 世代）は、ゼロから学習した小型言語モデルと、その学習パイプライン、推論ランタイム、チャット画面をまとめたプロジェクトです。**繁体字中国語（台湾）でのロールプレイと雑談**を主な対象とし、英語と日本語にも対応します。パラメータ数は 9,000 万で、量子化するとメモリ 2 GB の開発ボードでもリアルタイムに会話できます。

- **独自アーキテクチャ**：pre-norm の decoder-only Transformer。各部品は個別に無効化でき、採用するかどうかはアブレーションで決めます。
- **エッジデバイスで動作**：ONNX Runtime int8 で配備。RK3399 ボード（A72 2 コア）で毎秒約 28 トークン。
- **独自の tokenizer とチャットプロトコル**：繁体字向けに調整した 32k byte-level BPE と `nslm-chat/1.1`（キャラクターカード、思考、動作、表情、記憶ツール、推論強度）。
- **同じ画面を 4 つの形で**：デスクトップ WebUI、推論サーバーの Web ページ、Windows アプリ、Android アプリ。

## 現在の状況
- **正式版の対話モデル NSLM-2-90M-1206 を公開しました**（2026-12-06）：[safetensors](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206)、[GGUF](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206-GGUF)、[ONNX](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206-ONNX)。ロールプレイ、適応的な思考（推論強度 低／中／高／最高）、「考える → ツールを呼ぶ → 結果を見て考える → 返答」の順のツール呼び出しに対応します。アプリと WebUI の「モデルのダウンロード」から直接ダウンロードできます。
- 9,000 万パラメータの限界：**事実をよく間違えます**（正しい Wikipedia の記事を見つけても読み違えることがあります）。調べものには使わないでください。モデル単体では安全上重要な問題の 81% に合格します。公開して使う場合は、このリポジトリの実行環境（アプリ、WebUI、推論サーバーはすべて保護機能を内蔵し、保護込みで 100%）を使ってください。詳しくは[モデルカード](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206)を参照してください。
- 事前学習モデル **NSLM-2-90M-Base**（ローカル:グローバル注意と Muon）も [Hugging Face](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-Base) で公開しています（事前学習のみで、対話モデルではありません）。
- 旧世代（v1 アーキテクチャ、NS-LM 1.x）は [Nagato-Sakura-Language-Model](https://github.com/AmanoShizukikun/Nagato-Sakura-Language-Model) にあります。モデルに互換性はありません。

![preview](../preview/2.0.0-dev.jpg)

## モデル一覧
正式版の対話モデルには公開日（`-MMDD`）が付き、GGUF 版と ONNX 版はさらに `-GGUF`、`-ONNX` が付きます。

| モデル | 種類 | コンテキスト長 | 規模 | 状態 |
|---|---|---|---|---|
| NSLM-2-90M-1206 | Chat | 65536 | 90M | 正式版：[safetensors](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206)（FP32）、[GGUF](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206-GGUF)（F16、Q8_0）、[ONNX](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-1206-ONNX)（int8、FP32） |
| NSLM-2-90M-Base | Base | 学習時 32768 → 65536 | 90M | [Hugging Face](https://huggingface.co/AmanoShizukikun/NSLM-2-90M-Base) で公開（FP32 safetensors） |
| NSLM-2-90M-1112 | Chat | 2048 | 90M | 旧版（Base-1112 から微調整）、比較用 |
| NSLM-2-90M-Base-1112 | Base | 2048 | 90M | 旧版の事前学習モデル |

## クイックスタート
Python 3.11 以上と、GPU に合った PyTorch（https://pytorch.org/）を入れてから実行します。
```shell
git clone https://github.com/AmanoShizukikun/NSLM-2.git
cd NSLM-2
pip install -r requirements.txt
python -m pytest tests
hf download AmanoShizukikun/NSLM-2-90M-1206 --local-dir models/NSLM-2-90M-1206
```
WebUI やアプリの「設定 › モデルのダウンロード」からもダウンロードできます。

### 推論
```shell
python inference.py --model models/NSLM-2-90M-1206                # 対話モード
python scripts/deploy/export_onnx.py --model モデルのフォルダ      # int8 ONNX を書き出す → <モデル>/onnx-int8
python inference.py --model モデルのフォルダ/onnx-int8             # ONNX Runtime で推論
python webui/app.py                                               # デスクトップ WebUI（http://127.0.0.1:7860）
python scripts/deploy/nslm_server.py --model モデルのフォルダ/onnx-int8 --port 8080 --preload   # 推論サーバー
```
推論サーバーは Python と ONNX Runtime だけで動きます。`/` で Web ページを、OpenAI および llama.cpp 互換の API（`/v1/chat/completions`、`/v1/models`、`/completion`、`/props`、`/health`）を提供します。推論時の保護（未成年者の保護、自傷に関する相談窓口の案内）は常に有効です。

### アプリ（Windows／Android）
`apps/nslm-app` は Tauri 2 のアプリで、コアは Rust です。端末上で推論でき（ONNX は CPU でスマートフォンでも動作、GGUF は Windows で llama.cpp により CPU・独立 GPU・内蔵 GPU で動作、PyTorch safetensors にも対応）、推論サーバーにも接続できます。Hugging Face からのモデルのダウンロード、音声通話とビデオ通話もあります。ビルド方法は [apps/nslm-app/README.md](../../apps/nslm-app/README.md)（中国語）を参照してください。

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
