# NSLM-2

[![GitHub Repo stars](https://img.shields.io/github/stars/AmanoShizukikun/NSLM-2?style=social)](https://github.com/AmanoShizukikun/NSLM-2/stargazers)
[![GitHub last commit](https://img.shields.io/github/last-commit/AmanoShizukikun/NSLM-2)](https://github.com/AmanoShizukikun/NSLM-2/commits/main)
[![GitHub release](https://img.shields.io/github/v/release/AmanoShizukikun/NSLM-2)](https://github.com/AmanoShizukikun/NSLM-2/releases)

\[ [中文](../../README.md) | English | [日本語](README_jp.md) \]

> This page is a shorter version of the Chinese README, which is the reference.

## Introduction
**NSLM-2** (Nagato Sakura Language Model 2) is a small language model trained from scratch, together with its training pipeline, inference runtimes and chat interfaces. It focuses on **role-play and companion chat in Traditional Chinese (Taiwan)**, with English and Japanese as secondary languages. The model has 90M parameters and, once quantized, chats in real time on a development board with 2 GB of memory.

- **Own architecture**: a pre-norm decoder-only Transformer. Every component can be switched off, and ablations decide what stays.
- **Runs on edge devices**: deployed as ONNX Runtime int8; about 28 tokens/s on an RK3399 board (two A72 cores).
- **Own tokenizer and chat protocol**: a 32k byte-level BPE tuned for Traditional Chinese, and `nslm-chat/1.1` (character cards, thinking, actions, expressions, memory tools, reasoning effort).
- **One interface, four ways to use it**: desktop WebUI, the web page of the inference server, a Windows desktop app and an Android app.

## Status
- Under development. **No weights are released yet**: the latest chat model (r4) does not meet the safety bar for release on its own.
- A new base model, **Base2** (local:global attention and the Muon optimizer), is in training.
- The previous generation (v1 architecture, NS-LM 1.x) lives in [Nagato-Sakura-Language-Model](https://github.com/AmanoShizukikun/Nagato-Sakura-Language-Model). Its models are not compatible.

![preview](../preview/2.0.0-dev.jpg)

## Architecture
| Component | Design |
|---|---|
| Size | 24 layers, width 512, FFN 1536; 89.3M parameters; vocabulary 32,768 |
| Position | RoPE |
| Attention | GQA (8 heads, 2 KV heads), QK-Norm, head-wise gate, value residual |
| Local:global attention (Base2) | one global layer in every four; the others see the last 128 tokens |
| Embedding | tied input and output embeddings |
| Deployment | ONNX Runtime int8 with a shared KV buffer |

## Models
| Model | Type | Context | Size | Status |
|---|---|---|---|---|
| NSLM-2-90M | Chat | 2048 | 90M | in development (r4), not released |
| NSLM-2-90M-Base | Base | 2048 | 90M | done, not released |
| NSLM-2-90M-Base2 | Base | trained at 32768 → 65536 | 90M | in training |

## Quick start
Install Python 3.11 or later and PyTorch for your GPU (https://pytorch.org/), then:
```shell
git clone https://github.com/AmanoShizukikun/NSLM-2.git
cd NSLM-2
pip install -r requirements.txt
python -m pytest tests
```

### Inference
```shell
python inference.py --model path/to/model                       # interactive chat
python scripts/deploy/export_onnx.py --model path/to/model      # export int8 ONNX → <model>/onnx-int8
python inference.py --model path/to/model/onnx-int8             # ONNX Runtime
python webui/app.py                                             # desktop WebUI at http://127.0.0.1:7860
python scripts/deploy/nslm_server.py --model path/to/model/onnx-int8 --port 8080 --preload   # inference server
```
The inference server is pure Python with ONNX Runtime. It serves a web page at `/` and an API compatible with OpenAI and llama.cpp (`/v1/chat/completions`, `/v1/models`, `/completion`, `/props`, `/health`). Inference-time safeguards (protection of minors, self-harm help resources) are always on.

### Apps (Windows and Android)
`apps/nslm-app` is a Tauri 2 app with a Rust core. It currently connects to the inference server; on-device inference, a model download page and voice and video calls are in development. See [apps/nslm-app/README.md](../../apps/nslm-app/README.md) (Chinese).

### Training
```shell
python scripts/data/pack_pretrain.py --config pretrain_example  # pack the pre-training corpus (edit the paths first)
python train.py                                                 # pre-training → models/NSLM-2-90M-Base
python train.py --preset sft --init models/NSLM-2-90M-Base --data your_mix   # SFT on your own packed chat data
```
The pipeline that generates and filters the chat data is not part of this repository. Running the same command again resumes from the latest checkpoint. An empty file named `PAUSE` in the output folder makes training save and exit after the current step.

## Documentation
Architecture notes and experiment results are in [docs/](../../docs/README.md) (Traditional Chinese). See also the [changelog](Changelog.md).

## License
Apache-2.0. See [LICENSE](../../LICENSE).
