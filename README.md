# MIDI 分析・生成ツール

## 概要

このプロジェクトは、MIDIファイルのコーパスを分析し、それに基づいて新しい音楽を生成するためのツールです。
統計的な分析機能、シンプルなマルコフ連鎖による生成、そして高度なTransformerモデル（GPT-2）を利用した生成の3つの主要機能を提供します。

## 主な機能

- **MIDIコーパス分析 (`analyze`)**
  - MIDIファイル群の音高、リズム、音の密度、楽器の使用頻度といった音楽的特徴を分析し、レポートを出力します。

- **マルコフ連鎖による音楽生成 (`train-markov`)**
  - MIDIコーパスから学習した単純なマルコフ連鎖モデルを用いて、新しい単旋律のメロディを生成します。

- **Transformerによる音楽生成 (`train-transformer`, `generate`)**
  - GPT-2モデルをMIDIデータでファインチューニングし、複数トラックを持つ新しい楽曲を生成します。

## 必要なもの

- Python 3.11以上
- `uv` または `pip`

### 依存ライブラリ

本プロジェクトは以下のライブラリに依存します。

- `pretty-midi`
- `numpy`
- `miditok`
- `transformers`
- `accelerate`
- `torch`

## インストール

1.  **リポジトリをクローンします。**
    ```bash
    git clone <repository-url>
    cd <repository-folder>
    ```

2.  **仮想環境を作成し、依存ライブラリをインストールします。**
    `uv`を使用する場合：
    ```bash
    uv venv
    uv pip install accelerate miditok numpy "pretty-midi>=0.2.11" transformers torch
    ```

    **Note:** `torch`はご自身の環境（CPU/GPU）に応じて適切なバージョンをインストールしてください。詳細は[PyTorch公式サイト](https://pytorch.org/get-started/locally/)を参照してください。

## 使い方

スクリプトは`main.py`を実行して使用します。

```bash
python main.py [mode] [options]
```

### 1. MIDIファイルの準備

分析や学習に使用したいMIDIファイルを`./midi/`ディレクトリに配置してください。

### 2. モードの選択

#### コーパスの分析
`analyze`モードを使用します。
```bash
python main.py analyze --midi_dir ./midi/
```

#### マルコフ連鎖での生成
`train-markov`モードを使用します。学習後、5つのサンプルMIDIが`./midi_output/`に生成されます。
```bash
python main.py train-markov --midi_dir ./midi/ --length 200
```
- `--length`: 生成されるメロディのノート（音符）数を指定します。

#### Transformerモデルの学習
`train-transformer`モードを使用します。学習済みモデルは`./model_output/`に保存されます。
```bash
python main.py train-transformer --midi_dir ./midi/ --epochs 20
```
- `--epochs`: 学習のエポック数を指定します。

#### Transformerモデルでの生成
`generate`モードを使用します。`./model_output/`に保存されたモデルを使い、新しいMIDIファイルを`./midi_output/`に生成します。
```bash
python main.py generate --output my_song.mid --length 2048
```
- `--output`: 出力ファイル名を指定します。
- `--length`: 生成されるシーケンスのトークン長を指定します。

## ディレクトリ構成

```
.
├── midi/               # 分析・学習用の入力MIDIファイルを配置
├── midi_output/        # 生成されたMIDIファイルの出力先
├── model_output/       # 学習済みTransformerモデルの保存先
├── main.py             # メインスクリプト
└── README.md           # このファイル
```
