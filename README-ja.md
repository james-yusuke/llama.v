# llama.v

[English](README.md) · 日本語

小型の Llama と Qwen2 の GGUF モデルで文章を生成する V 言語の CLI です。CPU と Vulkan GPU のテンソル演算に VTL を使います。

## CPU で実行

V 0.5.2 のリビジョン `ba41fa1` で動作確認しています。`v install --locked` で VTL とその推移依存を固定バージョンで取得します。約 1.2 MB の `stories260K.gguf` を同梱しています。

```sh
v install --locked
v -prod -o llama-v .
./llama-v -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

```text
Once upon a time, there was a little girl named Lily. She loved to play outside in the park. One day, she saw
```

`-n N` は最大生成トークン数です。`-n auto` または `--auto` を指定すると、モデルの終了トークンか、キャッシュ内で使えるコンテキストの上限まで生成します。`--temp 0.8 --seed 42` でシード付きのサンプリングを使えます。オプション一覧は `./llama-v --help` で表示します。

Qwen3 系で `--thinking` を指定すると、`-p` の質問文から思考用のプロンプトを組み立てます。`--until-answer` は思考を有効にし、回答用の枠を確保します。`--until-answer` のデフォルトの生成モードは `auto` です。 [Qwen3.5 の実行例](models/README-ja.md#取得と実行)

## GPU で実行

GPU 版は `-d vulkan` でビルドし、実行時に `--gpu` を指定します。

```mermaid
flowchart TB
    accTitle: 文章生成時の CPU と GPU の役割
    input["プロンプトと GGUF モデル"] --> host["CPU で推論<br/>トークン化・正規化<br/>アテンション・RoPE<br/>KV キャッシュ"]
    host --> text["CPU<br/>トークンを選択・デコード"]
    host <-->|"射影と出力ロジット"| backend["VTL の行列・ベクトル積"]
    backend -->|"既定"| cpu["CPU"]
    backend -->|"--gpu"| gpu["Vulkan GPU<br/>Q4_0 と Q8_0 を圧縮したまま再利用"]
```

### macOS

Apple M4 と MoltenVK 1.4.2 で動作確認しました。VTL beta.3 向けに MoltenVK を直接リンクします。

```sh
brew install vulkan-headers
mkdir -p .build/moltenvk/link
curl -fL https://github.com/KhronosGroup/MoltenVK/releases/download/v1.4.2/MoltenVK-macos.tar \
  -o .build/moltenvk/MoltenVK-macos.tar
tar -xf .build/moltenvk/MoltenVK-macos.tar -C .build/moltenvk

ln -sf ../MoltenVK/MoltenVK/dynamic/dylib/macOS/libMoltenVK.dylib \
  .build/moltenvk/link/libMoltenVK.dylib
ln -sf libMoltenVK.dylib .build/moltenvk/link/libvulkan.dylib

moltenvk_link="$PWD/.build/moltenvk/link"
v -prod -d vulkan -ldflags "-L$moltenvk_link -Wl,-rpath,$moltenvk_link" -o llama-v .
```

### Linux

Vulkan のヘッダーとローダー（Debian / Ubuntu では `libvulkan-dev`）、および GPU 用の Vulkan ドライバーを用意します。

```sh
v -prod -d vulkan -o llama-v .
```

ビルド後は次のコマンドで実行します。選ばれた GPU は標準エラー出力に表示されます。

```sh
./llama-v --gpu -m models/stories260K.gguf -p 'Once upon a time' -n 32
```

## CI とリリース

GitHub Actions はプルリクエスト、`main` への push、手動実行で動きます。依存関係は `v.mod.lock` に記録された Git リポジトリとリビジョンから直接取得します。CPU テストを実行し、Linux x86-64 と Apple Silicon Mac の CPU 版・Vulkan 版をビルドします。各パッケージを展開し、同梱の `stories260K.gguf` で CPU 推論を確認します。 [ワークフロー](.github/workflows/ci.yml)

`v0.1.0` などのバージョンタグを push すると、同じ検証を通過したアーカイブと `SHA256SUMS` が GitHub Releases に公開されます。macOS の Vulkan 版には MoltenVK が付属します。Linux の Vulkan 版には Vulkan ローダー（Ubuntu では `libvulkan1`）が必要で、`--gpu` で実行するには GPU 用ドライバーも必要です。 [GitHub Releases](https://github.com/james-yusuke/llama.v/releases)

## 対応範囲

- リトルエンディアンの単一ファイル GGUF v3 に対応します。対象は `llama`、`qwen2`、`qwen3`、`qwen3moe`、およびテキスト推論用の `qwen35` です。Qwen3.5 はゲート付き全区間アテンションと Gated DeltaNet を組み合わせます。再帰状態は CPU で更新し、射影はどちらのバックエンドでも計算できます。
- 重み形式は F32、F16、Q4_0、Q4_1、Q8_0、Q4_K、Q5_K、Q6_K です。CPU は量子化行列をメモリマップした GGUF から読み取ります。Vulkan は圧縮したブロックを転送し、行列とベクトルの積を計算しながら展開します。
- GGUF ファイルと Vulkan 重みの上限はそれぞれ 12 GiB、CPU で展開する重みは 768 MiB、KV キャッシュと再帰状態の合計は 128 MiB です。Qwen3.5 を短いプロンプトで試す場合は `-c 256` を指定できます。
- Qwen3.5 の 0.8B、2B、4B、9B、Qwen3 0.6B、DeepSeek-R1-Distill-Qwen 1.5B は、CPU と Apple M4 の Vulkan で動作確認済みです。 [モデル一覧](models/README-ja.md)
- `stories260K`、`stories15M` の 4 形式、`stories42M`・`SmolLM2-135M`・`SmolLM2-135M-Instruct` の Q8_0 で、CPU と Apple M4 GPU の生成出力を llama.cpp と照合しました。
- `Qwen2.5-0.5B-Instruct` 公式 Q4_0 と `Tiny-Moe` の Q8_0 は、CPU と Apple M4 の Vulkan で動作確認済みです。 [モデルの取得と実行例](models/README-ja.md)
- `Loggenix MoE 0.12B-A0.08B` v2 の Q8_0 は、CPU と Apple M4 の Vulkan で動作確認済みです。公開設定でトークンごとに8個中2個のエキスパートを選びます。 [Loggenix の取得と実行例](models/README-ja.md#取得と実行)

## ライセンス

llama.v のソースコードは MIT です。[llama.v の LICENSE](LICENSE) · [モデルの出典とライセンス](models/README-ja.md#出典とライセンス)

依存する VTL と VSL は MIT、macOS の Vulkan 実行手順で使う MoltenVK は Apache-2.0 です。[VTL](https://github.com/vlang/vtl/blob/v0.2.0-beta.3/LICENSE)、[VSL](https://github.com/vlang/vsl/blob/v0.2.0-beta.3/LICENSE)、[MoltenVK](https://github.com/KhronosGroup/MoltenVK/blob/v1.4.2/LICENSE)

モデルファイルの形式は [GGUF 仕様](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) を参照してください。
