# サンプルモデル

| モデル | GGUF 形式 | サイズ | 配置 |
| --- | --- | ---: | --- |
| `stories260K.gguf` | F32 | 1.2 MB | リポジトリに同梱 |
| `stories15M-q4_0.gguf` | Q4_0 | 19.1 MB | 配布元から取得 |
| `stories15M-q8_0.gguf` | Q8_0 | 26.7 MB | 配布元から取得 |
| `stories15M.gguf` | F32 | 98.4 MB | 配布元から取得 |

## stories260K

Andrej Karpathy が TinyStories で学習したモデルです。原本は 512 トークンの独自 SentencePiece 語彙 `tok512.bin` を含めて MIT と表示されています。GGUF の語彙とスコアは原本の `tok512.bin` と照合済みです。[原本とライセンス表示](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K)、[学習と語彙の説明](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K/readme.md)、[MIT ライセンス原文](licenses/karpathy-MIT.txt)

同梱ファイルは ggml-org-dev が配布するリトルエンディアンの変換版です。SHA-256 は `270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d` です。[GGUF 配布元の固定リビジョン](https://huggingface.co/ggml-org-dev/stories260K/tree/4fb9893521c60d5a5aea336c7d60e1c09dd39d4c)

## stories15M

Andrej Karpathy の原本モデルは MIT と表示されています。ggml-org-dev の GGUF 配布ページは変換元のモデルを示していますが、GGUF 全体に対するライセンス表記はありません。[原本モデルのライセンス表示](https://huggingface.co/karpathy/tinyllamas/blob/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin)、[GGUF 配布ページ](https://huggingface.co/ggml-org-dev/stories15M)

GGUF には Meta の Llama 2 トークナイザー由来の 32,000 トークンの語彙が含まれます。Meta はトークナイザーを Llama 2 Community License の下で配布しており、同ライセンスの第 1 条には再配布時のライセンス写しと帰属表示に関する条件があります。このプロジェクトでは GGUF を配布元から取得する形式にし、Git 管理から除外しています。[Karpathy の語彙の説明](https://github.com/karpathy/llama2.c#custom-tokenizers)、[Meta の配布案内](https://github.com/meta-llama/llama#download)、[Llama 2 Community License 原文](licenses/llama2-community.txt)、[Meta の帰属表示](licenses/NOTICE.stories15M)

プロジェクトのルートで実行します。Q4_0 または F32 を使う場合は、`file` を上表のファイル名に変更します。

```sh
revision=7ab42450e893fb3e3e2831676418ebf062aa5be6
file=stories15M-q8_0.gguf
curl -fL "https://huggingface.co/ggml-org-dev/stories15M/resolve/$revision/$file" \
  -o "models/$file"
./llama-v -m "models/$file" -p 'Once upon a time' -n 32
```

## 学習データ

両モデルの学習に使われた TinyStories データセットは CDLA-Sharing-1.0 表記です。このディレクトリに含まれるのは推論用のモデルで、学習データは別配布です。[TinyStories データセット](https://huggingface.co/datasets/roneneldan/TinyStories)、[CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/)
