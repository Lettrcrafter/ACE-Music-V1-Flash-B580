# オプションの audio.cpp バックエンド

標準では推奨の自動選択を使います。[audio.cpp](https://github.com/0xShug0/audio.cpp) を導入すると、作成画面のモデル一覧が用途別に分かれます。処理がないときにモデルを選び、サービスの再起動を確認してください。同時に読み込むモデルは一つです。

| 用途 | 例 | 入力と設定 |
| --- | --- | --- |
| 音楽 | Flash Q4 | 説明、対応する場合は歌詞、サンプリング、ストリーミング |
| 読み上げ | Supertonic 3 | 本文、声、速度、ステップ数 |
| 効果音 | MOSS-SoundEffect v2 | 音の説明、除外する音、ステップ数、ガイダンス、長さ |

下書きは用途別に保持し、ライブラリと書き出し機能は共通です。出力は 48 kHz ステレオに変換します。カバー、LoRA、楽譜編集、途中からの再生成には対応する標準モデルを選んでください。文字起こし、音源分離、声のクローンには対応していません。

## デスクトップの設定

Apple シリコンでは Metal、Windows と Linux では CPU エンジンを用意しています。CUDA 用の互換ビルドは別途インストールできます。アプリ内の SHA-256 でエンジンを検証します。エンジンと重みのライセンスは別々です。 [モデルパッケージとライセンス](../../../catalog/models.md)

[モデルガイド](MODELS.md)に従ってカードから導入できます。容量が分かる場合は合計を表示し、それ以外はダウンロード開始時に確認します。失敗したら Hugging Face へのアクセスを確認し、再試行してください。自分でビルドする場合は次の手順を使います。

## ソースからインストール

Python 3.11 以上、Git、CMake 3.20 以上、Ninja、GPU に対応した C++ 開発環境を用意します。プロジェクトのルートで `--models` を設定画面のモデルフォルダーに合わせます。NVIDIA では CUDA 開発ツールを用意し、`metal` を `cuda` に変更します。モデルのライセンスと[サイズ](../../../../src/tools/audiocpp/catalog.json)を確認し、必要な `--add` だけ残してください。

~~~sh
python3 src/tools/audiocpp/install.py --backend metal --models "$HOME/Downloads/ace_music_weights" --add flash-q4 --add supertonic --add moss-sfx
~~~

[固定のコミット](https://github.com/0xShug0/audio.cpp/commit/97ec89001d49c9b51e4f15d659e5175195c04af7) をビルドし、モデルの SHA-256 を確認します。既存の設定は保持します。Flash では `flash-q8` と `flash-f16` も選べます。Supertonic は CPU を使います。[Flash 用パッチ](../../../../src/tools/audiocpp/natural-duration.patch)により、長さが空欄ならモデル自身が曲を計画し、終了トークンまで生成します。非対応ビルドでは長さの指定が必要です。他のモデルでは各モデルの既定値を使います。

## 更新と復元

信頼できる上流コミットの完全な 40 桁のハッシュを `COMMIT` に設定します。ビルド時には外部のコードを実行します。アプリが自動でこのエンジンを更新することはありません。

~~~sh
python3 src/tools/audiocpp/install.py --backend metal --revision "$COMMIT"
~~~

各版は `~/.local/share/acemusic/audiocpp/<先頭 12 桁>` に共存します。設定の詳細項目で推論バックエンドを **audio.cpp** にして、**audio.cpp のバージョン** を開きます。ビルドとモデルを選び、保存して再起動します。推奨版に戻すには `97ec89001d49` を選びます。同一コミットを別の構成で使うには `--build-id` を指定します。モデル、デバイス、`/v1/models?include_params=true` と生成 API に対応した版が必要です。使える項目は版によって変わります。

## 互換モデルの追加

モデルフォルダーに `audio.cpp/<id>.json` を作成します。ID は英数字、ハイフン、アンダースコアで 1～64 文字です。GGUF ファイルまたはモデルフォルダーを設定ファイルからの相対パスか絶対パスで指定します。ビルド時に `--families` で上流のファミリー名をコンマ区切りで指定できます。

~~~json
{
  "family": "moss_soundeffect",
  "kind": "sfx",
  "backend": "metal",
  "path": "moss-soundeffect-v2-q8_0.gguf"
}
~~~

`kind` は `music`、`tts`、`sfx` のいずれか、`mode` は `offline`（既定）または `streaming` です。用途ごとに設定ファイルを分けます。テキスト入力による生成に対応するモデルが対象です。画面には検証できる設定だけを表示します。独自の入力を使うモデルには追加の対応が必要です。

## CLI と API

~~~sh
acemusic serve --models "$HOME/Downloads/ace_music_weights" --audiocpp flash-q4
~~~

`--audiocpp-version ID` でビルドを指定します。起動時にモデルを指定すると画面での切り替えは無効です。`ACEMUSIC_AUDIOCPP_SERVER` に信頼できる実行ファイルの絶対パスを設定すると、その版を優先します。`GET /api/info` の `audio_kind` と `audiocpp_fields` で対応機能を確認できます。`moss-sfx` で `POST /api/sessions` に送る例です。

~~~json
{"caption":"Rain on a wooden roof","audiocpp_options":{"num_steps":100,"negative_prompt":"voices"}}
~~~

サービスは専用プロセスを管理します。ストリーミング設定では再生を無効にしても分割受信します。一時停止すると子プロセスが終了します。再開時は同じシードで再計算し、保存済み部分とサンプルが一致した場合のみ追記します。異なる場合は新規生成してください。
