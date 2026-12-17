# 可选的 audio.cpp 后端

应用默认沿用推荐的自动选择。接入 [audio.cpp](https://github.com/0xShug0/audio.cpp) 后，创作区按任务列出已安装模型。服务空闲时选择模型，确认重启，界面会随模型变化。一次只加载一个模型。

| 任务 | 示例 | 界面 |
| --- | --- | --- |
| 音乐 | Flash Q4 | 描述、模型支持的歌词、采样及流式选项 |
| 语音合成 | Supertonic 3 | 朗读文本、音色、语速、推理步数 |
| 音效 | MOSS-SoundEffect v2 | 声音描述、排除的声音、步数、引导强度、长度 |

三类任务分别保存草稿，共用曲库和导出功能。音频统一为 48 kHz 双声道。翻唱、LoRA、乐谱编辑、从切点重新生成等功能请切回相应的原生模型。转写、分轨和声音克隆需要不同输入，本次接入不含这些流程。

## 桌面安装

Apple 芯片 Mac 默认提供 Metal 引擎，Windows 和 Linux 提供通用 CPU 引擎。使用 CUDA 可另外安装兼容版本。应用按安装包内的 SHA-256 校验引擎。引擎与权重各有许可。 [模型包与许可](../../../catalog/models.md)

按[模型指南](MODELS.md)从卡片安装。已知大小的文件会显示合计容量，其余文件在点击下载后查询。查询失败时，检查 Hugging Face 访问权限，再点击「重试」。需要自行编译引擎时，再看下面的源码安装步骤。

## 从项目源码安装

准备 Python 3.11 或以上版本、Git、CMake 3.20 或以上版本、Ninja 和适配显卡的 C++ 编译环境。在项目根目录执行以下命令，把 `--models` 改为设置里显示的模型目录。NVIDIA 用户请安装 CUDA 开发工具并将 `metal` 改成 `cuda`。按需保留 `--add`，下载前请确认模型许可和[文件大小](../../../../src/tools/audiocpp/catalog.json)。

~~~sh
python3 src/tools/audiocpp/install.py --backend metal --models "$HOME/Downloads/ace_music_weights" --add flash-q4 --add supertonic --add moss-sfx
~~~

工具会编译[固定提交](https://github.com/0xShug0/audio.cpp/commit/97ec89001d49c9b51e4f15d659e5175195c04af7)，校验模型的 SHA-256，并保留已修改的配置。Flash 还有 `flash-q8` 和 `flash-f16`，Supertonic 的预设使用 CPU。固定版带有 [Flash 时长补丁](../../../../src/tools/audiocpp/natural-duration.patch)，留空时长时，由模型自行规划并生成到结束标记。不支持这个功能的版本需要手动填写 Flash 时长。其它模型使用各自的默认值。

## 更新或回退

将 `COMMIT` 设为你信任的上游完整 40 位提交号。编译会运行第三方代码。应用不会自动下载或更新这个后端。

~~~sh
python3 src/tools/audiocpp/install.py --backend metal --revision "$COMMIT"
~~~

各版本并排安装在 `~/.local/share/acemusic/audiocpp/<提交号前 12 位>`。打开设置，展开 **高级 · 推理后端**，选择 **audio.cpp**，再展开 **audio.cpp 版本**。选好版本和模型，保存并重启服务。回退时选 `97ec89001d49`。同一提交有不同编译配置时，使用 `--build-id` 另取名称。自选版本需要支持对应模型和设备、`/v1/models?include_params=true` 以及生成接口。显示的参数会跟随版本能力变化。

## 添加兼容模型

在模型目录下新建 `audio.cpp/<id>.json`，ID 使用 1 至 64 个英文字母、数字、短横线或下划线。模型可以是 GGUF 文件或目录，路径支持绝对路径或相对于配置文件的路径。编译时可以用 `--families` 指定上游模型家族，多个名称用英文逗号分隔。

~~~json
{
  "family": "moss_soundeffect",
  "kind": "sfx",
  "backend": "metal",
  "path": "moss-soundeffect-v2-q8_0.gguf"
}
~~~

`kind` 填 `music`、`tts` 或 `sfx`，`mode` 填 `offline`（默认）或 `streaming`。同一模型支持多种任务时，为每种任务建一份配置。只接入符合生成接口的文本输入模型。界面开放经过校验的参数，新模型有特殊输入时需要单独适配。

## 命令行和 API

~~~sh
acemusic serve --models "$HOME/Downloads/ace_music_weights" --audiocpp flash-q4
~~~

用 `--audiocpp-version ID` 指定版本。通过启动参数指定模型后，界面会锁定模型选择。也可将 `ACEMUSIC_AUDIOCPP_SERVER` 设为可信程序的绝对路径，优先使用外部版本。查询 `GET /api/info` 中的 `audio_kind`、`audiocpp_fields` 和支持的功能。若运行的是 `moss-sfx`，可向 `POST /api/sessions` 发送以下内容。

~~~json
{"caption":"Rain on a wooden roof","audiocpp_options":{"num_steps":100,"negative_prompt":"voices"}}
~~~

服务自行管理独立的推理进程。使用流式配置时，关闭边生成边播放后仍会分块接收数据。暂停会结束该推理进程。恢复时用原种子重新计算，验证已保存部分逐采样一致后再续写。如果版本或模型导致结果不同，请重新生成。
