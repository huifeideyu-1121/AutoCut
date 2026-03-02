# AutoCut

智能语义视频生成工具：基于音频语义将 Markdown 逐字稿、音频和图片智能组装成视频。  
详见 [AutoCut_PRD_v1.md](AutoCut_PRD_v1.md)。

## 环境

- Python 3.10+
- FFmpeg（pydub 依赖）
- （可选）GPU 加速 Whisper

## 安装

```bash
cd AutoCut
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 产品用法（推荐）

无需浏览器或 Gradio，两种方式任选其一。

### 方式一：命令行一条出片

在终端执行一条命令，直接生成 MP4（无需打开网页）：

```bash
python -m autocut.cli make --md 逐字稿.md --audio 录音.mp3 --images 图片文件夹 --out 成片.mp4
```

- 可选：`--api-key sk-...` 或设置环境变量 `OPENAI_API_KEY`；也可用 **FAL_KEY**（见下方）
- 可选：`--whisper base`（默认）或 tiny / small / medium / large

### 语义分段用的 API Key（二选一）

| 方式 | 环境变量 | 说明 |
|------|----------|------|
| **OpenAI** | `OPENAI_API_KEY` | 调用 gpt-4o-mini，需 OpenAI 账号 |
| **FAL（推荐）** | `FAL_KEY` | 通过 [fal.ai 的 OpenRouter 兼容接口](https://fal.ai/models/openrouter/router/openai/v1/chat/completions/api) 调用多种模型（GPT/Claude/Gemini 等），有免费额度 |

**用 FAL 时：**

1. 打开 [fal.ai](https://fal.ai) 注册并获取 API Key。
2. 设置环境变量：`export FAL_KEY="你的FAL_KEY"`（或在网页里填到「API Key」框时选 FAL，见下方）。
3. 可选：指定模型，默认 `openai/gpt-4o-mini`；可改为例如 `google/gemini-2.5-flash`：  
   `export FAL_LLM_MODEL="google/gemini-2.5-flash"`

命令行示例（FAL）：

```bash
export FAL_KEY="your-fal-key"
python -m autocut.cli make --md 逐字稿.md --audio 录音.mp3 --images 图片文件夹 --out 成片.mp4
```

### 方式二：简易网页（无 Gradio）

若希望用网页上传文件，用本机自带的简易服务（不依赖 Gradio，无 localhost 检测）：

```bash
python run_simple_web.py [--port 8765]
```

在浏览器打开 **http://127.0.0.1:8765**（或本机 IP:8765），上传 md、音频、图片并填写 API Key，点击「生成 MP4」即可下载。若已设置 `FAL_KEY`，可留空 API Key 框，将自动走 FAL。

---

## Sprint 1：Markdown + Whisper 时间戳对齐

输出「每句话 → 时间范围」的 JSON。

```bash
python -m autocut.cli s1 --md path/to/transcript.md --audio path/to/recording.mp3 --out sentences.json
```

- `--whisper`: 模型大小，默认 `base`
- V1 仅英文；对齐失败的句子会跳过

## Sprint 2：句子时间戳 + 图片 → EDL

需要 `OPENAI_API_KEY`；图片单文件夹、按文件名自然排序。

```bash
python -m autocut.cli s2 --sentences sentences.json --images path/to/image_folder --out edl.json
```

- 语义分段（OpenAI API）、CLIP 按顺序+语义匹配、段内多图按语义分配子时长
- 运镜/转场随机；转场时长不超过片段时长的 40%
- 若图多于段会提示 `unused_image_count`

## Sprint 3：单图 Ken Burns 运镜

一张图 + 运镜效果 → 输出短视频片段（无音频）。需安装 `moviepy`、`numpy`。

```bash
python -m autocut.cli s3 --image path/to/image.png --out clip.mp4 [--duration 5] [--effect zoom_in]
```

- `--effect`: zoom_in | zoom_out | pan_left | pan_right | pan_up | pan_down
- 输出固定 1920×1080、30fps；图片裁切填满画幅

## Sprint 4：EDL + 音频 → 完整 MP4

多片段拼接、转场重叠、叠加音频，导出 1080p 30fps MP4。

```bash
python -m autocut.cli s4 --edl edl.json --audio recording.mp3 --out video.mp4 [--images path/to/image_folder]
```

- EDL 中的 `image_path` 若为相对路径，需通过 `--images` 指定图片目录

## Sprint 5：Gradio 工作台

Web UI：上传素材 → AI 分析 → EDL 时间线 → 预览(720p) / 导出(1080p) → 保存/加载项目。

**启动前必须用本项目的虚拟环境**（否则会报 `No module named 'autocut'`）：

```bash
cd /Users/lixiaoyu/cursor/AutoCut    # 进入项目目录（按你的实际路径改）

# 1. 激活虚拟环境（必做）
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 2. 若从未装过依赖，先执行一次
pip install -r requirements.txt

# 3. 启动网页（二选一）
python run_app.py [--port 7860]      # 推荐：用脚本启动，默认带公网链接
# 或
python -m autocut.app [--port 7860]  # 仅本机访问 http://127.0.0.1:7860
```

若还没有 `.venv`，先创建：`python3 -m venv .venv`，再执行上面的 1～3。

- 启动成功后终端会打印 `Running on local URL: http://127.0.0.1:7860`，在浏览器打开该地址即可。
- 若提示 localhost 不可访问（如部分网络/代理环境），可加 `--share` 生成公网临时链接。
- 若提示端口被占用（`Cannot find empty port in range: 7860-7860`），可指定其他端口，例如：`python run_app.py --port 7861`。
- 若提示 `When localhost is not accessible`（多因代理或网络设置），可加 `--share` 生成公网链接：`python run_app.py --port 7861 --share`，用终端里打印的 `https://xxx.gradio.live` 在浏览器打开。
- 若浏览器打开后显示 **Internal Server Error**：多为本机代理导致 Gradio 请求被拦截。已默认关闭 Gradio 统计（`GRADIO_ANALYTICS_ENABLED=False`）；若仍报错，请查看运行 `run_app.py` 的终端里的报错堆栈。

- **Tab 1**：上传 1 个 .md、1 个音频、多个图片；填写 OpenAI API Key；点击 Run Analysis。
- **Tab 2**：查看 EDL 时间线（表格）。
- **Tab 3**：Generate Preview（720p）或 Export MP4（1080p）；需保持 Tab 1 的素材已上传。
- **Tab 4**：Save 将 EDL 显示为 JSON 可复制保存；Load 上传项目 JSON 恢复 EDL（恢复后需重新上传音频和图片再预览/导出）。

## 项目结构

```
AutoCut/
  autocut/
    __init__.py
    parse_md.py      # Markdown 解析
    audio.py         # 音频元信息 (pydub)
    whisper_align.py # Whisper 转写 + 与逐字稿对齐
    llm_segment.py   # LLM 语义分段 (OpenAI)
    images.py        # 图片扫描、自然排序
    clip_match.py    # CLIP 图文匹配、段内子时长
    edl_build.py     # EDL 组装（运镜/转场）
    pipeline_s2.py   # Sprint 2 管线
    render_ken_burns.py  # Sprint 3 单图 Ken Burns 渲染
    render_edl.py        # Sprint 4 EDL → 完整 MP4（转场+音频）
    app.py               # Sprint 5 Gradio UI
    cli.py               # CLI (s1 / s2 / s3 / s4)
  requirements.txt
  AutoCut_PRD_v1.md
```
