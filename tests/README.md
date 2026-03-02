# AutoCut 功能测试

本目录包含最小 fixture 与可复现的 CLI 测试（无需 API Key、无需长音频）。

## 环境

在项目根目录激活虚拟环境后执行：

```bash
cd /path/to/AutoCut
source .venv/bin/activate
```

## 运行测试

### 1. 解析 Markdown（parse_md）

```bash
python -c "
from autocut.parse_md import read_md, md_to_plain_sentences
sentences = md_to_plain_sentences(read_md('samples/transcript.md'))
assert len(sentences) >= 3
print('parse_md OK')
"
```

### 2. Sprint 2：句子 + 图片 → EDL（无需 API）

```bash
python -m autocut.cli s2 \
  --sentences tests/fixtures/sentences.json \
  --images tests/fixtures/images \
  --out tests/out/edl.json \
  --match-strategy index_only \
  --segment-granularity fine
```

### 3. Sprint 3：单图 → 短视频

```bash
python -m autocut.cli s3 \
  --image tests/fixtures/images/1.png \
  --out tests/out/s3.mp4 \
  --duration 1.0 \
  --effect static
```

### 4. Sprint 4：EDL + 音频 → 完整 MP4

```bash
python -m autocut.cli s4 \
  --edl tests/out/edl.json \
  --audio tests/fixtures/silent_1s.wav \
  --out tests/out/s4.mp4 \
  --images tests/fixtures/images \
  --resolution 720p
```

### 5. Sprint 6：单图 + 动效模板 → 短视频

```bash
python -m autocut.cli anim \
  --image tests/fixtures/images/1.png \
  --out tests/out/anim.mp4 \
  --duration 1.5 \
  --template fade_only
```

### 6. Gradio 应用创建（不启动服务器）

```bash
python -c "from autocut.app import create_app; create_app(); print('create_app OK')"
```

## Fixture 说明

- `tests/fixtures/sentences.json`：3 句带时间戳的句子（对应 Sprint 2 输入）
- `tests/fixtures/images/`：3 张 320×180 的 PNG（1.png, 2.png, 3.png）
- `tests/fixtures/silent_1s.wav`：1 秒静音 WAV，用于 s4 渲染

## 输出

测试成功后会在 `tests/out/` 生成：

- `edl.json`：Sprint 2 输出的 EDL
- `s3.mp4`：单图 Ken Burns 短视频
- `s4.mp4`：EDL + 音频渲染的 720p MP4
- `anim.mp4`：单图动效短视频
