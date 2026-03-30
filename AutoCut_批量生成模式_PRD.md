# AutoCut 批量生成模式 — 产品需求文档

| 字段 | 值 |
|------|-----|
| 版本 | V1.5 |
| 日期 | 2026年3月4日 |
| 状态 | Draft |
| 所属产品 | AutoCut 智能语义视频生成工具 |
| 功能定位 | 新增功能模块，支持一次性生成多个视频 |

---

## 1. 背景与问题

### 1.1 当前痛点

AutoCut 目前每次只能处理一个视频项目，完整流程需要手动操作三步：上传素材 → 点击分析 → 点击导出。如果用户需要生成 10 个视频，就要重复 30 次点击操作，并且每次都必须等上一个视频处理完成后才能开始下一个。对于内容创作者来说，一个系列通常包含 10~50 个视频，按当前流程逐个处理需要数小时的人工值守。

### 1.2 目标

让用户能够一次性提交多个视频项目的素材，系统自动批量处理并输出全部视频，过程中无需人工干预。

---

## 2. 核心流程

### 2.1 用户操作

| 步骤 | 操作 | 说明 |
|------|------|------|
| 1 | 按约定结构组织素材文件夹 | 一次性准备，离线完成 |
| 2 | 在 UI 中选择批量输入文件夹 | 一次点击 |
| 3 | 点击"批量生成" | 一次点击 |
| 4 | 等待完成，查看结果 | 无需干预 |

整个过程从 30 次点击缩减为 2 次点击。

### 2.2 素材文件夹结构约定

```
batch_input/
├── video_01/
│   ├── script.md          # Markdown 逐字稿
│   ├── audio.mp3          # 音频文件（支持 .mp3 / .wav / .m4a）
│   └── images/            # 图片文件夹
│       ├── Frame 01 - xxx.png
│       ├── Frame 02 - xxx.png
│       └── ...
├── video_02/
│   ├── script.md
│   ├── audio.mp3
│   └── images/
│       └── ...
├── ...
└── video_10/
    ├── script.md
    ├── audio.mp3
    └── images/
        └── ...
```

**命名规则：**

- 每个子文件夹 = 一个视频项目，文件夹名即为输出视频的文件名
- 子文件夹内必须包含：1 个 `.md` 文件、1 个音频文件、1 个 `images/` 文件夹
- 如果子文件夹内有多个 `.md` 或音频文件，取第一个（按文件名排序）
- `images/` 文件夹内的图片按现有的文件名解析规则处理

### 2.3 输出结构

```
batch_output/
├── video_01.mp4
├── video_02.mp4
├── ...
├── video_10.mp4
└── batch_report.json       # 批量处理报告
```

---

## 3. 功能需求

### 3.1 输入校验

系统在开始处理前，先扫描整个 `batch_input/` 文件夹做预校验：

| 校验项 | 不通过时的处理 |
|-------|-------------|
| 子文件夹缺少 `.md` 文件 | 标记为"跳过"，不阻塞其他项目 |
| 子文件夹缺少音频文件 | 标记为"跳过" |
| 子文件夹缺少 `images/` 或图片数量为 0 | 标记为"跳过" |
| 图片文件格式不支持 | 忽略该图片，其余正常处理 |
| 整个 `batch_input/` 为空或不存在 | 报错，终止 |

预校验完成后，在 UI 上显示扫描结果摘要：

```
扫描完成：发现 10 个项目
  ✅ 可处理：8 个
  ⚠️ 素材不完整，将跳过：2 个（video_03: 缺少音频, video_07: 缺少图片）
是否开始批量生成？
```

用户确认后开始处理。

### 3.2 批量处理流水线

对每个通过校验的项目，自动执行完整的现有 Pipeline：

```
图片文件名解析 → Whisper 转写 → 文本-时间戳对齐 → 动效分配 → 渲染导出
```

**关键行为：**

- 跳过预览步骤，使用系统自动分配的动效和参数直接渲染
- 所有项目共享同一套全局设置（分辨率、帧率、动效风格）
- 单个项目处理失败不阻塞其他项目，记录错误后继续下一个
- 每个项目处理完成后立即写入输出文件，不等全部完成

### 3.3 进度显示

UI 上显示批量处理进度面板：

```
批量生成进度：3 / 8 完成

video_01  ██████████ 完成  (01:32)
video_02  ██████████ 完成  (01:45)
video_04  ██████░░░░ 渲染中... 62%
video_05  ░░░░░░░░░░ 排队中
video_06  ░░░░░░░░░░ 排队中
video_08  ░░░░░░░░░░ 排队中
video_09  ░░░░░░░░░░ 排队中
video_10  ░░░░░░░░░░ 排队中

预计剩余时间：约 12 分钟
```

每个项目显示以下状态之一：排队中 → 分析中 → 渲染中（含百分比）→ 完成（含耗时）/ 失败（含原因）。

### 3.4 批量处理报告

全部处理完成后，生成 `batch_report.json`：

```json
{
  "total": 10,
  "processed": 8,
  "skipped": 2,
  "succeeded": 7,
  "failed": 1,
  "total_duration": "15:32",
  "projects": [
    {
      "name": "video_01",
      "status": "success",
      "output": "batch_output/video_01.mp4",
      "duration": "01:32",
      "video_length": "09:45",
      "segments": 108,
      "match_rate": 0.96
    },
    {
      "name": "video_03",
      "status": "skipped",
      "reason": "缺少音频文件"
    },
    {
      "name": "video_08",
      "status": "failed",
      "reason": "Whisper 转写失败：音频文件损坏",
      "error_detail": "ffmpeg: Invalid data found when processing input"
    }
  ]
}
```

同时在 UI 上以可视化方式展示报告，方便用户快速查看哪些成功、哪些需要处理。

### 3.5 全局设置

批量模式下所有项目共享的统一设置，在点击"批量生成"前可配置：

| 设置项 | 默认值 | 说明 |
|-------|-------|------|
| 输出分辨率 | 1080p | 720p / 1080p / 2K |
| 帧率 | 30fps | 24 / 30 fps |
| 动效风格 | 自动 | 自动（按图片类型分配）/ 统一淡入 / 统一滑入 / 关闭动效 |
| 匹配阈值 | 0.5 | 图片-文本匹配阈值 |
| 输出文件夹 | batch_output/ | 可自定义路径 |

---

## 4. 并行处理

### 4.1 并行策略

使用 Python `multiprocessing` 同时处理多个项目。并行发生在项目级别（每个项目是一个独立进程），不在项目内部并行。

| 参数 | 默认值 | 说明 |
|------|-------|------|
| 最大并行数 | `CPU核心数 // 2` | 8 核 Mac 默认同时跑 4 个 |
| 单进程内存限制 | 3GB | 超出时排队等待 |
| 用户可调节 | 是 | UI 上提供"并行数"滑杆（1~CPU核心数） |

### 4.2 并行安全

- 每个进程独立工作在自己的临时目录中，进程间无共享状态
- 输出文件写入使用项目名作为文件名，不存在写入冲突
- 进度信息通过 `multiprocessing.Queue` 回传主进程，主进程更新 UI
- 单个进程崩溃不影响其他进程，主进程捕获异常并记录到报告中

### 4.3 性能预估

以 10 分钟视频、108 张图片为基准：

| 场景 | 单个视频耗时 | 10 个视频总耗时 |
|------|-----------|-------------|
| 串行（并行数=1） | ~8 分钟 | ~80 分钟 |
| 4 并行（8核 Mac） | ~8 分钟 | ~24 分钟 |
| 6 并行（12核 Mac） | ~8 分钟 | ~16 分钟 |

瓶颈在渲染阶段（占单个视频 80% 以上的处理时间），Whisper 分析阶段相对较快。

---

## 5. UI 设计

### 5.1 入口

在现有 Gradio 界面中新增一个 Tab："批量生成"，与现有的"单个生成"Tab 并列。

### 5.2 批量生成 Tab 布局

```
┌─────────────────────────────────────────────────┐
│  📁 选择批量输入文件夹：[________] [浏览]       │
│                                                 │
│  ⚙️ 全局设置                                    │
│  分辨率: [1080p ▼]  帧率: [30fps ▼]            │
│  动效风格: [自动 ▼]  并行数: [4 ━━━●━━]        │
│  输出文件夹: [batch_output/] [浏览]             │
│                                                 │
│  [🔍 扫描素材]                                   │
│                                                 │
│  ┌── 扫描结果 ──────────────────────────────┐   │
│  │ ✅ 可处理：8 个                           │   │
│  │ ⚠️ 将跳过：2 个（展开查看详情）           │   │
│  └──────────────────────────────────────────┘   │
│                                                 │
│  [🚀 开始批量生成]                               │
│                                                 │
│  ┌── 进度面板 ──────────────────────────────┐   │
│  │ video_01  ██████████ 完成  01:32         │   │
│  │ video_02  ██████░░░░ 渲染中 62%          │   │
│  │ video_04  ░░░░░░░░░░ 排队中              │   │
│  │ ...                                      │   │
│  │                                          │   │
│  │ 总进度：3/8  预计剩余：12分钟            │   │
│  └──────────────────────────────────────────┘   │
│                                                 │
│  [📊 查看报告]  [📂 打开输出文件夹]              │
└─────────────────────────────────────────────────┘
```

### 5.3 交互规则

- "扫描素材"按钮：点击后执行预校验，显示扫描结果，耗时约 1~2 秒
- "开始批量生成"按钮：仅在扫描完成且有可处理项目时可点击
- 处理过程中可点击"取消"：当前正在渲染的项目会完成，排队中的项目取消
- 处理完成后自动弹出结果摘要，失败项目可一键跳转到"单个生成"Tab 重试

---

## 6. 技术实现

### 6.1 核心改动

```
现有代码改动量极小，核心逻辑零修改。
新增代码集中在批量调度层。
```

| 改动 | 说明 |
|------|------|
| 新增 `batch_runner.py` | 批量调度主逻辑：文件夹扫描、校验、进程管理、报告生成 |
| 新增 `batch_worker.py` | 单个项目的处理 worker：调用现有 Pipeline 函数，捕获异常 |
| 修改 `app.py` | Gradio UI 新增"批量生成"Tab |
| 不修改 | 分析引擎、匹配模块、动效引擎、渲染模块（全部复用） |

### 6.2 batch_worker 伪代码

```python
def process_single_project(project_path, global_settings, progress_queue):
    """处理单个视频项目，供 multiprocessing 调用"""
    try:
        project_name = project_path.name
        progress_queue.put({"project": project_name, "status": "分析中"})

        # 复用现有的 Pipeline 函数
        md_file, audio_file, image_dir = parse_project_folder(project_path)
        
        # Step 1: 图片文件名解析 + Whisper 转写 + 对齐
        edl = analyze(md_file, audio_file, image_dir)
        progress_queue.put({"project": project_name, "status": "渲染中", "progress": 0})

        # Step 2: 动效分配
        edl = assign_animation(edl, style=global_settings["animation_style"])

        # Step 3: 渲染导出（带进度回调）
        output_path = global_settings["output_dir"] / f"{project_name}.mp4"
        render(edl, output_path, 
               resolution=global_settings["resolution"],
               fps=global_settings["fps"],
               progress_callback=lambda p: progress_queue.put(
                   {"project": project_name, "status": "渲染中", "progress": p}
               ))

        progress_queue.put({"project": project_name, "status": "完成"})
        return {"name": project_name, "status": "success", "output": str(output_path)}

    except Exception as e:
        progress_queue.put({"project": project_name, "status": "失败", "error": str(e)})
        return {"name": project_name, "status": "failed", "reason": str(e)}
```

### 6.3 并行调度伪代码

```python
from multiprocessing import Pool, Manager

def batch_generate(input_dir, global_settings):
    # 扫描和校验
    projects = scan_and_validate(input_dir)
    valid_projects = [p for p in projects if p["status"] == "valid"]

    # 创建进度队列
    manager = Manager()
    progress_queue = manager.Queue()

    # 并行处理
    max_workers = global_settings["parallel_count"]
    with Pool(processes=max_workers) as pool:
        results = pool.starmap(process_single_project, [
            (p["path"], global_settings, progress_queue) 
            for p in valid_projects
        ])

    # 生成报告
    report = generate_report(projects, results)
    save_report(report, global_settings["output_dir"] / "batch_report.json")
    return report
```

---

## 7. 开发计划

| 阶段 | 任务 | 验收标准 | 预计工时 |
|------|------|---------|---------|
| Sprint 1 | 文件夹扫描 + 校验 + 串行批量处理 | 输入 3 个项目文件夹，串行输出 3 个 MP4，失败项目不阻塞 | 0.5 天 |
| Sprint 2 | 并行处理 + 进度回传 | 4 并行处理 8 个项目，终端能看到实时进度 | 0.5 天 |
| Sprint 3 | Gradio 批量生成 Tab + 进度面板 + 报告展示 | 完整的 UI 交互流程可用 | 1 天 |
| Sprint 4 | 边界情况处理 + 测试 | 素材缺失、处理失败、中途取消等场景均正确处理 | 0.5 天 |

总计约 2.5 天。核心逻辑（Sprint 1）半天就能跑通，因为是在现有 Pipeline 外面套一层循环。

---

## 8. 风险与对策

| 风险 | 影响 | 对策 |
|------|------|------|
| 多进程内存不足（每个进程 ~3GB） | 系统卡顿或 OOM 崩溃 | 默认并行数 = CPU 核心数 / 2；内存超过 80% 时自动暂停排队项目 |
| Whisper 模型多进程加载重复占用内存 | 4 个进程各加载一份 Whisper 模型 | 方案一：串行执行所有项目的 Whisper 分析，再并行渲染；方案二：使用 faster-whisper 降低单实例内存 |
| 单个项目渲染崩溃导致临时文件残留 | 磁盘空间被占用 | 每个进程在 try/finally 中清理临时文件；批量完成后统一扫描清理 |
| 批量处理中途用户关闭应用 | 部分视频已生成，部分丢失 | 每个视频完成后立即写入输出文件夹；下次启动时可从断点继续（检测已存在的输出文件，跳过） |
| 10 个项目同时写磁盘导致 I/O 瓶颈 | 渲染速度不升反降 | 并行数默认保守值；渲染输出使用 SSD 路径 |

---

## 9. 未来扩展

以下功能不在本期范围内，但架构设计时预留扩展空间：

- **断点续传**：检测输出文件夹中已存在的视频，自动跳过已完成的项目
- **批量预览模式**：不渲染最终视频，只生成每个项目的 EDL 和缩略图预览，用户确认后再批量渲染
- **模板覆盖**：允许特定项目文件夹内放置 `settings.json` 覆盖全局设置（如某个视频需要不同的分辨率）
- **定时批量**：指定时间自动开始批量处理（如凌晨执行，早上查看结果）
- **云端批量**：将批量任务提交到云端 GPU 服务器处理，本地只负责上传和下载
