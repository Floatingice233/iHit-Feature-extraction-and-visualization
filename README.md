# Eye/Head Position Detection Pipeline

使用 MediaPipe FaceMesh 从视频或图片序列中提取鼻尖与双眼瞳孔位置，支持轨迹可视化。

## 目录结构

```
├── positions_detection_improved.py   # 位置提取脚本
├── visualize_track.py                # 轨迹可视化脚本
├── frame_source.py                   # 帧读取抽象层（支持图片文件夹 / .mkv / .avi）
├── archive_scripts/                  # 旧版单功能脚本（已归档）
└── data/
    ├── photos/                       # 图片输入（文件夹名 = 片段名，内含 0.jpg 1.jpg ...）
    ├── vedios/                       # 视频输入（.avi / .mkv）
    └── save/
        ├── features/                 # 提取结果（pkl）
        │   ├── nose_positions.pkl
        │   ├── leye_positions.pkl
        │   └── reye_positions.pkl
        └── visualizations/           # 可视化输出（按时间戳命名）
            └── combined_YYYYMMDD-HHMMSS/
                ├── gif/
                ├── overlay/
                └── strip/
```

## 环境

- Python 3.9+
- 安装依赖：

```bash
pip install -r requirements.txt
```

| 包 | 用途 |
|----|------|
| mediapipe | FaceMesh 人脸网格检测 |
| opencv-python | 视频/图片读取与图像处理 |
| numpy | 数值计算、线性插值 |
| tqdm | 进度条 |
| Pillow | GIF 生成 |

## 使用方式

### 1. 放置数据

- 图片文件夹放入 `data/photos/`，每文件夹含编号 `.jpg` 帧
- 视频文件放入 `data/vedios/`，支持 `.avi` / `.mkv`

### 2. 运行

```bash
conda activate eye_detection20260516

# 位置提取
python positions_detection_improved.py [参数]

# 轨迹可视化
python visualize_track.py [参数]
```

---

## 命令行参数

### `positions_detection_improved.py` — 位置提取

| 参数 | 简写 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--source` | `-s` | `photos` / `videos` / `all` | `videos` | 数据来源，对应 `data/photos/` 或 `data/vedios/` |
| `--file` | `-f` | 字符串 | 无 | 指定**单个片段名称**（不含扩展名），仅处理该片段 |
| `--sample` | `-n` | 整数 | `0` (全部) | 随机抽取 N 个片段处理，不指定 `-f` 时生效 |

示例：

```bash
python positions_detection_improved.py -s videos              # 处理全部视频（默认）
python positions_detection_improved.py -s photos              # 处理全部图片
python positions_detection_improved.py -s all                 # 图片 + 视频都处理
python positions_detection_improved.py -s videos -f 1-1       # 只处理 1-1
python positions_detection_improved.py -s videos -n 5         # 随机抽 5 个视频
```

### `visualize_track.py` — 轨迹可视化

| 参数 | 简写 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--source` | `-s` | `photos` / `videos` / `all` | `videos` | 标识来源，影响输出文件夹名（不影响读取特征） |
| `--file` | `-f` | 字符串 | 无 | 指定**单个片段名称**，仅可视化该片段 |
| `--sample` | `-n` | 整数 | `0` (全部) | 随机抽取 N 个片段可视化 |
| `--mode` | `-m` | `all` / `scc` | `all` | 选取模式 |

#### 选取模式说明

**`all`（默认）**：选取所有可用片段。

**`scc`**：按 SCC 方向分组选取。从片段名中识别 SCC 标签（`LA` / `LL` / `LP` / `RA` / `RL` / `RP`）和质量标签（`negative` / `positive`），每组各取 1 正 1 负，最多 12 个片段。适用于按 `Z_{SCC}_{quality}__g{id}` 格式命名的数据。

示例：

```bash
python visualize_track.py -s videos                     # 全部视频（默认）
python visualize_track.py -s videos -f 1-1              # 只可视化 1-1
python visualize_track.py -s videos -n 3                # 随机抽 3 个
python visualize_track.py -s videos -m scc              # SCC 模式：每类各选 1+1
python visualize_track.py -s photos -m scc -n 6         # 先 SCC 筛选，再随机抽 6 个
```

## 提取方法

MediaPipe FaceMesh 一次检测全脸 478 个网格点，采用**多关键点加权融合**：

| 目标 | 关键点组 | 权重 |
|------|----------|------|
| 鼻尖 | 鼻部 (1,4,19) + 眉部 (70,107,336,296) + 下颌 (152,377,148,176) | 0.5 / 0.25 / 0.25 |
| 左眼 | 虹膜 (468) + 眼角 (33,133) + 眼睑 (159,145) | 0.5 / 0.25 / 0.25 |
| 右眼 | 虹膜 (473) + 眼角 (263,362) + 眼睑 (386,374) | 0.5 / 0.25 / 0.25 |

检测失败帧用线性插值填充。

## 可视化类型

- **overlay**：第一帧底图上叠加全序列轨迹，颜色渐变表示时间
- **gif**：动态展示运动过程，100ms/帧
- **strip**：所有帧横向拼接，每帧绘制累积轨迹

图例：鼻尖 = SCC 方向色，左眼 = 绿色，右眼 = 红色
