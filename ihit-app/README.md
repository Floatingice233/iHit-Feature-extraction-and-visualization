# iHIT 交互三视图（本地应用）

把一段 vHIT 头脉冲视频片段拖进应用，即可在本机看到**可交互的三联视图**：

1. **① 速度（°/s）** —— 头速 vs 在眶内的眼速（各自方向为正），带 95% 不确定度阴影、峰值虚线、扫视高亮
2. **② 位置（°）** —— 3D 头角 vs 眶内眼位，与 ① 共享时间轴
3. **③ 实际轨迹（实景叠加）** —— 当前帧画面上叠加眼区轨迹（蓝→黄 = 先→后）、虹膜/眼角/鼻尖关键点

底部一条**时间进度条**可拖到任意帧：两幅曲线上的时间游标、当前点读数、③ 的画面与关键点同步变化；
也可以在左图上按住拖动、用 ← / → 逐帧步进，或按慢放倍率播放。

> 这是原项目 `2026.5.21 ihit` 的**独立应用副本**（同级目录）。
> 复制了根目录核心脚本 + 几何实现 `lib/` + LocoTrack 模型 `models/locotrack`（45 MB），不含数据 / 结果 / 文献。
> 追踪方法默认 **LocoTrack（与项目验证/诊断图同口径）**，另保留 **MediaPipe（CPU）** 备选。
> **v1.1.0 起 LocoTrack 已支持 macOS**：Apple Silicon 自动优先 MPS、失败回退 CPU，Intel Mac 使用 CPU；
> 桌面版构建、安装包与设备选择见 [`desktop/README.md`](desktop/README.md)。

---

## 启动

**方式一**：双击 `启动应用.bat`

**方式二**：命令行（在任意目录执行均可）

```bat
D:\Projects\conda_envs\eye_detection20260516\python.exe "D:\Documents\Lab Projects\Projects\ihit-app\app.py"
```

- 默认监听 `http://127.0.0.1:8765/`，启动后自动用默认浏览器打开；端口被占则自动往后找。
- 可选参数：`--port 8800`、`--no-browser`。
- 环境沿用项目 conda 环境 `eye_detection20260516`（mediapipe / opencv / numpy / pandas / scipy / Pillow；
  LocoTrack 另需 torch + einops；Windows 该环境已装 torch 2.6.0+cu124，实测 RTX 4060 Laptop 可用，Mac 装 `desktop/requirements-macos-<arch>.txt`）。
- 服务启动后会在后台**预热**：FaceMesh（约 30–40 秒）+ LocoTrack 模型加载；右上角状态从「引擎预热中…」变「引擎就绪」。
  没有可用推理设备（CUDA/MPS/CPU）、缺 torch/einops 或缺少 `models/locotrack` 时，「追踪方法」里的 LocoTrack 会自动置灰并切到 MediaPipe。

## 把它打包发给别人 / 在新电脑上部署

### 1) 在本机生成分发 zip

```bat
D:\Projects\conda_envs\eye_detection20260516\python.exe build_dist.py
```

生成 `dist/ihit-app-<日期>.zip`（约 46 MB：代码 + 网页 + `lib/` + `models/locotrack` 权重；自动排除 `cache/`、`__pycache__`、`*.pyc`，zip 顶层统一为 `ihit-app/`，并会校验必需文件是否齐全）。重新改过代码后再跑一次即可。

### 2) 对方需要什么

- Windows / macOS 均可；Windows 有 NVIDIA 显卡 + CUDA 时最快；Apple Silicon Mac 自动用 MPS（失败回退 CPU），Intel Mac 用 CPU；MediaPipe 始终可用。
- 一份 Python 3.9 环境及依赖（见 `requirements.txt`）。应用启动时会**自检缺包**：缺依赖会直接打印缺了哪个包和安装命令，不会莫名其妙崩。

### 3) 新电脑上的安装步骤（推荐）

```bat
conda create -n ihit-app python=3.9 -y
conda activate ihit-app
pip install -r requirements.txt
:: 有 NVIDIA 显卡、想用 LocoTrack 时再装（约 2–3 GB 下载）：
pip install -r requirements-gpu.txt
```

解压 zip → 双击 `启动应用.bat`。

**首次打开会询问环境**：bat 会先自动探测（`%IHIT_PY%` 环境变量 → 应用目录下 `env\python.exe` / `python\python.exe`）。若没有探测到任何可用环境，窗口会提示输入：

```text
=== First run: choose the Python environment ===
Enter a conda env name (e.g. ihit-app), or the full path to python.exe.
Leave empty to use "python" from PATH (if available).

Env name or python.exe path: ihit-app
```

- 输入 **conda 环境名**（如 `ihit-app`）→ 自动在常见 conda 目录（miniconda3 / anaconda3 / Miniforge3 的 `envs\<名字>`）以及 `conda env list` 的结果里找该环境的 `python.exe`；
- 找不到会提示 `[not found]` 并让你重新输入，此时可直接**粘贴 python.exe 的完整路径**（或环境目录路径）；
- 若本机已存在名为 `ihit-app` 或 `eye_detection20260516` 的环境（或本机原开发环境），会先把候选显示出来：直接回车用它，或改输别的环境名；
- 输入为空且本机 PATH 里有 `python` 时，会用 PATH 里的 `python`。

确认后 bat 把解析到的 `python.exe` 路径写入应用目录的 **`python_path.txt`**，**以后双击不再询问**。想重新选环境：删掉 `python_path.txt` 再双击；若里面记的路径已不存在（换机器/删了环境），会自动重新进入上面的询问流程。也可以不用询问流程：先 `set IHIT_PY=C:\某路径\python.exe` 再双击。

### 4) 可选：整包自带环境（对方完全不用装）

用 conda-pack 把环境塞进应用目录，bat 会优先用 `env\python.exe`：

```bat
conda install -n base conda-pack -y
conda pack -n ihit-app -o env.tar.gz
:: 把 env.tar.gz 解压到 ihit-app\env\ 后，执行一次：
env\Scripts\conda-unpack.exe
```

注意体积：含 torch+CUDA 的完整环境解压后 3–5 GB；只装 `requirements.txt` 的 MediaPipe-only 环境小得多（几百 MB～1 GB），但没有 LocoTrack 加速。

### 注意

- 分发所需：`app.py` / `ihit_engine.py` / `web/` / `lib/` / `models/` + 复制的核心脚本 + `requirements*.txt` + `启动应用.bat` + `build_dist.py` + `README.md`；`cache/`（上传视频、预览帧、特征）和 `python_path.txt`（本机首次启动记下的 Python 路径）是运行时产物，打包时自动排除，不用拷。
- 应用只监听 `127.0.0.1`，不会暴露到局域网/公网；分享的是整个 zip，不是在线链接。
- 若在非 Windows 上用：`python app.py` 同样可跑（bat 只给 Windows 用）。

## 使用

1. 把视频拖进虚线框（或点击选择）。支持 `.mp4` / `.avi` / `.mkv` / `.mov`。
2. **半规管方向**：默认按文件名前缀自动识别（`LL_` / `RL_` / `LA_` / `RA_` / `LP_` / `RP_`）；
   文件名不带前缀时，先在下拉框里手动选方向再投入。
3. **追踪方法**（新增下拉框）：
   - `LocoTrack · GPU`（默认）：FaceMesh 逐帧走一遍拿几何/查询点/预览帧，点位由 LocoTrack 在 256×256 上分块跟踪
     （chunk 96 / overlap 8、查询点接力、`vis>0.5` 判可用）——与 `extract_features.py -m locotrack` 口径一致；
   - `MediaPipe · CPU`：逐帧 FaceMesh 点位直接作为特征（原应用行为，无 GPU 也能用）。
   结果页标题旁的 `[locotrack]` / `[mediapipe]` 标签标明本次用的方法。
4. 等待处理（预热完成后：MediaPipe 约 3–15 秒；LocoTrack 约 10–40 秒，取决于帧数与 GPU；其中双眼稳定视图/3D 校正约 4–10 秒），进度条显示「人脸关键点检测 → LocoTrack 点跟踪 → 计算 3D 头姿与标定 → 生成三视图信号 → 生成双眼稳定视图」。
5. 进入结果页：
   - 顶部：片段名、半规管、方法、增益 / r / 平面 / 头动峰值 / 幅度等摘要（与项目诊断三联图副标题同一套口径与文案）。
   - 左列 ① ② 折线，右侧 ③ 实景叠加 + 图例（头部 / 左眼★ / 右眼 / 双眼平均 / 阴影 / 扫视 / 各眼增益）。
   - 底部时间轴：
     - 拖 **进度条** → 跳到任意帧（显示 `ms` 与 `帧 i / n-1`）；
     - 在 **① / ② 图上按住拖动** → 连续定位时间游标；
     - **▶ 播放**（空格）/ 慢放倍率 0.05×–1×；`←` `→` 逐帧，`Shift+←/→` 十帧，`Home/End` 首尾帧；
     - ③ 面板右上角有两个开关：**轨迹**（轨迹线 + 起终点标记）与 **关键点**（虹膜圈、眼角点、鼻尖十字），
     可单独或同时关闭，两个都关掉即显示干净的原始实景帧；开关状态换帧、换片段后保持。
     （原先放在时间轴里的「显示关键点」已合并到这里）
  - 读数条（HUD）显示当前帧的头速、左/右眼速、头角、左/右眼位，扫视段会亮黄标出。
   - **「④ 双眼稳定视图」**（宽屏位于 ③ 的右侧列，中屏以下堆叠到 ③ 下方；④ 在 ③ 右边、时间轴上方）：病人左眼 / 右眼各一块画布，
     **用每帧 6DoF 头姿 + 标定人脸模型把眼眶平面重投影到正脸**（3D 透视校正 / homography；单应把两眼角钉在画面固定点处），
     yaw / pitch / roll / 远近 / 平移按 3D 几何抵消；剩下的运动才是眼球相对眼眶的运动。
     - **随当前帧同步**：拖进度条、在 ①/② 图上拖动、播放、←/→ 步进，④ 都与 ① ② ③ 显示**同一帧**；
       不再是自动循环播放的 GIF，当前帧停在哪 ④ 就停在哪。
     - 右上角 **「标注」** 开关控制眼角基准点 / 虹膜环显示；「保存当前帧」导出当前帧（含标注）PNG。
     - 图片按原始视频逐帧重算（不经过预览 JPEG 的二次压缩），输出 480×300（Lanczos4 放大 + 亮度轻度 unsharp 锐化，JPEG q95 / 4:4:4），
       眼角距占 300 px（间距 90–390），眼区更聚焦；标注由前端画在画布上，不再烧进图片。
     - 个别帧 solvePnP 失败时该帧退回 2D 相似对齐并在图注标注「N 帧 2D 回退」。
   - **眼动口径切换**（结果标题旁「眼动口径」下拉，仅当 3D 校正度量可用时显示）：
     - `眶内 2D（原口径）`：默认，保持与原项目 orbit 三联图一致（眶内位移 ÷ 2D 眼角距 × arcsin）；
     - `3D 正脸校正`：用 ④ 的 3D 校正后眶内物理坐标（虹膜经单应 H⁻¹ 映射回眼眶平面 mm ÷ R=12.5mm）重算眼位/眼速/扫视/峰值/增益，
       去掉透视缩短与头部转动耦合；切回原口径可即时对照。
6. 刷新页面或把 `?job=<id>` 链接存下来，可回到同一结果（数据在 `cache/<id>/`）；「换一个片段」清空重来。

## 信号口径（与原项目诊断三联图一致）

- 关键点（两种方法共用同一趟 FaceMesh 关键点编号与检测参数：`GEOM_LANDMARKS ∪ CORNER_IDS`）：
  - **LocoTrack（默认）**：查询帧取前 30 帧中首个「双虹膜 + 鼻尖（+眼角）」齐全的帧（与 `_pick_query_all` 一致），
    对 256×256 小图序列按 `chunk=96 / overlap=8` 分块跟踪、块间以最后保留帧的预测接力；`ok = 有限 且 vis>0.5`；
     坐标换回原帧尺度（`scale=[W/256, H/256]`）。与 `extract_features.method_locotrack` 同口径，设备内存 OOM 时自动退到 48/4。
  - **MediaPipe**：逐帧 FaceMesh 点位，虹膜缺失时用同侧眼睑兜底（同 `method_mediapipe`）。
  - 几何（3D 头姿、标定、眼在眶内转角）两种方法都由**同一趟 FaceMesh 关键点**算，与 locotrack 方法的原实现一致。
- 头角：`geometry_features.compute_head_pose`（18 点 + 标定人脸模型 `lib/face-model-calibrated.json` 的 solvePnP 欧拉角）；
  水平轴带 Euler/lever 交叉校验（跨度比越界时改用杠杆臂估计）。
- 眼在眶内（默认 `orbit` / 眶内 2D）：`orbit_eye_deg`（虹膜 − 眼角中点 → 2D 归一化位移 `arcsin` 换算），平面校正默认关闭
  （`PLANE_CALIBRATION_ENABLED=False`，标题沿用原图「眶内位移口径 + 平面校正」文案，实际系数 ×1.00）。
  它只抵消画面内的平移/侧倾/缩放，**不含离面转头（yaw/pitch）的透视校正**，会混入视差/透视项——这是该原口径固有局限。
- 眼在眶内（备选 `rect3d` / 3D 正脸校正口径）：把每帧虹膜按 6DoF 头姿校正后的眼眶平面坐标（mm）换算为角度
  `θ=arcsin(offset_mm/R_EYE_MM)`；与 `orbit` 共用同一套平滑/扫视/峰值/增益/双眼平均逻辑，仅替换每帧眼位角序列。
  `signals.json` 同时保存 `eye_modes.orbit` 与 `eye_modes.rect3d`（各自 summary/series），前端下拉即时切换对照。
  注意：该口径仍依赖单目 solvePnP 头姿、标定模型与 2D 虹膜检测，且改变增益/峰值的绝对数值（与原 orbit 验证值不再相同）。
- 增益：主判读眼眼幅 / 头幅，`r` 为两者相关系数；副标题的提示文案（初始偏左/右、姿态跳变、RMSE、杠杆臂）逐条对应原逻辑。
- 扫视：眼速 > 2×头速 且高于噪声底（`max(30, 3×白噪声底)`）连续 16–200 ms，左右眼独立（`DIAG_SACCADE=1`）；
  该判据为启发式、未经设备逐 trial 标注验证（`data/base` 仅有每病人×半规管的汇总读数，见验证记录）。
- 峰值：局部极大；速度域定帧、位置面板沿用同一帧；头速最低点画贯穿竖线。
- 平滑：画图用 `_show_smooth`（med9 + SG27），不确定度 `_unc_sigma`（±1.96σ）；**不改变任何统计量**。
- 双眼稳定视图（`ihit_eye_view.py`）：每帧取一眼的内/外眼角与标定模型 3D 眼角点，用 6DoF 头姿
  `(R,t)`（`compute_head_pose(return_rt=True)`，18 点 solvePnP、标定人脸模型）构造眼眶平面局部坐标
  （u 沿眼角连线指向人脸右侧、v 近似向下、原点=眼角中点），按使两眼角在 480×300 patch 中相距 300 px、等高
  （左眼外/内为 `(390,150)/(90,150)`，右眼为 `(90,150)/(390,150)`）的固定物理尺度，把平面投影回原图得到
  **透视单应 H（patch px → image px）**；再从**原始视频**解码取帧，用 `warpPerspective`（Lanczos4、`WARP_INVERSE_MAP`）、
  仅对亮度做轻度 unsharp mask 后存 `eyes/<l|r>/<frame>.jpg`。
  - 每帧虹膜像素经 `H⁻¹` 映射回眼眶平面，得到 patch 坐标（前端画环）与物理位移 mm（写 `eyes/metric3d.json` 的
    `deg_x`（向右为正）/ `deg_y`（向上为正），供 `rect3d` 眼动口径使用）。
  - **真正抵消** yaw / pitch / roll / 远近 / 平移（3D 平面单应，而非 2D 相似变换）；无头姿输入或 solvePnP 失败帧
    回退旧 2D 相似变换并计入 `fallback`。缺测帧缺测。
  - **残余误差/局限**：眼眶被近似为刚性平面；角膜前突/眼睑遮挡、标定模型与个体解剖差异、solvePnP 的 2–3 px 级误差
    仍会留下残余（尤其周边/极端转头）。3D 校正口径依赖这些误差，绝对值与原 orbit 口径不同，应作为对照口径而非
    自动替代原已验证结果。

- 说明：与 `make_diagnostic` 的 `orbit` 口径逐项对齐验证（`LL_positive_p13_11`：gain 0.5627 vs 0.562727、
  r 0.2385 vs 0.238510、头峰 192.31 vs 192.314、头幅 20.26 vs 20.2604、眼幅 11.401 vs 11.40108），差异仅为 JSON 四舍五入。
  唯一额外派生量是 `summary.eye_snr`（orbit 模式下原函数不计算，不影响界面；界面未展示）。

## 目录结构

```
ihit-app/
├── app.py                  # 服务入口（标准库 ThreadingHTTPServer，只依赖核心脚本）
├── ihit_engine.py          # 单片段引擎：视频→关键点→几何 CSV→三视图信号 JSON
├── ihit_eye_view.py        # 双眼稳定视图：6DoF 头姿 3D 正脸透视校正 + 3D 校正眼位角（eyes/）
├── build_dist.py           # 打分发 zip：dist/ihit-app-<日期>.zip（排除 cache/__pycache__）
├── 启动应用.bat             # 双击启动（按序找 Python + 自动开浏览器）
├── requirements.txt        # 运行依赖（MediaPipe/OpenCV/numpy/pandas/scipy/Pillow，已按验证环境锁版本）
├── requirements-gpu.txt    # 可选：LocoTrack 的 GPU 依赖（torch cu124 + einops）
├── dist/                   # 打包产物目录（build_dist.py 生成，运行时自动排除）
├── web/                    # 前端（原生 HTML/CSS/JS + Canvas，无外部依赖）
│   ├── index.html
│   ├── style.css
│   └── app.js
├── models/locotrack/       # LocoTrack 权重 + 源码（原项目 models/locotrack 副本，45 MB）
│   ├── ckpt/locotrack_base.ckpt
│   └── locotrack_pytorch/…
├── lib/                    # 几何实现（原 works/paper2-feature-viz/code 的 3 个模块 + 标定人脸模型）
│   ├── head_pose_3d.py
│   ├── nose_features.py
│   ├── pixel_to_angle.py
│   └── face-model-calibrated.json
├── extract_features.py     # ┐
├── visualize_features.py   # │
├── geometry_features.py    # │ 原项目根目录核心脚本的副本（口径与函数原样复用）
├── landmark_features.py    # │
├── frame_source.py         # │
├── run_package.py          # │
├── vor_standalone.py       # │
├── positions_detection_improved.py
├── export_pupil_trajectory.py
│                          # ↑ 以上 9 个为原项目根目录核心脚本副本；
│                          #   旧 requirements 已被应用专用 requirements.txt 取代
└── cache/                  # 运行时生成（可整目录删除）
    └── <job_id>/
        ├── input/<原文件名>          上传的视频
        ├── frames/00000.jpg …        逐帧预览（面板③ 用，JPEG q88 原分辨率）
        ├── results/features/videos/<method>/    与原管线同构的特征 / 几何 CSV（method = locotrack 或 mediapipe）
        ├── signals.json              三视图全部数组 + 摘要（含 eyes 元信息：尺寸、基准点坐标、每帧虹膜坐标）
        ├── eyes/l/00000.jpg …        病人左眼逐帧稳定图（3D 正脸透视校正，480×300 JPEG q95）
        ├── eyes/r/00000.jpg …        病人右眼逐帧稳定图（3D 正脸透视校正，480×300 JPEG q95）
        ├── eyes/metric3d.json        3D 校正眼位角（deg_x/deg_y），供 rect3d 眼动口径对照
        └── job.json                  任务状态（服务重启后可恢复已完成结果）
```

## HTTP 接口（本机）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` `/static/*` | 前端页面与静态资源 |
| GET | `/api/engine` | 引擎预热状态 `{engine_ready, engine_warming, methods:{locotrack, mediapipe}}` |
| POST | `/api/analyze?name=<文件名>&canal=auto\|LL\|RL\|LA\|RA\|LP\|RP&method=locotrack\|mediapipe` | body 为视频二进制；`method` 缺省为 `locotrack`，返回 `{job_id, clip, canal, method}` |
| GET | `/api/job/<id>` | 任务状态 / 进度 `{status, stage, frac, detail, error, …}` |
| GET | `/api/job/<id>/result` | 三视图信号 JSON（完成后） |
| GET | `/api/job/<id>/frame/<i>.jpg` | 第 i 帧预览 JPEG |
| GET | `/api/job/<id>/eye/<l\|r>/<i>.jpg` | 第 i 帧病人左/右眼稳定图（眼角对齐；缺测帧 404） |

## 已知限制 / 注意

- **串行处理**：任务队列一次只跑一个片段；连续投入会显示「排队中」。
- **首次较慢**：FaceMesh/TensorFlow 导入约 30–40 秒（每进程一次）+ LocoTrack 模型加载；之前只是预热一次。
- **LocoTrack 设备**：v1.1.0 起支持 CUDA / MPS / CPU（`IHIT_LT_DEVICE=auto|cuda|mps|cpu`）。Windows 有 NVIDIA 显卡时走 CUDA（本机显存峰值约 2.5 GB，chunk 96，内存不足自动退 48/4）；Apple Silicon 自动先试 MPS，前向自检失败自动回退 CPU；Intel Mac 使用 CPU。没有 torch/einops 或权重时才会置灰，仍可手动选 `MediaPipe · CPU`。
- **耗时参考**（RTX 4060 Laptop，预热后）：`LA_negative_p16_1.avi`（79 帧）LocoTrack 全流程约 14 s；`LL_positive_p13_11.mp4`（172 帧）
  首次含 CUDA 冷启动约 24 s 跟踪（后续应更快）。MediaPipe 方法同片段约 2–5 s。
- **可选方法**：`locotrack`（默认）与 `mediapipe`；原项目的 `cotracker_online/offline` 未纳入。
- **特征 CSV 为每片段重写**：写在任务目录的 `results/features/videos/<method>/`，不会写回原项目。
- **缓存占用**：每个片段预览帧约 60–100 KB/帧（百帧级约 10 MB）；`cache/` 可随时删除（已运行的页面刷新后需重新分析）。
- **诊断仅呈现、不补充验证**：扫视检测在原项目即缺乏设备标注验证，增益排序弱等局限原样继承；本应用只把诊断三联图做成可交互形态，不改动口径与数值。
- **非临床诊断用途**：界面摘要中的数值与提示仅按项目现有口径展示，不构成医疗器械结论。
- 若用 `?job=` 重新打开历史结果：仅当对应 `cache/<id>/` 目录还在时有效。

## 排版与响应式（2026-12-18 优化）

- 画布直接按 **CSS 像素**坐标绘制（`dpr` 仅用于高分屏加密），刻度 11.5px / 标题 13px / 轴名 12px 在任意宽度下保持同样字号，
  不再随画布宽度被缩小；折线面板高度按宽度自适应（232–336px），③ 保持原图 980:760 高宽比。
- 断点：≥1081px **三列**（左 ① ② / 中 ③ / 右 ④ 两只眼上下排列，内容区最大宽 1460px），
  1440×900 下三列与时间轴完整可见（三列底部齐平、时间轴底恰好 900）；≤1080px 上下堆叠且内容列宽上限 820px 居中
  （① ② → ③ → ④ 两眼底左右并排 → 时间轴）；≤640px ④ 两眼底改单列；
  ≤640px 顶栏隐藏副标题单行显示、图例改单列、时间轴控件与读数换行；标题过长时自动缩字号，窄画布用短标题。
- 图例/按钮/读数均 `white-space: nowrap` 防挤压换行；焦点态有可见描边。

## 验证记录（2026-12-18）

- 引擎 vs 原项目 `make_diagnostic`（同一批 mediapipe 特征，clip `LL_positive_p13_11`）：gain / r / 头峰 / 头幅 / 三眼幅 / 双眼平均增益 / yaw 初始 / 姿态跳变 逐项一致（舍入误差级）。
- 端到端（真实浏览器 + CDP）：
  - 上传 mp4（`.mp4`, 172 帧）：首次（含模型预热）28.0 s 完成；结果 JSON 43.7 KB。
  - 上传 avi（`LA_negative_p16_1.avi`, 79 帧）：5.1 s 完成；方向自动识别为左前半规管；刷新后按 URL 恢复结果页。
  - 交互：默认定位头速峰值帧；进度条跳帧与时间读数同步；播放/暂停；← → 与 Shift+←；图上拖动到 ≈700 ms 定位帧 133；关键点开关；「换一个片段」清空回上传页；无 JS 异常。
  - 排版复查（1440 / 1280 / 1100 / 1024 / 768 / 390 宽 + 首页）：无横向溢出；桌面 1440 两列底部基本齐平（折线列底 805，右列图例底 803）；
    1024 宽堆叠后页高 2257→1929px；390 宽顶栏 53px 单行、画布刻度可读；上述交互回归在改版后全部复测通过。
- 改用 LocoTrack（2026-12-18 下午）：
  - **跟踪点位与原项目 locotrack 特征逐点一致**：`LL_positive_p13_11` 的 `head/left_eye/right_eye/eye_corners` 四张表与原项目
    `results/features/videos/locotrack/*.csv` 对比，x/y 最大差 **0.0**、`ok` 掩码完全相同（7 个跟踪点：双虹膜 + 鼻尖 + 4 眼角）。
  - 与旧 `all_summary.csv` 的差异仅在头姿几何来源：旧 locotrack 存储的几何是手工模型（RMSE 25.3px → 欧拉角崩 → lever 20.94°），
    本次按当前代码默认的标定人脸模型重算（RMSE 2.84px → Euler 20.26°），故 gain/r 为 0.4783/0.7124（旧 0.4628/0.7470）；
    眼幅 9.691、右眼幅 4.240、眼峰 66.40 均与旧值完全一致。
  - UI 端到端（默认 LocoTrack）：`LA_negative_p16_1.avi`（79 帧）14.0 s 完成，标签 `[locotrack]`，增益 0.74 / r=0.99；
    同片段 MediaPipe 结果 0.23 / r=−0.32（2.4 s）——两法都可用、可切换；无 JS 异常。
  - ③ 面板开关（轨迹 / 关键点）：两开关全关时 ③ 画布与「独立裁剪绘制的当前帧」逐像素一致（哈希 `676396958/1199216` 相同）；
    单独关任一项画面变化、重开恢复原画面；390 宽时标题栏自动换行不溢出。
  - 双眼稳定视图（原为循环动图，2026-12-18 改为随进度条同步的逐帧画布）：
    - 对齐矩阵单测：眼角 (250.3,340.6)/(289.1,346.2) 与 (422.5,340.8)/(358.1,341.1)，映射后为 (120,150)/(360,150)（左眼镜像），`Δu=±240、Δv=0`。
    - `LL_positive_p13_11.mp4`（172 帧，locotrack）：左眼 3.26 MB / 右眼 3.12 MB（480×300 q95），172/172 帧有效；
      全流程（含预热）49.7 s，其中稳定视图阶段约 6 s；旧 GIF 已不再生成，旧路由返回 404。
    - 页面（CDP 实测）：默认帧 39；进度条跳到帧 120（631.6 ms）后 ④ 两张画布像素校验和随之变化；
      「标注」开关关→画面变化、再开→校验和精确恢复；播放 0.7 s 后帧号推进到 133；`canvas.toBlob` 输出 `image/png`；
      1440 / 1024 / 390 宽均无横向溢出（390 宽自动单列，画布 317×198）。
  - ④ 移到 ③ 右侧列（2026-12-18 晚）：
    - 宽屏三列：1440 宽下 plots 468 / ③ 517 / ④ 351，三列高 514 / 559 / 552，时间轴顶 733、底 900（等于视口高，拖动进度条时四块视图同屏）；
      1280 / 1100 宽保持三列（无横向溢出），1024 / 768 堆叠且 ④ 两眼底并排 390×244，390 宽单列 325×203；
      首页 1440 宽无变化、无溢出。
    - 三列下回归：④ 左缘 1046 ≥ ③ 右缘 1030；滑块到帧 120 时两眼底校验和变化；标注开关改变/恢复；播放 0.65 s 到帧 132；PNG 导出正常。
  - 3D 正脸透视校正 + 3D 眼动口径（2026-12-18 深夜）：
    - 单应矩阵单测：模型 3D 眼角在 yaw/pitch/roll = (0,0,0)/(25,−15,8)/(−30,12,−10) 三组头姿下，经 H 投影后与
      `K·(R·X+t)` 的重投影误差 ≤1.2e-13 px。
    - `LL_positive_p13_11.mp4`（172 帧，locotrack）：左右眼 `3d-homography` 172/172、`fallback=0`；
      眼角固定 (390,150)/(90,150)；左/右 3.23 / 3.08 MB；`eyes/metric3d.json` 有效 172/172。
      同一片段两口径：orbit gain 0.4783 / r 0.7124 / 眼幅 9.691° / 眼速峰 66.4°/s；
      rect3d gain 0.3752 / r 0.7088 / 眼幅 7.601° / 眼速峰 55.2°/s（波形相关 0.81，幅度差约 22%）。
    - `LA_negative_p16_1.avi`（79 帧，mediapipe）：左右眼 3D 校正 79/79、fallback 0；orbit gain 0.23 / r −0.32，
      rect3d gain 0.71 / r −0.88——两口径差异明显，说明透视/头动耦合对低幅片段影响大，应并列对照而非直接替代。
    - 页面（CDP）：标题旁出现「眼动口径」下拉；切到 3D 后副标题变为「3D 正脸校正口径」、图例增益/峰值更新、①②画布校验和变化，
      切回 orbit 校验和精确恢复；帧 39→滑块 120 时 ④ 画布同步变化；390 宽下拉换行不溢出（scrollWidth=clientWidth=375）；
      1440×900 时时间轴底仍为 900px。
  - 踩坑记录（同前）：旧 `app.py` 进程占 8765 端口时新服务会漂到 8766；测试前先查端口。

## ⑤ 新方案 · 跟踪质检面板（2026-12-27 加）

来源：2026-12-27 的 **FB 闸门 + MediaPipe 逐帧仲裁** 诊断（主项目 `works/temp/_exp_fb_gate*.py`、`_exp_fb_check.py`）。
不改原口径，只加一栏：

- **入口**：结果页标题栏 `⑤ 质检（新方案）` 复选框；勾选后显示独立一栏（在 viz-grid 与时间轴之间）。
- **后端**（`ihit_engine.py`）：
  - `process_clip` 在 LocoTrack 正向跟踪后，再跑一趟**倒序帧**的反向跟踪
    （`_run_locotrack_small(small[::-1], pred[-1], t_query=0)`，约 +1 倍跟踪耗时）；
  - `_quality_diag(det, pred, pred_b, vis, keep)` 产出：
    - `series.fb_l / fb_r` = `||正向 − 反向||`（px，逐帧）；`series.d_l / d_r` = `||正向 − MediaPipe 逐帧||`（px）；
    - `eyes[l|r]`：`fb_med / frac5 / d_med / frac20 / maxdx / n_ok`；
    - `verdict`：`frac20 > 0.1 → 正向错`；`> 0 → 中间态`；否则 `正常`。
  - `result["quality"]` 随 `signals.json` 下发；MediaPipe 方法不产出（`quality` 缺席，开关自动隐藏）。
- **前端**：`web/index.html` 加开关 + `#quality-panel`（`#plot-q` 画布 + 徽章），`web/app.js` 的 `setupQuality / drawQualityPlot`，
  `web/style.css` 的 `.quality-panel` 等样式。
- **校验（2026-12-27）**：`LA_negative_p14_61` 走 `process_clip` → `verdict=正向错, frac20=0.711, 右眼 d_med=136.6 px, maxdx=29.8`，
  与离线诊断 `_fb_check.json` 一致；`node --check web/app.js` 通过；服务首页 / `static/app.js` 均 200。

### 2026-12-27 追加：锚定重定位（修复漂移）

- `_run_locotrack_small(..., anchors=None, stats=None)`：每块算 `||轨迹 − MediaPipe 逐帧锚||`（只看虹膜两点），
  某帧 > `EF.LT_ANCHOR_PX`（20 px）→ 用锚的位置重置查询、从该帧重跑（≤ `EF.LT_ANCHOR_MAX`=20 次）。
- `process_clip` 用 `det[lm]` 生成 anchors 传前向；`quality["anchors"]` = 重锚次数；面板徽章「已重锚定 N 次」。
- 验证：15 个「正向错」frac20 全 →0；p14_47 d_med 105.5→1.1、maxdx 32.5→6.9。

### 2026-12-28 追加：片段库入口 + 双眼稳定视图双环标注

- **片段库**：把视频片段预先放进文件夹 → 页面 ① 的「片段库」卡片输入目录（默认 `ihit-app/clips/`，留空即用它），点「读取片段」列出全部视频（含子目录；可填任意本机绝对路径）→ 点一个条目直接开始分析并打开结果。
  - 后端：`GET /api/clips?dir=` 递归列片段；`POST /api/analyze_local?dir=&name=&canal=&method=` 直接按本地路径建任务（`job["input"]` 指向源文件，不复制）。
  - 前端：`loadLibrary() / startLocalClip()`，上次目录记在 `localStorage['ihit_lib_dir']`。
- **双眼稳定视图双环**：`drawEyeMarks(..., img)` 除原有大圆（追踪点提示环 = ROI，半径 `ring_r`=52.5px）外，新增
  **黄色虚线圈** = 环内暗区二次定位：ROI 内灰度 `p50 − 0.45·(p50−p5)` 阈值 → 含中心的暗块 → 等效圆（圆心=暗块重心、半径=√(面积/π)）。
  标注开关（`标注` 复选框）同时控制两环。实测 6 个缓存片段 12 只眼：暗区等效半径 21.7–27.0 px；暗块重心比追踪点偏 6–26 px（眼睑遮挡/光照所致）。
  （2026-12-29 更新：逐帧独立版在低对比帧会把圆塌成碎片小圆，已改为 Otsu + 前后帧 Viterbi 的整段轨道，详见下方 12-29 条目。）

### 2026-12-28 追加：① 头动结束竖线判据修正

旧实现取 `nanargmin(vh_curve)`（头速最低点），会被脉冲前的基线漂移带走（389 段中 45 段线落在头动之前，如 p1_7）。
改为 `VF.head_motion_end_idx`：从 |vh| 峰值向后、首次 |vh| < max(10%峰值, 30°/s) 且持续 ≥15 ms；
前端 `headEndIdx()` 直接从 `vh_curve` 现算，旧缓存同样生效。图例加了“头动结束”条目。

### 2026-12-28 追加：左侧片段库（搜索 / ★标记）+ ④ 追踪点显示平滑

- **布局**：`main` 改两栏 `app-shell`：左 `sidebar`（片段库侧栏，sticky、独立滚动）+ 右 `workspace`（上传 / 处理中 / 结果 三个 view 原样保留）。
- **片段库侧栏**：路径输入 + 读取；搜索框（按相对路径子串，实时过滤，带清空按钮）；筛选 chips：全部 / ★ 已标记 / 未标记；按目录分组的列表
  （目录名作为分组头，文件名 + 方向·大小）；每条左侧 ★ 按钮，点击调用 `POST /api/mark?path=&star=1|0`，标记存在 `cache/library_marks.json`；
  当前打开的片段高亮。`GET /api/clips` 的每条现在带绝对路径 `path` 与 `marks` 字段。
- **④ 追踪点显示平滑**：④ 右上新增「平滑」开关（默认开）。`buildSmoothIris(iris, fps)` 按 ~20 ms 窗口（`win≈0.02·fps`，奇数）做「中值+均值」，
  仅作用于 ④ 的标记点绘制（不改任何数值指标；关闭即回到原始点）。起因：p2_56（640×480，眼角距仅 54–70 px，视图放大 4.3–5.6×，480 fps）
  眼基本不动时 ④ 点抖动 ~1 px/帧；帧间位移中位 1.10 px → 平滑后约 0.23 px。

### 2026-12-28 追加：片段库默认目录 + 病号/方向筛选

- **默认片段库目录**：`CLIPS_DIR` 依次取 `IHIT_CLIPS_DIR` env → `ihit-app/data/videos` → `../2026.5.21 ihit/data/videos` → `ihit-app/clips`（存在即用）；现在是主项目 `data/videos`（1107 个片段）。
- **`/api/clips`** 每条新增 `patient`（文件名 `_p(\d+)_`，否则取首层目录数字）。
- **前端侧栏** 新增两个下拉：`lib-patient`（全部病号 / 01号(82) / …）与 `lib-canal`（全部方向 / LL(261) / …），
  与搜索、★ 筛选、分组列表叠加过滤；选项带数量，切换目录时自动重算。

### 2026-12-28 追加：片段库性能优化

1107 个片段时侧栏卡顿的原因：每次输入/筛选/点★都会全量重建 1107 条 DOM（每条 4 个元素 + 2 个监听器），
且逐条 append 到 live DOM。已改为：字符串拼接 + 一次 innerHTML；分段渲染（每次 120 条，滚动到底部自动追加）；
事件委托（#lib-list 单监听）；搜索防抖 120ms；点★只改该按钮（不重列，除非处于★筛选）。

验证：`--dump-dom` 确认首屏只渲染 120 条 `.sb-item`、`#sb-more`提示「已显示 120 / 1107 · 继续向下滚动加载」。

### 2026-12-28 追加：④ 双眼稳定视图对齐修正 + 虹膜种子点吸附

起因：`RP_negative_p17_7` 第 38 帧 ④ 面板中病人左眼追踪环不在瞳孔上、眼球被裁出 patch 右缘。
两处修正：

1. **`ihit_eye_view.anchor_to_observed_corners`**：3D 正脸单应的对齐基准从「模型投影眼角」改为
   「逐帧追踪到的观测眼角」（`H' = Hm ∘ S`，S 为 patch 平面内相似变换；护栏：尺度 0.5–2.0、转角 ≤30°）。
   该片段模型投影左眼眼宽 47.3 px vs 观测 60.5 px（外眼角差 20.5 px）→ 旧 patch 里眼球右偏 ~120 px、外眼角被裁到 480 之外。
2. **`extract_features._snap_iris_query`**：查询帧把 MediaPipe 虹膜点（468/473）吸附到眼框内最暗连通块（瞳孔）质心
   （仅当偏 ≥10% 眼宽且护栏通过）；锚点（anchors）与 `_quality_diag` 的 MP 参照同步加同一 Δ。
   p17_7 左眼 MediaPipe 虹膜点停在眼角中点（0.53），瞳孔在 0.88 → 追踪点整段偏 12–14 px；吸附后剩 3–6 px（右眼 4→0.2–1.4）。
   `quality["seed_snap"]` 记录吸附点数；进度文案显示「种子吸附 N 点」。
3. 缓存作业 `a18f9414cf`（p17_7）已原地重算（verdict 正常，seed_snap 2，gain 0.3335，r −0.9008）。
   其他旧缓存作业仍是旧结果，需重开或重跑。

### 2026-12-28 追加：右上角按钮文案

结果页右上角 `#btn-reset` 文案「换一个片段」→「**从外部导入片段**」（行为不变：回上传页 / 可拖入或选择本机视频）。

### 2026-12-28 追加：④ 双眼稳定视图「增强」开关（CLAHE 显示增强）

- ④ 右上 toggles 新增 `增强` 复选框（`#chk-eye-enh`，默认关）；勾选后眼图以 `?enh=1` 请求，
  后端 `GET /api/job/<id>/eye/<side>/<i>.jpg?enh=1` 用 `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))` 处理并缓存到
  `cache/<job>/eyes_enh/<side>/<i:05d>.jpg`（原图不改）。
- **仅显示层**：不改任何数值/跟踪/质检；切换时会清空 ④ 的眼图缓存重新加载。
- 说明：CLAHE 只做显示增强（A/B 已证对识别无收益，见 `方法选型-跟踪与三维提取.md` §12.7）。

### 2026-12-28 追加：⑥ 3D 眼球模型面板（随进度条同步）+ 双眼共轭性低可信闸门

**⑥ 3D 眼球模型**（`#eye3d-panel`，插在 `.timeline` 之前，两张 canvas `#eye3d-l` / `#eye3d-r`）：
- 球体（径向渐变）+ 经纬网（按测试轴 `summary.axis`：yaw 画竖经线、pitch 画横纬线），瞳孔/虹膜按
  `S.series.eye[side].pos[S.frame]`（与 ② 同一条眼位曲线，随「眼动口径」切换）绕测试轴转动：
  `off = sin(a) · R`，瞳孔用 `ctx.ellipse(cos(a))` 压缩出球面透视；0° 处画红色参考十字。
- 轴名/帧号在 `#eye3d-axis`，每眼数值在 `#eye3d-val-l/r`（如「垂直 +1.4°」）；`setFrame` 与窗口 resize 时重绘。
- 仅显示层：不改数值/跟踪/质检。主项目 `_plot_vog3d.py` 里那张 3D 效果图（§12.9）是 3DeepVOG 输出，两者独立。

**双眼共轭性闸门（后端 `summary.low_conf`）**——起因：`RP_negative_p17_7` 左/右眼曲线方向相反（数据不生理）：
- `ihit_engine.build_signals` 新增：`lr_corr`（两眼眼位 pos 相关）、`eye_r_l/eye_r_r`（各眼与头动相关，
  已按 `flip = -sign·psign` 归一到「正常为正」）、`rev_eyes`（`eye_r < CONJ_REV_R=-0.5` 的眼）、
  `low_conf = (lr_corr < CONJ_LR_MIN=0) or rev_eyes`、`low_conf_txt`；主用眼★也在 `rev_eyes` 时追加「增益数值不可直接采用」。
  `quality` 同步带 `lr_corr/low_conf/rev_eyes`。
- 前端 `lowConfInfo(summary, series)`（旧缓存无字段时回退前端算 `r_lr`）：
  - 副标题：追加红色警示「⚠ 双眼眼位反向（r_lr=-0.76，右眼 r=-0.90）→ 必有一眼参考系/跟踪不可靠…」；
  - ①② 图例：反向眼标签加 `⚠`（后端 `legend` 已带）；
  - ⑤ 质检：`q-badges` 增「双眼一致性 r_lr = −0.76（右眼反向）⚠低可信」；
  - ⑥ 3D：反向眼 `globalAlpha=0.36` 淡化 + 角标「· ⚠低可信」变红，`.eye3d-note` 后追加红字说明（`#eye3d-warn`）。
- p17_7 重算（job `7d513f33f9`）：`lr_corr=-0.759`、`r_l=+0.847`、`r_r=-0.901`、`rev_eyes=['r']`、`low_conf=True`、`gain=0.33`。
  截图 `works/temp/_app_eye3d_shot3.png` 确认：副标题红色警示、图例 `⚠病人右眼★`、右眼 3D 球淡化 + 红字说明。

### 2026-12-28 追加：追踪前预处理（灰度增强 / 锐化真正喂给识别+跟踪，不是显示开关）

需求：④ 的「增强」只是显示；用户要的是把处理后（CLAHE 灰度增强 / 锐化）的帧**先送进 MediaPipe 识别 + LocoTrack 跟踪**再看效果。

- **`extract_features.py`**（两项目同一份）：新增 `PREPROC_MODES = ("none","clahe","sharp","clahe_sharp")`、
  `preproc_frame(frame, kind, state)` / `preproc_frames(frames, kind)`（灰度 CLAHE(2.0, 8×8)；反锐化掩膜 σ=1.2、0.8×）；
  CLI `--preproc` 对 `mediapipe / cotracker / locotrack` 三种方法都生效（读帧、截断 `--cap` 之后立刻处理）。
- **`ihit_engine.py`**：`_detect_and_dump(..., preproc=)` 读帧后立刻处理 → 之后的预览图 JPEG、LocoTrack 256×256 小图、
  FaceMesh 关键点/几何、种子吸附、双眼稳定视图**全部使用处理后的帧**（整条链路同口径）；
  `process_clip(..., preproc=)` 校验并写 `summary.preproc` / `result.preproc`。
- **`app.py`**：`/api/analyze`、`/api/analyze_local` 新增 `preproc=` 参数（非法值 400）；`job` 存 `preproc`、`_public` 返回。
- **前端**：上传页「追踪方法」旁新增下拉 `#preproc-select`（无（原帧，默认）/ 灰度增强 CLAHE(2.0) / 锐化（反锐化掩膜）/ CLAHE+锐化），
  两处分析请求都带 `&preproc=`；结果页标题标签显示 `[locotrack · 预处理:clahe_sharp]`。
- **A/B 结论（详见主项目笔记 §12.12）**：对 14 眼（7 个有 3DeepVOG 参照的片段），与 3DeepVOG 瞳孔中心偏差的配对比较：
  CLAHE 改善 4 / 变差 8 眼；锐化 6 / 5；CLAHE+锐化 6 / 7；帧间抖动变化 ≈0（±0.01 px）。
  轨迹差 = 整体平移 0.4–4 px + 去均值残差 RMS 多为 0.2–0.9 px → 预处理主要改变种子点/MP 角点，**不是**跟踪能力变好。
  在追踪器 256 输入层做 CLAHE/锐化/线性拉伸也几乎无变化（位移 0.12–0.86 px，dVOG 未改善）。
  另注意：预处理后的帧会让 MediaPipe 头姿也变化（p17_7 clahe_sharp：头动峰 293→249°/s、增益 0.33→0.41、r_lr −0.76→−0.06）。
- **默认必须保持 `none`**；该选项只用于 A/B。验证任务 `bde1557e48`（p17_7 + clahe_sharp）；截图
  `works/temp/_app_preproc_home.png`（下拉）、`_app_preproc_result.png`（标签 + ④ 处理后的眼图 + 低可信警示）。

### 2026-12-28 追加：追踪坐标零相位平滑（屏蔽「瞳孔不动但追踪点帧间浮动」，默认开 `sg7_3`）

- 现象/需求：瞳孔已静止时，虹膜/眼角跟踪点仍因帧间画质差异浮动（帧间中位 0.2–0.4 px，眼位噪声 σ≈0.21°）；
  求导后进速度/幅度/增益；④ 稳定视图里圈点与裁剪锚点也跟着帧间抖。
- 方案（`visualize_features.py`，两项目同步）：
  - `TRACK_SMOOTH_DEFAULT="sg7_3"` + `track_smooth_kind()` / `smooth_track_1d()` / `smooth_track_xy()`：
    对追踪坐标（虹膜 x/y、眼角 x/y）做**零相位 Savitzky-Golay**（窗 7 帧≈37 ms@190fps、3 阶；NaN 原位保留不造数）。
  - `track_trajectory(..., smooth=None)` / `orbit_eye_deg(..., smooth=None)`：默认按 env 平滑，`smooth="off"` 取未平滑轨迹。
  - `ihit_eye_view._side_spec`：稳定视图的观测眼角/虹膜坐标同套平滑 → 裁剪锚点 & ④ 圈点（`meta.iris`）不再帧间浮动。
  - `ihit_engine.build_signals`：② 眼位/眼速/幅度/gain/r/lr_corr 走平滑轨迹；③ 叠加层坐标 `_spts` 同套平滑；
    **扫视检测的 `raw_orb` 仍用未平滑轨迹**（`orbit_eye_deg(..., smooth="off")`），否则噪声底变低会让 sacc 段数漂移
    （实测未保护时 p1_1 r 3→7、p17_7 r 2→4；保护后与旧版一致：p1_1 r=3、p17_7 r=2）。
- A/B（22 片段 / 44 眼，`works/temp/_exp_smooth_eval.py`，主用眼中位）：静止段眼位噪声 σ 0.206°→**0.055°**（×0.25）；
  帧间步长 0.217→0.093°/帧；幅度保留 96.3%（最小 0.90）；峰值眼速保留 98.1%（最小 0.87）；corr(头,眼) 变化 <0.01。
- 实测重跑（app）：p17_7 `a18f9414cf → ce2bc0e49c`：gain 0.3335→0.3259、r −0.9008→−0.9035、eye_amp_r 11.40→11.14、sacc 不变；
  p1_1 `25ab0c8b66 → 6eb428c8ee`：gain 0.8028→0.7890、r 0.9692→0.9726、eye_amp_l 15.68→15.41、sacc 不变；
  ④ `meta.iris` 帧间位移中位：p17_7 0.61/0.67→0.38/0.45 px；p1_1 0.91/0.73→0.42/0.40 px。
- 关掉：环境变量 `IHIT_TRACK_SMOOTH=off`（可 `sg7_3`/`sg9_3`/`sg7_2`/`med3_sg7`）；结果页标签显示 `[locotrack · 平滑:sg7_3]`。
  **注意**：旧缓存作业（signals.json 已存）需重开/重跑才会带上平滑；主项目重出诊断图同样自动生效（`IHIT_TRACK_SMOOTH=off` 可回旧口径）。

### 2026-12-28 追加：「异常」标记（⚠）——片段库 + 结果页都可标

- 存储：`cache/library_marks.json` 值由 `true` 升级为 `{"star":0/1,"bad":0/1}`（旧 `true` 自动迁移为 `star=1`，兼容）；
  `_load_marks()` 归一、`_mark()` 支持 `star=` / `bad=` 独立开关（只传 `path` 仍=标星；路径 `normpath` 去重）。
- 接口：`POST /api/mark?path=<abs>&bad=1|0`（或 `&star=1|0`）；`/api/marks`、`/api/clips` 返回归一后的 marks；`_public` 增 `source_path`。
- 片段库：每条目 ★ 旁新增 **⚠** 按钮（hover 提示「标记为异常（我认为不正常）」）；标异常后整行浅红底 + 元信息里红底「异常」小标签；
  筛选 chips 新增 **⚠ 异常**（只看异常片段）；`未标记` 仍按 ★ 判。
- 结果页：顶栏新增 **标记异常 / 已标异常 ⚠** 按钮（仅当当前任务来自片段库、有 `source_path` 时显示）；
  点击即联动侧栏同一片段（`updateLibRowMark`）；只做标记，不改任何数值。
- 验证：`/api/mark` bad=1/0 往返、旧格式迁移、`/api/clips` 返回；截图 `works/temp/_app_badmark_home.png`、`_app_badmark_on.png`（异常红底+标签）、`_app_badmark_result.png`（结果页按钮）。

### 2026-12-29 追加：暗瞳等效圆（黄色虚线圈）防闪烁 —— Otsu + 前后帧 Viterbi

- 现象（用户报告 `LL_positive_p5_2`）：稳定眼图上的黄色虚线「暗瞳等效圆」时而闪成明显不对的小圆。复现旧
  `web/app.js eyePupilBlob`（逐帧独立：阈值 `p50−0.45(p50−p5)` → 离追踪点最近的暗像素泛洪 → 等效圆）：
  - p5_2 主用眼 l：`r<0.7×中位` 8 帧、半径帧间跳变>25% 31 帧（中位 r=27.6，最小 3.6 px）；另眼 r：76 帧小圆、144 帧跳变；
  - 波形 l 眼：`|Δ中心|` 中位 4.46 px / p95 12.83 / max 25.5；Δ(中心−追踪点) 中位 4.47 px。
- 根因：① 阈值偏低（~60）把低对比瞳孔暗区切成 2–3 块（反光点/睑缘），而选块规则是「离中心最近的暗像素」→ 锁到碎片；
  ② 逐帧无时间约束，碎片与整块之间来回跳。**该圈只用于显示提示，不进入眼位/眼速/增益链路**（p5_2 主信号 r=0.975、无扫视、追踪点帧间步进中位 0.54 px）。
- 方案（`ihit_eye_view.pupil_blob_track(job_dir, side)` + 新接口 `GET /api/job/<id>/blobtrack/<l|r>`）：
  - 分割改**环内 Otsu**（夹在 `p5+4 … p50−2`）→ 上述低对比帧只得到 1 个完整暗块（r≈32–35 px），不再碎裂；
  - 每帧保留所有候选连通域（面积 100 px² … π(0.85R)²，不触 ROI 边），全序列 **Viterbi**：转移代价
    `2.2·|Δc−Δip|/R + 4.0·|log(r_t/r_{t−1})|`（超阈值加罚），允许“无候选”状态（眨眼/闭眼帧）；
  - 收尾：对 `r` 与 `c−ip` 做 5 帧中值、离群剔除（r 偏 >25% 或偏移 >4 px）、线性插值、3 点均值；
  - 结果缓存 `job_dir/eyes/pupil_blob_<side>.json`；前端 `ensureBlobTrack(side)` 取一次，`drawEyeMarks` 优先用轨道；
    接口未返回前不画黄圈（不再先闪旧单帧结果）；接口失败才回退单帧版（同步把回退版升级为 Otsu + 选面积最大且质心 ≤0.9R 的块，
    并用 node 对拍与 Python 等价实现逐帧一致）。标注开关仍同时控制两环；两项目仅 app 侧（主项目无此圈）。
- A/B（6 个缓存片段 × 双眼，`works/temp/_exp_pupil_blob_prod.py`；旧 → 新）：
  - 小圆（r<0.7 中位）：p5_2 l 8→0 / r 76→0；p2_5 r 14→0；p17_7 l 37→0；p3_1 r 26→0；p14_47 r 1→0；其余 0→0；
  - 半径跳变>25% 帧数：p5_2 l 31→0 / r 144→0；p2_5 r 28→0；p17_7 l 38→0；p3_1 r 76→0；其余 0→0；
  - `Δ(c−ip)` 中位 / p95（px）：p5_2 l 4.47/12.9→0.78/1.68；r 6.51/29.6→0.73/1.62；p17_7 r 2.70/17.0→0.71/1.38；
    p3_1 r 2.97/13.3→0.86/2.08；p14_47 l 3.98/9.1→1.07/2.38；p2_5 l 1.29/3.3→0.46/1.06；p1_1 l 0.86/1.85→0.43/0.96。
  - 半径口径变化说明：新圆取 Otsu 暗区，低对比片段等效半径由 ~27 增至 ~34 px（p5_2）；高对比片段一致（p2_5 22.5→22.8）。
- 验证：`node --check web/app.js` 通过；JS 回退函数与 Python 同逻辑对拍 5 帧全一致（`_exp_pupil_blob_jsunit.js`）；
  服务起 8799 端口实测 `/api/job/769e4f3c9e/blobtrack/l|r` 200 并写出缓存文件。

### 2026-12-29 追加：眼速去噪（时间窗 SG 微分）+ 扫视检测改用主项目验证口径

- 现象（用户截图 `LL_positive_p5_2`）：① 速度面板眼速曲线噪声 ±50–70 °/s，基线上下乱摆；扫视计数 0/0，无法分析代偿扫视。
- 根因：
  - 旧速度链 `gradient(diag_clean(a,9))*fps → diag_clean → _show_smooth(5,15)` 全是**帧窗**：190 fps 下等效
    ~37 ms，480 fps 下只有 ~14.6 ms → 480 fps 片段眼速噪声大 2–3 倍（基线 σ 24–28 vs 190 fps 的 5–12 °/s）；
  - app 的扫视检测还是旧的简化判据（`|v|>2|vh|` 且 > 帧窗噪声底，且用 `smooth="off"` 的原始轨迹逐帧差分）：
    阈值随噪声抬高、480 fps 片段整段漏检 —— 缓存 19 个 480 fps 片段里 17 个「0/0 扫视」（old 共 2 次），
    而主项目 `visualize_features.py` 早已有验证过的 `saccade_velocity()`（SG 微分 30 ms/2 阶，时间窗）
    与 `diag_saccades()`（`max(60,4σ)` λ·σ + 滞回 + 时长 8–200 ms + 位移≥1° + 四分类）。
- 改动（仅 `ihit_engine.build_signals`）：
  - `eye_vel` = `VF._sg_deriv(eye_pos, fps)`（30 ms / 2 阶 / 零相位，NaN 先线性插值）；
  - 显示层 `eye_vel_plot = _sg_smooth_ms(eye_vel, fps, 60 ms)`（新增 `_sg_smooth_ms`，仅观感，不改数据/峰值）；
  - 扫视：`VF.diag_saccades(t, eye_vel, eye_pos, t_head_end, t_head_onset)` + `VF.flag_head_contaminated`，
    仅 `covert`/`overt` 计入 `saccades` 与 `sacc_count_*`（前脉冲/疑头动只写 `summary.sacc_events` 明细）；
    `saccades[sd]` 仍是 `[start_ms, end_ms, peak_ms]`，前端零改动；`summary.sacc_events` 新增（start/end/dur/amp/peak/kind/head_frac）。
  - 删除 `raw_orb` / 未平滑轨迹的第二次 `orbit_eye_deg`（不再需要，省一半信号计算时间）。
  - 增益 / r / eye_amp / lr_corr 不变（走 `eye_in_orbit` 与 `orbit_eye_deg`，与本次改动无关）。
- 实测（全部 52 个可重算缓存片段，`works/temp/_exp_sig_batch.csv`；old → new）：
  - 480 fps（19 段）：0/0 扫视 17 段 → 0 段；扫视总计数 2 → 182（均 9.6 段/片段）；
  - 190 fps（33 段）：0/0 1 段 → 0 段；总计数 94 → 156（均 2.85 → 4.7）；
  - `LL_positive_p5_2`（769e4f3c9e）：sacc 0/0 → **l 5 / r 5**（前脉冲 1/1、疑头动 1/2 不计）；gain 0.5262 不变；
    显示速度基线 σ 17.5/21.8 → **12.9/10.6 °/s**（max 42/58 → 24/27）；eye_peak_dps 123.4 → 120.35。
    检出（l）：452–487 (covert, 94°/s)、496–510 (covert, 70)、540–565 (overt, 92)、946–971 (overt, 68)、977–994 (overt, 95)；
    （r）：435–454、531–546、760–781、879–892、910–933。
  - 缓存：`cache/769e4f3c9e` 等 5 个 p5_2 job 的 `signals.json` 已按新口径重算写回（`_exp_rebuild_p5_2.py`）。
- 说明/局限：新检出的多为小幅度（1.5–2.8°、65–95 °/s）事件，处在门限附近，两眼也不完全同步；
  建议结合 ② 位置面板台阶人工判读（与主项目「高增益/低增益片段扫视计数需人工复核」一致）。
  重跑旧缓存需重新生成 signals.json（重跑分析或 `_exp_rebuild_p5_2.py` 式重建）。

### 2026-12-29 追加（修复）：片段库「★ 已标记 / 未标记 / ⚠ 异常」筛选 chip 点击无反应

- 原因：`web/index.html` 里筛选条容器是 `<div class="sb-filters" …>`，**少了 `id="lib-filters"`**；
  `web/app.js` 用 `if ($('lib-filters')) $('lib-filters').addEventListener('click', …)` 绑定 → 恒为 null，
  监听从未挂上，点 chip 不改变 `S.libFilter`，列表也不重渲染（无报错，静默失效）。
  这 4 个 chip（全部 / ★已标记 / 未标记 / ⚠异常）此前从未真正生效；患者/方向下拉、搜索、标记按钮不受影响。
- 修复：容器补 `id="lib-filters"`（1 处 HTML，不改逻辑）。扫描 `app.js` 内全部 `$('id')` 引用与 `index.html` 的 id：
  仅剩 `sb-more` 为运行时动态创建元素（正常），其余全部匹配。
- 验证：`app.py --port 8798` 起服务，`/api/clips?dir=` 返回 marks 键（反斜杠绝对路径）与 `clips[].path` 一致
  （命中 1 条 = 已标异常的 `LL_positive_p5_2.avi`）；按 `libPass` 逻辑计数 all 1107 / star 0 / unstar 1107 / bad 1。

### 2026-12-29 追加（续）：显示用眼速改成「静段重平滑 + 扫视段保留原分辨率」

- 反馈：60 ms 统一平滑后曲线静段仍可见 ±25–30 °/s 波动（「没有平滑处理」）。
- 权衡实测（p5_2）：加长统一窗口会把小扫视抹平 —— SG80 时扫视显示峰 82/76/64/50/16（数据 94/70/92/68/95），
  SG100 只剩 54/12/54/31/11，SG120 39/18/48/16/13；所以不能只靠加窗。
- 方案：`ihit_engine._display_vel(ve, fps, t_ms, segs, heavy_ms=110, guard_ms=12, ramp_ms=20)`：
  整段 110 ms 零相位 SG（时间窗）重平滑，只在**检出扫视段**（covert/overt，`sacc[sd]`）±12 ms 内回到 30 ms
  数据分辨率（保护权重再用 20 ms SG 揉开，接头无台阶）。仅显示层：检测 / eye_peak_dps / 门限都不变。
  `eye_vel_plot` 改到扫视检出之后计算。
- p5_2（769e4f3c9e）结果：显示速度静段 σ 12.9/10.6 → **6.4 / 7.1 °/s**（基线 max 24/27 → 23/25）；
  5 个 covert/overt 扫视显示峰与数据完全一致（l 94/70/92/68/95；r 81/82/73/66/98）；
  头动慢相显示峰 96/109（数据 120/148，110 ms 平滑略有削峰，属显示层牺牲）。
- 已重写全部已完成 p5_2 缓存（0db6456741、2f16ebecf4、769e4f3c9e、92b207868c、cae7748b86、f51fe37a76(mediapipe)、
  f54c2dfdff、fbdebf6b6c）；**需重启 app 进程**，之后新跑片段才走新代码（模块在内存里）。

### 2026-12-29 追加（通用性收口）：显示速度平滑不再依赖片段，慢相/扫视峰全部保留

- 背景：用户质疑之前是否只对 `LL_positive_p5_2` 单独调参。核查：`ihit_engine.build_signals` 内无片段名/片段特判；
  所有参数都是**时间（ms）**而非帧数，`_display_vel` 由检出事件与头动起止自动驱动。
- 通用性验证（全部缓存去重片段：30 个片段 / 74 条眼曲线；190 fps 46 条、480 fps 28 条；
  `works/temp/_exp_disp_proto.py`、`_exp_sig_final_check.csv`）：
  - 旧显示链（帧窗 gradient+diag_clean+`_show_smooth`）在 190 fps 下过平滑、480 fps 下欠平滑，且慢相峰被削：
    **头动慢相显示峰/数据峰 中位 0.71（p10 0.51）**；
  - 新显示链：静段 110 ms 零相位 SG + 头动慢相段 60 ms 轻平滑 + 代偿扫视（covert/overt）段 ±12 ms 回数据分辨率：
    **慢相峰保留 0.94（p10 0.80）**，扫视峰保留 **1.00**（p10 1.00）；
    静段显示噪声（稳健 σ）190 fps 10.9 / 480 fps 10.6 °/s —— 帧率间一致；窗长扫描 60/110/140 ms → 15.1/10.7/9.6 °/s；
  - 扫视检测（主项目口径）全量 52 job：480 fps 0/0 段 17→0（总 2→182），190 fps 0/0 段 1→0（总 94→156）；gain 不变。
- 本次追加：`_display_vel` 增加 `t_head=(t_on, t_he)` 参数与 60 ms 慢相轻平滑（修正旧版只保护扫视、慢相峰被 110 ms 削掉的问题），
  `build_signals` 传 `t_head`。
- 已用 `works/temp/_exp_rebuild_all.py` 重建**全部 58 个**已完成缓存 job 的 `signals.json`（旧文件备份在
  `works/temp/_sig_bak_20261229/`）；**需重启 app 进程**新跑的片段才走新代码。
- p5_2（769e4f3c9e）最新：显示静段 σ l 6.4 / r 7.1 °/s，慢相显示峰 l 97 / r 140 °/s（数据 120/148），sacc 5/5，gain 0.5262 不变。

### 2026-12-29 追加（实验功能）：④ 双眼稳定视图「弧拟合瞳孔圆（实验）」

- 背景：用户指出 ④ 稳定眼图里黄色虚线「暗瞳等效圆」仍是 Otsu 暗区法，未考虑部分遮蔽（此前 p3_35 的双边界部分弧 ARC 只是离线原型，未接入）。
  本次作为**实验开关**接入，不改 `pupil_blob_track` 与任何信号/指标链路（仅显示层）。
- 新增：`ihit_eye_view.pupil_arc_track(job_dir, side)` + `GET /api/job/<id>/arctrack/<l|r>`，
  缓存 `eyes/pupil_arc_<side>.json`（含 `reliable`、`valid_frac`、`step_med`、`method=arc_geom_v1`）。
  前端 `④` 标题栏新增复选框 **「弧拟合(实验)」**（默认关）；开启后：能拟合的帧画**青色实线圈**（`#0e7490`），
  该帧拟合不可用/低可信时回退原黄色虚线暗区圆；eye-meta 追加 `弧拟合✓ / 弧拟合低可信`。图例已更新。
- 算法（patch 域，480×300）：
  1) ROI 内直方图 1D **3-means** 阈值（最暗簇=瞳孔暗核 vs 虹膜/阴影簇；避免 Otsu 把暗虹膜/睑影并入暗区）；
  2) 平滑→阈值化→闭运算+填洞（反光点）→取近追踪点暗核 → 轮廓均匀采样 ≤150 点；
  3) 约束 RANSAC（180 次）：`r∈[max(0.15R,0.45·暗核最大跨度), 0.95R]`、圆心距追踪点 ≤0.55R、内点 ±1.6px、
     弧跨 ≥120°、rms ≤1.6px，参数 LS 精修；**圆心距暗核质心 >0.28R 判欠定弃帧**（只剩上下端短弧时圆心会纵向漂）；
  4) 时域：对 `(c−ip, r)` 9 帧中值门控（中心 >4px 或 r 偏 >18% 剔除）→ 仅补 ≤12 帧短缺口 → SG(9,2) 轻平滑；
     `reliable = valid_frac≥0.55 且 帧间步进中位 ≤3px`。
- 实测（6 个缓存片段 12 眼，`works/temp/_exp_arc_final.py` 定稿原型 + 接口实测）：
  - 原始拟合覆盖率 88–100%（p21_47 l 100% / p5_2 l 99% / p2_5 96–99% / p14_47 95–96% / p1_11 88–92%）；~12–15 ms/帧（536 帧首次 ~7s，缓存后 ~0）。
  - `e7447c9b27`（截图片段 LA_positive_p21_47）：l 眼 reliable=True（step 0.385 px，156/156 有效，与旧暗区圆中位差 (0.3,−2.0,−1.0)px）；
    r 眼 **reliable=False**（`n_raw=21/156`，暗核仅 64×33、质量太差/两端短弧欠定 → 多数帧自动回退旧暗区圆，meta 显示「弧拟合低可信」）。
  - `769e4f3c9e`（LL_positive_p5_2）：双眼 reliable=True，536/536 有效，step≈0.88 px，弧拟合圆与旧暗区圆中位差 ≤4px。
- 说明/局限：实验功能、仅显示；圆模型（未做椭圆）；严重离焦/半闭眼片段会被判低可信并回退——这是按设计"不悄悄画错圆"。
