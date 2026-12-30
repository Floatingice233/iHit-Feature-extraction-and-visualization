# iHIT 交互三视图 · 桌面版

把 `ihit-app` 的本地 Python 服务和原有原生前端（HTML/CSS/Canvas）封装成独立桌面应用：
双击即可使用，不需要安装 Python、不用打开终端，也不用自己配置浏览器或 conda 环境。

界面沿用原 `web/` 的视觉样式（深色品牌标记、白色卡片、蓝色主色、琥珀/绿色/红色信号色），
桌面封装只增加系统窗口、文件夹选择器、应用图标和用户数据目录，不改分析口径。

发行页：<https://github.com/Floatingice233/iHit-Feature-extraction-and-visualization/releases/tag/ihit-desktop-v1.1.0>

## 已包含的功能

- 拖入或从片段库选择一个 vHIT 头脉冲视频（.mp4 / .avi / .mkv / .mov），在应用内直接查看
  ① 速度、② 位置、③ 实景轨迹、④ 双眼稳定视图、⑤ 跟踪质检、⑥ 3D 眼球模型与时间轴。
- 追踪方法：
  - **Windows 版**：内置 MediaPipe（CPU）与 LocoTrack（NVIDIA GPU + CUDA），启动后自动预热并显示可用状态。
  - **macOS 版**：同时内置 MediaPipe（CPU）与 LocoTrack。
    - Apple Silicon（M 系列）：LocoTrack 自动优先使用 **MPS**（Metal GPU 加速）；如果当前 macOS/PyTorch
      的 MPS 前向自检失败，会记录原因并自动回退 **CPU**，不会把 MPS 当作唯一路径。
    - Intel Mac：PyTorch 无 MPS，LocoTrack 使用 **CPU**。
    - 界面上的“追踪方法”会显示实际选中的设备，如 `LocoTrack · CUDA`、`LocoTrack · MPS`、`LocoTrack · CPU`。
- 片段库默认目录、搜索、病号/方向筛选、★ 标记、⚠ 异常标记都保留。
- 桌面版增加“选择…”按钮，可用系统文件夹选择器指定片段目录。
- 分析结果与缓存只写入本机用户目录；服务只监听 `127.0.0.1`，不上传视频或结果。

## 直接使用

### Windows（64 位，Windows 10 1903+ / Windows 11）

推荐从 Release 下载安装包 `iHIT-1.1.0-windows-x64-setup.exe`，双击安装；安装过程不需要管理员权限，
也不需要联网。安装完成后从开始菜单或桌面快捷方式启动。

- 安装包约 1.7 GB，安装后约 4.3 GB；首次启动会预热模型，通常需要数十秒。
- 当前安装包没有商业代码签名证书。Windows SmartScreen 可能提示“已保护你的电脑”，需点“更多信息 → 仍要运行”。
- 系统需要 Microsoft Edge WebView2 Runtime；Windows 11 已内置，Windows 10 可由安装包或系统更新提供。
- 使用 LocoTrack 需要 NVIDIA 显卡、较新的显卡驱动，建议显存 ≥ 4 GB（约需 2.5 GB 显存）；
  不满足时界面会自动退回 MediaPipe。
- Windows 默认安装到 `%LOCALAPPDATA%\Programs\iHIT`。
- 用户数据在 `%LOCALAPPDATA%\iHIT`：
  - `clips\`：默认片段库目录，可把视频放进来，或在界面里选择别的文件夹；
  - `cache\`：分析缓存；删除后只影响历史结果，重新分析即可；
  - `webview\`、`logs\`：窗口本地存储和日志。

### macOS（macOS 11+）

从同一 Release 按芯片下载：

- Apple Silicon（M1/M2/M3/M4…）：`iHIT-1.1.0-macOS-arm64.dmg`
- Intel：`iHIT-1.1.0-macOS-x86_64.dmg`

打开 dmg，把 `iHIT.app` 拖到「应用程序」。

> **首次打开提示**：当前构建没有 Apple Developer 账号的签名与公证，属于 ad-hoc 签名的内部工具。
> 首次被系统拦截时，先在 Finder 里双击一次 `iHIT.app`，再打开「系统设置 → 隐私与安全性 → 安全性」，
> 在底部点击「仍要打开 / Open Anyway」并输入登录密码；部分 macOS 版本也可在「应用程序」里右键
> `iHIT.app` →「打开」。若仍无法启动，可在终端执行
> `xattr -dr com.apple.quarantine /Applications/iHIT.app` 后再启动。
> 没有公证不等于应用会访问数据，但这是分发不受信任软件时需要你自行决定的信任边界。

- macOS 版已内置 LocoTrack 权重与 PyTorch（Apple Silicon 为 2.6.0，Intel 为 2.2.2）；
  Apple Silicon 自动尝试 MPS、失败回退 CPU，Intel Mac 走 CPU。MediaPipe 仍是始终可用的备选方法。
- 需要排障时可设置环境变量 `IHIT_LT_DEVICE=auto|cuda|mps|cpu` 强制设备；默认 `auto` 即上述策略。
- 默认片段库在 `~/Library/Application Support/iHIT/clips/`，缓存、日志和 WebView 数据也在该目录下。
- 首次启动会预热 MediaPipe 和 LocoTrack（MPS 会做一次极小前向自检），通常需要数十秒；状态变为「引擎就绪」后即可分析。

## 数据与隐私

- 应用不上传任何视频、帧、特征或分析结果；HTTP 服务只绑定 `127.0.0.1`。
- 应用的代码和 LocoTrack 权重内嵌在安装包内；默认片段库不附带任何实验数据。
- 卸载应用不会自动删除用户数据目录中的片段库和缓存；需要清理时手动删除上面对应的 `iHIT` 目录。
- 结果与提示沿用原项目的启发式口径，仅用于研究和内部查看，不构成临床诊断结论。

## 构建

桌面端采用 **PyInstaller onedir + pywebview**：

- Windows：WebView2 / WinForms 原生窗口；
- macOS：WKWebView 原生窗口；
- 前端仍是原 `web/` 目录，不使用 Electron，也不需要单独构建前端。

### Windows（本机构建）

环境：Windows x64、Python 3.9（开发机使用 3.9.25）。构建脚本会使用
`desktop\.build\win-venv\` 下的独立干净虚拟环境，避免和开发用 conda 环境混用。

```powershell
cd ihit-app
python -m venv desktop\.build\win-venv
desktop\.build\win-venv\Scripts\python.exe -m pip install -r desktop\requirements-runtime.txt -r desktop\requirements-build.txt -r desktop\requirements-win-gpu.txt
desktop\.build\win-venv\Scripts\python.exe desktop\make_icon.py
powershell -ExecutionPolicy Bypass -File desktop\build_windows.ps1
```

- 产物：`desktop\.build\dist-win\iHIT\iHIT.exe`（约 4.3 GB，含 torch/CUDA）；安装包输出到 `release\windows\`。
- 想跳过 GPU 依赖做快速调试：`build_windows.ps1 -CpuOnly -NoInstaller`；此时 LocoTrack 会被禁用，仅保留 MediaPipe。
- 构建 Windows 安装包需安装 [Inno Setup 6 或 7](https://jrsoftware.org/isinfo.php)（提供 `ISCC.exe`；本机实际用 7.1.1 构建）。
- 依赖版本均锁在 `requirements-runtime.txt`、`requirements-build.txt`、`requirements-win-gpu.txt`。
  原始 `requirements.txt` 中的 `mediapipe==0.10.11` 已无法从当前 PyPI 重新获取，桌面构建改用仍保留
  `mp.solutions` API 的 `0.10.21`；这已用 MediaPipe 与 LocoTrack 两条路径做过端到端验证。

### macOS（必须 macOS 环境或 GitHub Actions）

PyInstaller 不能在 Windows 上交叉生成 macOS 可执行文件。CI 工作流在
`desktop/ci/build-ihit-desktop.yml`，会分别在 `macos-15`（arm64）和 `macos-15-intel`（x86_64）
上构建 `.app` / `.dmg` / `.zip`。工作流被放在仓库根 `.github/workflows/` 后：

1. 推送到 `desktop-packaging` 分支或手动触发 `Build iHIT Desktop for macOS`；
2. 两个 macOS 任务先运行 `desktop/tests/locotrack_selftest.py`（真实权重 + 4 帧 256×256 前向），再构建 `.app` / `.dmg` / `.zip`；
3. 打包后的应用做启动烟雾测试，要求 `/api/engine` 同时报告 `mediapipe=true`、`locotrack=true`，且设备状态可读；
4. 两个任务完成后，自动创建或更新 tag 为 `ihit-desktop-v1.1.0` 的 GitHub Release，`.dmg`、`.zip` 与设备自检 JSON 一起发布。

依赖按架构分开：

- `desktop/requirements-macos-arm64.txt`：`torch==2.6.0` + `einops==0.8.2`（MPS / CPU）；
- `desktop/requirements-macos-x86_64.txt`：`torch==2.2.2` + `einops==0.8.2`（CPU）。

在 Mac 本机构建：

```bash
cd ihit-app
ARCH="$(uname -m)"; case "$ARCH" in arm64*) ARCH=arm64;; x86_64) ARCH=x86_64;; esac
python3 -m pip install -r desktop/requirements-runtime.txt -r desktop/requirements-build.txt \
  -r "desktop/requirements-macos-${ARCH}.txt"
bash desktop/build_macos.sh
```

注意：CI 使用 Python 3.11。本地 Mac 的 Python 版本需与 `mediapipe==0.10.21` 的可用 wheel 匹配。
CI 不依赖本机 Mac；本地工作区没有 Mac 时，以 CI 成功产出并检查过的 `.dmg` 为准。

## 实现结构

```
ihit-app/
├── app.py                     # 本地 HTTP 服务；start_server() 供桌面外壳复用
├── web/                       # 原前端；新增“选择…”按钮（只在桌面窗口显示）
└── desktop/
    ├── desktop_app.py         # 桌面入口：启动服务 + 原生窗口 + 文件夹选择器
    ├── ihit.spec              # PyInstaller 配置（Win GPU / macOS LocoTrack + MediaPipe）
    ├── build_windows.ps1      # Windows 构建
    ├── build_macos.sh         # macOS 构建 / DMG 打包
    ├── installer_windows.iss  # Windows 安装包脚本
    ├── make_icon.py           # 品牌图标生成
    ├── requirements-*.txt     # 锁定依赖（含 macOS arm64 / x86_64 各自的 torch）
    ├── tests/locotrack_selftest.py
    └── ci/build-ihit-desktop.yml
```

路径适配：

- 冻结后读资源从 PyInstaller 的 `_MEIPASS`（模型、`lib/`、`web/`）读取；
- `app.py` 支持 `IHIT_DATA_DIR` 环境变量覆盖缓存目录；桌面入口默认注入系统用户目录，
  并设置 `IHIT_CLIPS_DIR` 到默认片段库，因此不会尝试写入安装目录。
- 未设置这些环境变量时，`python app.py` 的网页版行为与原来一致。

## 验证记录（v1.0.0 封装阶段）

- 干净构建环境：Python 3.9.25、mediapipe 0.10.21、protobuf 4.25.9、numpy 1.26.4、
  opencv-contrib-python 4.11.0.86、torch 2.6.0+cu124（RTX 4060 Laptop）。
- Windows 打包后的 `iHIT.exe`：启动后窗口标题正确、可响应；/api/engine 报告
  `locotrack=true, mediapipe=true`；同一进程内通过 `/api/analyze_local` 完成两个真实片段的完整流程：
  - MediaPipe：`LA_negative_p16_1.avi`，79 帧，gain 0.2165、r -0.3773；
  - LocoTrack：`LL_positive_p13_11.mp4`，172 帧，gain 0.4579、r 0.7162。
  两者运算数值与在 conda 开发环境中运行一致，`signals.json` 与双眼稳定视图均正常生成。
- Windows 安装包静默安装到临时目录成功（4351 个文件、约 4.19 GB），安装后的 `iHIT.exe` 可启动并进入引擎就绪；
  随后用卸载器完成卸载，未留下安装目录或卸载注册项。
- macOS 的 arm64 与 x86_64 两个 CI 任务均构建成功；检查 zip 内 `Info.plist` 的 bundle id 为 `org.ihit.desktop`、
  主程序架构分别为 arm64 / x86_64，且不含 torch。产物见 Release 资产。
- macOS 两个架构的打包后应用均在 GitHub Actions 的 macOS 15 runner 上通过启动烟雾测试：
  直接运行 `.app` 内主程序后，`/api/engine` 进入 `engine_ready`，且报告 `mediapipe=true`、`locotrack=false`；
  首页、`app.js` 和片段库接口均可访问。当前未做 Apple 公证（无 Developer ID 证书）。

## v1.1.0：LocoTrack Mac 适配验证

- 设备策略：`CUDA → MPS → CPU`（`IHIT_LT_DEVICE` 可强制指定）；MPS 在模型加载后做 4 帧 256×256 的极小前向自检，
  失败会自动回退 CPU；模型权重用 `map_location='cpu'` 读取，兼容原 CUDA checkpoint；设置
  `PYTORCH_ENABLE_MPS_FALLBACK=1` 允许 MPS 缺少的单个算子回退到 CPU。
- Windows 回归（RTX 4060 Laptop，真实片段 `LL_positive_p13_11.mp4`，172 帧）：
  - CUDA：gain 0.4579、r 0.7162、eye_amp_l 9.277、eye_amp_r 4.051；
  - 强制 CPU：gain 0.4580、r 0.7160、eye_amp_l 9.279、eye_amp_r 4.047；
  - 两条路径的扫视计数均为 l=2、r=2，头动峰 192.31°/s、头幅 20.26°，结果在数值误差内一致。
  - 两条路径的虹膜/眼角轨迹逐点最大差约 0.005 px，没有出现设备相关的轨迹偏移。
- CPU 实测可用：模型加载约 0.3 秒；预热后 32 帧单块约 9.7 秒、96 帧单块约 12 秒（开发机 CPU）；
  真实片段全流程 CPU 约 73 秒、CUDA 约 31 秒（含 MediaPipe 检测与后处理）。
- CUDA 与强制 CPU 的 `locotrack_selftest.py` 均通过；Windows v1.1.0 打包后的 `iHIT.exe` 报告
  `locotrack=true, mediapipe=true, locotrack_device="cuda"`，并重新跑通 MediaPipe（79 帧）与 LocoTrack（172 帧）
  真实片段；v1.1.0 安装包也已通过静默安装→启动→引擎就绪→卸载测试。
- macOS arm64（M 系列）CI：`torch 2.6.0`，`mps_built=true`、`mps_available=true`，`locotrack_selftest.py`
  实际选择 **MPS**，4 帧 256×256 前向 0.377 秒、峰值约 1135 MB，轨迹有限；
  打包后的 `.app` 启动烟雾测试也报告 `locotrack=true` 并带非空 `locotrack_device`。
- macOS x86_64（Intel）CI：`torch 2.2.2`，无可用 MPS，自检实际选择 **CPU**，4 帧前向 7.211 秒、轨迹有限；
  打包后的 `.app` 同样通过 `locotrack=true` 的启动烟雾测试。
- 完整自检记录随 Release 发布：`locotrack_selftest_arm64.json`（device=mps）与
  `locotrack_selftest_x86_64.json`（device=cpu）。当前未做 Apple 公证（无 Developer ID 证书）。
