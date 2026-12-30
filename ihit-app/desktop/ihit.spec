# -*- mode: python ; coding: utf-8 -*-
"""iHIT 桌面版 PyInstaller 规范（Windows / macOS 共用）。

Windows 默认打包 LocoTrack 的 torch+CUDA 依赖；设置 IHIT_BUNDLE_GPU=0 可做
纯 MediaPipe 的快速调试构建。macOS 没有 CUDA 分支，始终不包含 torch。
"""
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files

SPEC_DIR = os.path.dirname(os.path.abspath(SPEC))
APP_ROOT = os.path.abspath(os.path.join(SPEC_DIR, ".."))
IS_MAC = sys.platform == "darwin"
BUNDLE_GPU = (not IS_MAC) and os.environ.get("IHIT_BUNDLE_GPU", "1") != "0"

datas = [
    (os.path.join(APP_ROOT, "web"), "web"),
    (os.path.join(APP_ROOT, "lib"), "lib"),
    (os.path.join(APP_ROOT, "models", "locotrack"), os.path.join("models", "locotrack")),
]
binaries = []
hiddenimports = [
    "app",
    "ihit_engine",
    "ihit_eye_view",
    "extract_features",
    "visualize_features",
    "geometry_features",
    "landmark_features",
    "frame_source",
    "run_package",
    "vor_standalone",
    "positions_detection_improved",
    "export_pupil_trajectory",
    "lib.head_pose_3d",
    "lib.nose_features",
    "lib.pixel_to_angle",
    "proxy_tools",
    "bottle",
]
excludes = []

if IS_MAC:
    # macOS 版也内置 LocoTrack：Apple Silicon torch 2.6（MPS/CPU），
    # Intel Mac torch 2.2.2（仅 CPU）。不再排除 torch/einops。
    hiddenimports += ["webview.platforms.cocoa", "torch", "einops"]
    excludes += ["torchvision", "torchaudio", "tkinter"]
else:
    hiddenimports += ["webview.platforms.winforms", "webview.platforms.edgechromium"]
    if BUNDLE_GPU:
        hiddenimports += ["torch", "einops"]
    else:
        excludes += ["torch", "torchvision", "torchaudio", "einops"]

# 模型权重、tflite/binarypb 等数据文件
mp_datas, mp_binaries, mp_hidden = collect_all("mediapipe")
datas += mp_datas
binaries += mp_binaries
hiddenimports += mp_hidden

# pywebview 的注入脚本（webview/js）不是普通 Python 模块，必须显式随包携带。
datas += collect_data_files("webview")

icon_file = os.path.join(SPEC_DIR, "icon.icns" if IS_MAC else "icon.ico")

a = Analysis(
    [os.path.join(SPEC_DIR, "desktop_app.py")],
    pathex=[APP_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

if IS_MAC:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="iHIT",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="iHIT",
    )
    app = BUNDLE(
        coll,
        name="iHIT.app",
        icon=icon_file,
        bundle_identifier="org.ihit.desktop",
        version="1.1.0",
        info_plist={
            "CFBundleDisplayName": "iHIT 交互三视图",
            "CFBundleName": "iHIT",
            "CFBundleShortVersionString": "1.1.0",
            "CFBundleVersion": "1.1.0",
            "LSMinimumSystemVersion": "11.0",
            "NSHighResolutionCapable": True,
            "NSPrincipalClass": "NSApplication",
            "LSApplicationCategoryType": "public.app-category.productivity",
        },
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name="iHIT",
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=icon_file,
        version=os.path.join(SPEC_DIR, "version_info.txt"),
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name="iHIT",
    )
