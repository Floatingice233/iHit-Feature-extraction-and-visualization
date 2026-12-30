# -*- coding: utf-8 -*-
"""
轨迹可视化（统一入口）：读取 data/features/<method>/ 下的特征文件，
在真实画面上叠加绘制，产出 strip / overlay / gif / velocity 四类结果。

═══════════════════════════════════════════════════════════════════════
与旧 visualize_track.py 的关系
═══════════════════════════════════════════════════════════════════════
核心绘制逻辑（轨迹线、叠加、GIF、速度曲线）沿用旧脚本，改动如下：
  1. 特征来源改为新的统一格式 data/features/<method>/{left_eye,right_eye,head}.csv
  2. **产物可选**：--products 指定生成哪几样（默认全出）
       strip     横向拼接图（全帧，看整段走势）
       overlay   轨迹叠加在首帧背景（看空间形状）
       gif       动图（看动态过程）
       velocity  速度曲线
  3. **速度图不再做归一化**：只保留原始速度（px/s）一联，去掉原来下面
     那条「各自峰值=1」的归一化曲线。

═══════════════════════════════════════════════════════════════════════
用法
═══════════════════════════════════════════════════════════════════════
  # 用 mediapipe 特征出全套
  python visualize_features.py --method mediapipe

  # 只出 strip + overlay，指定片段
  python visualize_features.py --method cotracker_online --products strip,overlay \
      --clips LL_positive_p6_1,RL_negative_p6_15

  # 对比两套特征（各自出结果，输出目录会带方法名）
  python visualize_features.py --method all --products strip,velocity
"""

import argparse
import glob
import os
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import run_package                          # noqa: E402
from frame_source import get_frame_source   # noqa: E402

# <8位日期>-<6位时间>_<描述>  → 打包快照目录名
_PACKAGE_RE = re.compile(r"^\d{8}-\d{6}_")

# 片段名里的病人号：LA_negative_p8_57 → 8
_PATIENT_RE = re.compile(r"_p(\d+)_")


def patient_of(clip):
    m = _PATIENT_RE.search(clip)
    return m.group(1) if m else None

DATASET_DIRS = [os.path.join(ROOT, "data", "photos"),
                os.path.join(ROOT, "data", "videos")]
FEATURES_BASE = os.path.join(ROOT, "results", "features")
VISUAL_BASE = os.path.join(ROOT, "results", "visualizations")

SOURCE_DIRS = {
    "photos": [os.path.join(ROOT, "data", "photos")],
    "videos": [os.path.join(ROOT, "data", "videos")],
    # combined = 两类素材一起找（同名片段优先命中存在的那个）
    "combined": [os.path.join(ROOT, "data", "photos"),
                 os.path.join(ROOT, "data", "videos")],
}
PHOTO_FPS = 190.0

SCC_LIST = ["LA", "LL", "LP", "RA", "RL", "RP"]
SCC_COLORS_BGR = {
    "LA": (0, 80, 220), "LL": (0, 180, 60), "LP": (220, 60, 0),
    "RA": (180, 0, 220), "RL": (0, 220, 220), "RP": (60, 60, 220),
}
TRACK_COLORS_BGR = {"nose": None, "left": (0, 200, 0), "right": (0, 0, 200)}
TRACK_LABELS = {"nose": "Nose", "left": "L-Eye", "right": "R-Eye"}

JPEG_MAX_DIM = 65535
MAX_GIF_FRAMES = 0
ALL_PRODUCTS = ("strip", "overlay", "gif", "velocity", "diagnostic")

# 诊断图配色（深色，与其余产物一致）
BG, FG, GRID = "#1b1b1d", "#e6e6e6", "#3a3a3d"


def log(m):
    print(m, flush=True)


# ── matplotlib 中文字体 ────────────────────────────────────────────
# matplotlib 默认字体 DejaVu Sans **不含中日韩字形**，不配置就会把中文画成
# 方块（tofu □□□□）。字体名必须按平台给全，否则跨平台必踩：
#   Windows 微软雅黑 / 黑体；macOS 苹方 / 冬青黑 / 华文黑体；Linux Noto / 文泉驿
_CJK_FONTS = (
    "Microsoft YaHei", "SimHei", "SimSun",              # Windows
    "PingFang SC", "Hiragino Sans GB", "Heiti SC",      # macOS
    "Songti SC", "STHeiti", "Arial Unicode MS",         # macOS（旧版）
    "Noto Sans CJK SC", "Source Han Sans SC",           # Linux
    "WenQuanYi Micro Hei", "Noto Sans SC",
)

# macOS 的 CJK 字体多为 .ttc，matplotlib 的字体扫描有时漏掉，
# 名字找不到时直接按路径注册兜底。
_MAC_FONT_FILES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)


def setup_plot_font(verbose=True):
    """挑一个含中文字形的字体交给 matplotlib，返回选中的字体名（失败为 None）。

    在每处 `matplotlib.use("Agg")` 之后调用。**不要**只写 Windows 字体名——
    在 macOS 上会静默回退到 DejaVu Sans，中文全变方块。
    """
    from matplotlib import font_manager, rcParams

    rcParams["axes.unicode_minus"] = False        # 负号用 ASCII，避免缺字形

    def _available(name):
        try:
            font_manager.findfont(font_manager.FontProperties(family=name),
                                  fallback_to_default=False)
            return True
        except Exception:                                     # noqa: BLE001
            return False

    for name in _CJK_FONTS:
        if _available(name):
            rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            if verbose:
                log(f"      [字体] 使用 {name}")
            return name

    if sys.platform == "darwin":                  # 名字都没扫到 → 按路径注册
        for path in _MAC_FONT_FILES:
            if not os.path.exists(path):
                continue
            try:
                font_manager.fontManager.addfont(path)
                name = font_manager.FontProperties(fname=path).get_name()
                rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
                if verbose:
                    log(f"      [字体] 使用 {name}（来自 {path}）")
                return name
            except Exception:                                 # noqa: BLE001
                continue

    rcParams["font.sans-serif"] = ["DejaVu Sans"]
    log("      [警告] 未找到中文字体，图中中文会显示为方块。"
        "请安装任一中文字体（如 Noto Sans CJK / 微软雅黑）")
    return None


# ── 片段标签 ──────────────────────────────────────────────────────
def get_scc_label(clip_name):
    for key in SCC_LIST:
        if f"_{key}_" in clip_name or clip_name.startswith(key):
            return key
    return "Unknown"


def get_quality_label(clip_name):
    if "negative" in clip_name.lower():
        return "Negative"
    if "positive" in clip_name.lower():
        return "Positive"
    return "Unknown"


def get_canal_of(clip_name):
    """片段名 → 半规管代码（LA/LL/LP/RA/RL/RP），取不到返回 None"""
    for key in SCC_LIST:
        if f"_{key}_" in clip_name or clip_name.startswith(key):
            return key
    return None


def is_valid_point(p):
    if p is None or len(p) < 2:
        return False
    return bool(np.isfinite(p[0]) and np.isfinite(p[1]))


# ── 读新的 3-CSV 特征格式 ─────────────────────────────────────────
def load_features(features_dir):
    """读 left_eye.csv / right_eye.csv / head.csv -> 与旧后端同构的字典

    返回 (nose_data, leye_data, reye_data, quality_data, clip_meta)
    每个 *_data[clip] = list[[x,y], ...]（无效点保留为 None，不插值）
    """
    spec = [("head.csv", "nose"), ("left_eye.csv", "left"),
            ("right_eye.csv", "right")]
    data = {k: {} for _, k in spec}
    quality_data, clip_meta = {}, {}

    for fname, key in spec:
        path = os.path.join(features_dir, fname)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)
        if df.empty or "clip_name" not in df.columns:
            continue
        for clip, g in df.groupby("clip_name", sort=True):
            g = g.sort_values("frame_id")
            pts = []
            for x, y, ok in zip(g["x"].values, g["y"].values, g["ok"].values):
                if ok and np.isfinite(x) and np.isfinite(y):
                    pts.append([float(x), float(y)])
                else:
                    pts.append(None)
            data[key][clip] = pts

    # 元信息（fps）：从 head.csv 所在目录的 meta（若有）或默认 190
    # 这里不额外存 meta 文件，fps 由调用方按 index.csv 或默认值给
    common = set(data["nose"]) & set(data["left"]) & set(data["right"])
    for clip in common:
        quality_data[clip] = None
        clip_meta[clip] = {"fps": 0.0, "times": None}
    return data["nose"], data["left"], data["right"], quality_data, clip_meta


def load_fps_map():
    """（遗留）从 pipeline_dataset/index.csv 取 clip -> fps。
    新流程已改用 _meta.csv，此函数仅作回退，index.csv 不存在时返回空表。"""
    idx = os.path.join(ROOT, "data", "save", "pipeline_dataset", "index.csv")
    if not os.path.exists(idx):
        return {}
    df = pd.read_csv(idx)
    if "clip_name" not in df.columns or "fps" not in df.columns:
        return {}
    return dict(zip(df.clip_name, df.fps))


# ── 绘制 ──────────────────────────────────────────────────────────
def get_scale(source, tw, th):
    return tw / source.width, th / source.height


def draw_history(img, positions, color, i, n, sx, sy):
    for j in range(1, i + 1):
        if j >= n:
            break
        p1, p2 = positions[j - 1], positions[j]
        if not (is_valid_point(p1) and is_valid_point(p2)):
            continue
        alpha = 0.3 + 0.7 * (j / max(i, 1))
        c = tuple(int(v * alpha) for v in color)
        cv2.line(img, (int(p1[0] * sx), int(p1[1] * sy)),
                 (int(p2[0] * sx), int(p2[1] * sy)), c, 1, cv2.LINE_AA)


def draw_history_solid(img, positions, color, i, n, sx, sy):
    for j in range(1, i + 1):
        if j >= n:
            break
        p1, p2 = positions[j - 1], positions[j]
        if not (is_valid_point(p1) and is_valid_point(p2)):
            continue
        cv2.line(img, (int(p1[0] * sx), int(p1[1] * sy)),
                 (int(p2[0] * sx), int(p2[1] * sy)), color, 1, cv2.LINE_AA)


def pick_strip_path(path, width, fmt="auto"):
    stem, ext = os.path.splitext(path)
    if fmt == "png" or (fmt == "auto" and width > JPEG_MAX_DIM):
        return stem + ".png"
    return stem + (ext or ".jpg")


def subsample_count(n, max_n):
    if n <= 0:
        return []
    if max_n <= 0 or n <= max_n:
        return list(range(n))
    step = int(np.ceil(n / float(max_n)))
    return list(range(0, n, step))


# ── 产物 1：strip ─────────────────────────────────────────────────
def make_strip(source, clip_name, tracks, save_path, fmt="auto"):
    if source is None:
        return None
    nose_color = SCC_COLORS_BGR.get(get_scc_label(clip_name), (0, 0, 255))
    colors = {"nose": nose_color, "left": TRACK_COLORS_BGR["left"],
              "right": TRACK_COLORS_BGR["right"]}
    scc, qual = get_scc_label(clip_name), get_quality_label(clip_name)
    n = min(len(v) for v in tracks.values())
    if n <= 0:
        return None

    frames = []
    for i in range(n):
        img = source.get_frame(i)
        if img is None:
            continue
        img = cv2.resize(img, (320, 240))
        sx, sy = get_scale(source, 320, 240)
        for key in ("nose", "left", "right"):
            draw_history(img, tracks[key], colors[key], i, n, sx, sy)
        cv2.putText(img, f"F{i} {scc} {qual[:3]}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        frames.append(img)
    if not frames:
        return None

    strip = np.hstack(frames)
    bar = np.zeros((50, strip.shape[1], 3), np.uint8)
    cv2.putText(bar, f"{clip_name}  |  SCC: {scc}  |  {qual}  |  "
                     f"Nose=dir  L-Eye(0,200,0)  R-Eye(0,0,200)  |  "
                     f"F0~F{n-1}  共 {len(frames)} 帧",
                (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    result = np.vstack([bar, strip])
    out = pick_strip_path(save_path, result.shape[1], fmt)
    if result.shape[1] > JPEG_MAX_DIM and out.lower().endswith((".jpg", ".jpeg")):
        log(f"  [警告] {clip_name}: 宽 {result.shape[1]}px 超 JPEG 上限，请用 png")
        return None
    return out if cv2.imwrite(out, result) else None


# ── 产物 2：overlay ───────────────────────────────────────────────
def render_overlay(source, clip_name, tracks):
    """把轨迹叠加到首帧背景，返回 BGR 图像（不落盘）。

    抽出来是为了让 diagnostic 产物能把 overlay 内嵌成一个子图。
    """
    if source is None:
        return None
    first = source.get_frame(0)
    if first is None:
        return None
    bg = cv2.resize(first, (640, 480))
    H, W = bg.shape[:2]
    sx, sy = get_scale(source, 640, 480)
    n = min(len(v) for v in tracks.values())

    ov = bg.copy()
    cv2.rectangle(ov, (0, 0), (W, H), (0, 0, 0), -1)
    bg = cv2.addWeighted(bg, 0.6, ov, 0.4, 0)

    styles = {"nose": 160, "left": 180, "right": 100}
    for key in ("nose", "left", "right"):
        pos = tracks[key]
        for i in range(1, n):
            p1, p2 = pos[i - 1], pos[i]
            if not (is_valid_point(p1) and is_valid_point(p2)):
                continue
            t = i / max(n - 1, 1)
            b, r, g = int(255 * (1 - t)), int(255 * t), styles[key]
            cv2.line(bg, (int(p1[0] * sx), int(p1[1] * sy)),
                     (int(p2[0] * sx), int(p2[1] * sy)), (b, g, r), 2, cv2.LINE_AA)
    for key in ("nose", "left", "right"):
        pos = tracks[key]
        for i in range(n):
            if not is_valid_point(pos[i]):
                continue
            t = i / max(n - 1, 1)
            b, r = int(255 * (1 - t)), int(255 * t)
            cv2.circle(bg, (int(pos[i][0] * sx), int(pos[i][1] * sy)), 2,
                       (b, styles[key], r), -1, cv2.LINE_AA)

    scc, qual = get_scc_label(clip_name), get_quality_label(clip_name)
    cv2.putText(bg, f"SCC:{scc}  {qual}  Nose|L-Eye|R-Eye",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
    cv2.putText(bg, "Lighter=earlier  Darker=later", (10, H - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    return bg


def render_overlay_focus(source, clip_name, tracks, out_w=980, out_h=760,
                         pad=0.60, primary=None):
    """实景轨迹（聚焦版）：按实际追踪点自动裁到眼区，返回 BGR 图像。

    与 render_overlay 的区别（为「③ 实际轨迹」而做）：
      · render_overlay 把整帧 640×480 塞进右栏，眼动轨迹只有几个像素，判读不了；
      · 这里按左右眼的追踪点求包围盒并放大到面板尺寸，轨迹加粗 + 描边；
      · 文字不再烧进图里（面板标题已说明），改为起/终点标记。
    pad 为相对包围盒的留白比例；primary 为主判读眼（'l'/'r'），加粗显示。
    """
    if source is None:
        return None
    first = source.get_frame(0)
    if first is None:
        return None
    H, W = first.shape[:2]

    pts = []
    for key in ("left", "right"):
        a = np.asarray([p for p in tracks[key] if is_valid_point(p)], float)
        if len(a):
            pts.append(a)
    if not pts:
        return None
    P = np.vstack(pts)
    if os.environ.get("DIAG_OVL_DEBUG"):
        print(f"[ovl] frame {W}x{H}  npts={len(P)}  "
              f"x {P[:,0].min():.4f}–{P[:,0].max():.4f}  "
              f"y {P[:,1].min():.4f}–{P[:,1].max():.4f}  "
              f"n_tracks={ {k: len(v) for k, v in tracks.items()} }")
    x0, x1 = float(P[:, 0].min()), float(P[:, 0].max())
    y0, y1 = float(P[:, 1].min()), float(P[:, 1].max())

    # 目标框：保持 out_w:out_h 比例，把眼区包围盒放进去
    # 注意：tracks 里的坐标是**源视频原始像素**（非归一化），
    # render_overlay 里乘 (640/W,480/H) 就是在做像素→缩放图映射。
    bw = max(x1 - x0, 1e-3)
    bh = max(y1 - y0, 1e-3)
    ar = out_w / float(out_h)
    # 下限：眼区太小时不要硬放大，否则插值糊成一片。
    # 取源帧宽的 0.34 倍作为最小裁剪宽度（实测约等于 1.4–2 倍放大的可接受上限）。
    bw = max(bw, 0.34 * W)
    bh = max(bh, 0.34 * W / ar)
    box_w = max(bw, bh * ar) * (1.0 + 2.0 * pad)
    box_h = box_w / ar
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    cx0 = int(round(cx - box_w / 2)); cy0 = int(round(cy - box_h / 2))
    cx1 = int(round(cx + box_w / 2)); cy1 = int(round(cy + box_h / 2))
    # 越界时平移回来（不缩框，避免放大倍数变化）
    if cx0 < 0:
        cx1 -= cx0; cx0 = 0
    if cy0 < 0:
        cy1 -= cy0; cy0 = 0
    if cx1 > W:
        cx0 -= (cx1 - W); cx1 = W
    if cy1 > H:
        cy0 -= (cy1 - H); cy1 = H
    cx0, cy0 = max(0, cx0), max(0, cy0)
    if cx1 - cx0 < 16 or cy1 - cy0 < 16:
        return None

    crop = first[max(0, cy0):cy1, max(0, cx0):cx1]
    img = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    # 暗光帧（红外/弱光）整体偏灰，做一次全局分位拉伸即可。
    # 不用 CLAHE：局部均衡会把红外图像的噪声也放大，脸上一片云斑。
    try:
        _lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        _l, _a, _b = cv2.split(_lab)
        _p2, _p98 = np.percentile(_l, (2.0, 98.0))
        if _p98 - _p2 > 8:
            _l = np.clip((_l.astype(np.float32) - _p2) * (255.0 / (_p98 - _p2)),
                         0, 255).astype(np.uint8)
        img = cv2.cvtColor(cv2.merge([_l, _a, _b]), cv2.COLOR_LAB2BGR)
    except Exception:                                    # noqa: BLE001
        pass
    # 压暗底图：先分位拉伸保住眼睑/眼白的层次，再整体降亮度，
    # 否则蓝→黄的轨迹压在浅肤色上对比不足（原 overlay 产物也是压到 60%）。
    img = np.clip(img.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
    sx = out_w / float(cx1 - cx0)
    sy = out_h / float(cy1 - cy0)
    ox, oy = max(0, cx0), max(0, cy0)

    def _px(p):
        return int((p[0] - ox) * sx), int((p[1] - oy) * sy)

    n = min(len(v) for v in tracks.values())
    # 配色沿用 overlay 产物的口径：**蓝→黄表示先→后**（B 通道由 255 降到 0，
    # R 通道由 0 升到 255），G 通道按轨迹略作区分（鼻尖 160 / 左眼 180 / 右眼 100）。
    # 这样与 `-p overlay` 产物一致，只多了眼区放大与起终点标记。
    g_ch = {"nose": 160, "left": 180, "right": 100}
    th_w = {"nose": 2, "left": 4, "right": 4}

    def _segs_of(key):
        """该轨迹的所有有效相邻点对。"""
        pos = tracks[key]
        out = []
        for i in range(1, n):
            p1, p2 = pos[i - 1], pos[i]
            if is_valid_point(p1) and is_valid_point(p2):
                out.append((i, p1, p2))
        return out

    # 单遍直接上彩色，不描深色边（描边会在线上留一圈黑边，且近看是一根根带黑边的短棍）。
    for key in ("nose", "left", "right"):
        g = g_ch[key]
        th = th_w[key] + (2 if key == primary else 0)
        for _i, p1, p2 in _segs_of(key):
            t = _i / max(n - 1, 1)
            c = (int(255 * (1 - t)), g, int(255 * t))
            cv2.line(img, _px(p1), _px(p2), c, th, cv2.LINE_AA)

    for key in ("left", "right"):
        pos = tracks[key]
        idx = [i for i in range(n) if is_valid_point(pos[i])]
        if len(idx) < 2:
            continue
        g = g_ch[key]
        i0, i1 = idx[0], idx[-1]
        cv2.drawMarker(img, _px(pos[i0]), (255, g, 0), cv2.MARKER_CROSS, 18, 2)
        # 终点实心圆，不再描黑圈（描边会在圆外留一圈黑边）
        cv2.circle(img, _px(pos[i1]), 7, (0, g, 255), -1, cv2.LINE_AA)
    return img


def make_overlay(source, clip_name, tracks, save_path):
    img = render_overlay(source, clip_name, tracks)
    if img is None:
        return False
    return bool(cv2.imwrite(save_path, img))


# ── 产物 3：gif ───────────────────────────────────────────────────
def make_gif(source, clip_name, tracks, save_path, max_frames=MAX_GIF_FRAMES):
    if source is None:
        return False
    nose_color = SCC_COLORS_BGR.get(get_scc_label(clip_name), (0, 0, 255))
    colors = {"nose": nose_color, "left": TRACK_COLORS_BGR["left"],
              "right": TRACK_COLORS_BGR["right"]}
    n = min(len(v) for v in tracks.values())
    pil = []
    for i in subsample_count(n, max_frames):
        img = source.get_frame(i)
        if img is None:
            continue
        img = cv2.resize(img, (480, 360))
        sx, sy = get_scale(source, 480, 360)
        for key in ("nose", "left", "right"):
            draw_history_solid(img, tracks[key], colors[key], i, n, sx, sy)
        scc, qual = get_scc_label(clip_name), get_quality_label(clip_name)
        cv2.putText(img, f"Frame {i}/{n-1}  {scc} {qual}  Nose|L:green|R:red",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        pil.append(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
    if len(pil) < 2:
        return False
    per = max(20, 2000 // len(pil))
    pil[0].save(save_path, save_all=True, append_images=pil[1:],
                duration=[per] * len(pil), loop=0)
    return True


# ── 产物 4：velocity（**不做归一化**）─────────────────────────────
VELOCITY_STYLE = {
    "nose": ("鼻子（头动）", "#d62728"),
    "left": ("病人左眼", "#2ca02c"),
    "right": ("病人右眼", "#1f77b4"),
}


def _signed_velocity(P, fps, smooth_win=9):
    """带符号速度（px/s）：以整体运动方向为正（向外为正、回位为负）。

    返回 (q, v, u, k)；数据不足返回 None。
    """
    P = np.asarray(P, dtype=float)
    if P.ndim != 2 or P.shape[1] < 2 or len(P) < 5:
        return None
    ok = np.isfinite(P).all(axis=1)
    if ok.sum() < 5:
        return None
    if not ok.all():
        idx = np.arange(len(P))
        for c in (0, 1):
            P[~ok, c] = np.interp(idx[~ok], idx[ok], P[ok, c])
    if smooth_win and smooth_win > 1:
        P = pd.DataFrame(P).rolling(smooth_win, center=True, min_periods=1).mean().values
    d = P - P[0]
    dist = np.hypot(d[:, 0], d[:, 1])
    k = int(np.argmax(dist))
    if dist[k] < 1e-9:
        return None
    u = d[k] / dist[k]
    q = d @ u
    dt = 1.0 / float(fps) if fps and fps > 0 else 1.0
    return q, np.gradient(q, dt), u, k


def make_velocity_plot(clip_name, tracks, save_path, fps=190.0, times=None,
                       smooth_win=9, geo=None, source="videos",
                       method="locotrack"):
    """速度曲线：上联原始速度（px/s），下联**扫视速度**（deg/s）。

    上联符号约定见 _signed_velocity：各信号各自以整体运动方向为正。
    下联是「把头视为静止」后眼球的角速度——由眼在眶内转角 θ_eye 求导得到，
    因此不含头动成分，代偿扫视会在这条曲线上显出尖峰。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_plot_font()

    curves = {}
    for key, P in tracks.items():
        r = _signed_velocity(P, fps, smooth_win)
        if r is not None:
            curves[key] = r
    if not curves:
        return False

    n = max(len(v) for _, v, _, _ in curves.values())
    if times is not None and len(times) >= n:
        t = np.asarray(times, float)[:n]
    else:
        t = np.arange(n) / float(fps or 1.0)

    sv = saccade_velocity(clip_name, tracks, geo, fps, source, smooth_win, method)
    t_sv, ve, pos_deg, sv_src = sv if sv is not None else (None, None, None, "none")
    has_eye = ve is not None and np.isfinite(ve).any()

    if has_eye:
        fig, (axp, ax, ax2) = plt.subplots(
            3, 1, figsize=(10, 8.6), constrained_layout=True,
            gridspec_kw={"height_ratios": [1, 1.2, 1]})
    else:
        fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
        axp = ax2 = None

    for key, (label, color) in VELOCITY_STYLE.items():
        if key not in curves:
            continue
        _, v, _, _ = curves[key]
        ax.plot(t[:len(v)], v, color=color, lw=1.6,
                label=f"{label}（峰值 {np.nanmax(np.abs(v)):.0f} px/s）")
    ax.axhline(0, color="#888", lw=0.8, ls="--")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("速度 (px/s)")
    ax.set_title(f"{clip_name}   运动速度变化"
                 f"（方法 {method}；整体运动方向为正；平滑窗口 {smooth_win} 帧）",
                 fontsize=11)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    if axp is not None:
        m = min(len(t_sv), len(pos_deg))
        axp.plot(np.asarray(t_sv, float)[:m] / 1000.0,
                 np.asarray(pos_deg, float)[:m], color=C_SACC_L, lw=1.8)
        axp.set_xlabel("时间 (s)")
        axp.set_ylabel("眼在眶内位置 (deg)")
        axp.set_title("眼在眶内位置（虹膜 − 眼角中点；头视为静止）—— 扫视表现为台阶",
                      fontsize=10)
        axp.grid(alpha=0.25, lw=0.6)

    if ax2 is not None:
        m = min(len(t_sv), len(ve))
        tx = np.asarray(t_sv, float)[:m] / 1000.0
        vy = np.asarray(ve, float)[:m]
        nz = vel_noise_white(vy)
        # 与诊断图同口径：传头动起止时刻，并标出「疑头动」
        s_v = build_diag_signals(clip_name, geo, fps) if geo else None
        t_hon_v = head_motion_onset(s_v["t_ms"], s_v["vh"]) if s_v else np.nan
        t_hend_v = head_motion_end(s_v["t_ms"], s_v["vh"]) if s_v else np.nan
        ev, kind, thr = diag_saccades(np.asarray(t_sv, float)[:m], vy,
                                      np.asarray(pos_deg, float)[:m],
                                      t_head_end=t_hend_v, t_head_onset=t_hon_v)
        if s_v is not None:
            _nv = min(m, len(s_v["vh"]))
            flag_head_contaminated(ev, np.asarray(t_sv, float)[:_nv],
                                   np.asarray(s_v["vh"], float)[:_nv])
        n_ok = sum(1 for e in ev if e.get("kind") in ("covert", "overt"))
        n_doubt = sum(1 for e in ev if e.get("kind") == "疑头动")
        ax2.plot(tx, vy, color=C_SACC_L, lw=1.8,
                 label=(f"扫视速度（峰值 {np.nanmax(np.abs(vy)):.0f} °/s，"
                        f"阈 {thr:.0f}，检出 {n_ok} 段"
                        + (f" + 疑头动 {n_doubt} 段" if n_doubt else "")
                        + "）" if np.isfinite(thr)
                        else f"扫视速度（峰值 {np.nanmax(np.abs(vy)):.0f} °/s）"))
        for e in ev:
            ax2.axvspan(e["start"] / 1000.0, e["end"] / 1000.0,
                        color=C_SACC_L, alpha=0.20)
        ax2.fill_between(tx, vy, 0, where=(np.isfinite(vy) & (np.abs(vy) > thr)),
                         color=C_SACC_L, alpha=0.18)
        ax2.axhline(0, color="#888", lw=0.8, ls="--")
        if np.isfinite(nz):
            for y in (-nz, nz):
                ax2.axhline(y, color="#9aa0a6", lw=1.0, ls="--", alpha=0.65)
        if np.isfinite(thr):
            for y in (-thr, thr):
                ax2.axhline(y, color=C_SACC_L, lw=0.9, ls=":", alpha=0.75)
        ax2.set_xlabel("时间 (s)")
        ax2.set_ylabel("眼速 (deg/s)")
        ax2.set_title(f"扫视速度（把头视为静止；源：虹膜 − 眼角中点；"
                      f"点线 = 阈值 ±{thr:.0f} °/s，灰虚线 = 白噪声底 ±{nz:.0f}）",
                      fontsize=10)
        ax2.grid(alpha=0.25, lw=0.6)
        ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    else:
        ax.text(0.5, 0.5, "无眼角数据 → 扫视速度不可用\n（需 -m mediapipe 或 -m locotrack）",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=9, color="#c99700", alpha=0.95,
                bbox=dict(facecolor="white", edgecolor="#c99700",
                          alpha=0.85, pad=4))

    ok = False
    try:
        fig.savefig(save_path, dpi=110, bbox_inches="tight")
        ok = True
    except Exception as exc:
        log(f"  [警告] 速度图写入失败: {exc}")
    plt.close(fig)
    return ok


# ═══════════════════════════════════════════════════════════════════
# 产物 5：diagnostic —— 单次脉冲诊断图
#   把 overlay、速度图与「角度轨迹 / 残差+扫视 / 增益回归 / 质量」合成一张，
#   让图本身回答「这次脉冲的 VOR 增益是多少、有没有代偿扫视、数据可不可信」。
#   增益用**位置回归斜率** dθ_eye/dθ_head —— 不用峰峰值比（低相关时高估近 2 倍），
#   也不用速度域回归（480fps 下逐帧差分会把关键点抖动放大成数百 °/s 的假速度）。
# ═══════════════════════════════════════════════════════════════════
C_HEAD, C_EYE, C_RES, C_SACC = "#e8a33d", "#4ec9a0", "#d96a6a", "#f5d90a"
# 扫视用黄色。暗底（诊断图）用亮黄 #f5d90a；亮底（速度图）用深金 #c99700，
# 否则白底上的亮黄几乎看不见。
C_SACC_L = "#c99700"

CANAL_AXIS = {"LL": "yaw", "RL": "yaw", "LA": "pitch", "LP": "pitch",
              "RA": "pitch", "RP": "pitch"}
CANAL_CN = {"LA": "左前半规管", "LL": "左水平半规管", "LP": "左后半规管",
            "RA": "右前半规管", "RL": "右水平半规管", "RP": "右后半规管"}


def diag_med_filt(x, win=5):
    """中值滤波去孤立尖峰"""
    a = np.asarray(x, float)
    n = len(a)
    if n == 0 or win <= 1:
        return a
    k = win // 2
    pad = np.pad(a, (k, k), mode="edge")
    return np.array([np.median(pad[i:i + win]) for i in range(n)])


def diag_smooth(x, win=9):
    """插值补 NaN → 滑动平均（保长度）"""
    a = np.asarray(x, float).copy()
    n = len(a)
    if n == 0:
        return a
    bad = ~np.isfinite(a)
    if bad.all():
        return a
    if bad.any():
        idx = np.arange(n)
        a = np.interp(idx, idx[~bad], a[~bad])
    if win <= 1:
        return a
    k = win // 2
    pad = np.pad(a, (k, k), mode="edge")
    return np.convolve(pad, np.ones(win) / win, mode="valid")


def diag_clean(x, smooth_win=9, med_win=5):
    """插值 → 中值滤波 → 平滑。顺序不可颠倒。"""
    return diag_smooth(diag_med_filt(x, med_win), smooth_win)


def _show_smooth(x, med_win=9, sg_win=27):
    """**仅用于画图**的美化平滑：中值去尖峰 + Savitzky-Golay 保峰形。

    为什么不用 diag_clean（med5+滑动均值9）：
      滑动均值会把脉冲尖峰抹圆、且对个别极值不稳。SG 用多项式局部拟合，
      保峰形更好。实测 21 号 6 段：抖动平均降 27%（0.0206→0.0150），
      峰值最低保留 96%（med9+SG27 折中，见 _opt_smooth_scan.py）。

    ⚠️ 只影响图形观感，不参与增益计算：
      增益走 diag_gain(s)，用的是未平滑的 s["th"]/s["te"]，因此本函数
      的窗口变化不会改变任何数值指标。

    DIAG_SMOOTH=legacy 可回退到旧的美化（仅 med5+mean9）。
    """
    a = np.asarray(x, float)
    if a.size == 0:
        return a
    # 先补 NaN 再平滑：medfilt 与 savgol 都不处理 NaN，
    # 中值滤波会把缺口扩散到 ±med_win/2，SG 再扩到 ±sg_win/2，
    # 画出来是十几帧的断线（曲线直接消失）。这只影响观感，
    # 数值指标仍用未平滑、含缺口的 s["th"]，不会被填平。
    _bad = ~np.isfinite(a)
    if _bad.any() and not _bad.all():
        _idx = np.arange(len(a))
        a = np.interp(_idx, _idx[~_bad], a[~_bad])
    if os.environ.get("DIAG_SMOOTH", "").strip().lower() == "legacy":
        return diag_clean(a, 9)
    b = diag_med_filt(a, med_win)
    n = len(b)
    w = int(sg_win)
    if w % 2 == 0:
        w += 1
    if n < w or w < 5:
        return diag_clean(b, 9)
    try:
        from scipy.signal import savgol_filter
        return savgol_filter(b, w, 3, mode="interp")
    except Exception:                                        # noqa: BLE001
        return diag_clean(b, 9)


def _unc_sigma(x, win=15):
    """逐帧测量不确定度（1σ），由跟踪噪声估计。

    为什么不用「跨试验置信区间」：三联图是**单次试验**，一个样本没有 CI。
    跨试验 95% CI 需要同方向多次试验求平均，见 direction_avg_vel.py。

    估计方法：白噪声下二阶差分的方差为 6σ²，
    故 σ = median(|Δ²x|) / (0.6745·√6) ≈ median(|Δ²x|) / 1.652。
    用 |Δ²x| 而不是 x−趋势，是因为后者会把脉冲本身的曲率算成噪声，
    在快速甩头段严重高估。
    """
    a = np.asarray(x, float)
    n = len(a)
    if n < 5:
        return np.full(n, np.nan)
    b = a.copy()
    bad = ~np.isfinite(b)
    if bad.all():
        return np.full(n, np.nan)
    if bad.any():
        idx = np.arange(n)
        b = np.interp(idx, idx[~bad], b[~bad])
    d2 = np.abs(np.diff(b, 2))
    d2 = np.concatenate([[d2[0]], d2, [d2[-1]]])       # 补回长度 n
    k = max(2, win // 2)
    pad = np.pad(d2, (k, k), mode="edge")
    sig = np.array([np.median(pad[i:i + 2 * k + 1]) for i in range(n)])
    return sig / 1.652


def _eye_gain(eye_pos, th):
    """单眼回归增益 = slope(眼位置 ~ 头角)，去基线后全程拟合。

    与 diag_gain 同口径（不筛点、不加窗），但允许指定任意眼的序列，
    用于图例里分别标注左/右眼增益。
    """
    a = np.asarray(th, float)
    b = np.asarray(eye_pos, float)
    n = min(len(a), len(b))
    if n < 30:
        return np.nan
    a0 = a[:n] - np.nanmedian(a[:max(5, n // 10)])
    b0 = b[:n] - np.nanmedian(b[:max(5, n // 10)])
    m = np.isfinite(a0) & np.isfinite(b0)
    if m.sum() < 30 or np.nanstd(a0[m]) < 1e-9:
        return np.nan
    return float(np.polyfit(a0[m], b0[m], 1)[0])


def _excess_segments(ve_eye, vh_head, t_ms, gain=None, ratio=1.25,
                     min_ms=16.0):
    """找出「眼速超出该片段增益所预期」的连续时间窗（方案 B）。

    ⚠️ 名词约定：这**不是**临床意义的代偿扫视（covert/overt saccade）。
      临床扫视指 VOR 代偿不足时出现的快速追赶眼动。本批数据增益≈0.97、
      眼角法眼速峰仅 24–60°/s（阈值 60），实测检出 0 个真实扫视。
      本函数标的是「眼动比按其增益应有的更快」的时段，即额外/超额眼动。

    为什么基准要用 gain × |头速| 而不是 |头速|：
      各片段增益差异极大（0.78–2.15）。用 |眼速|>|头速| 时，
      高增益片段（RA g=2.15）几乎全程超标、低增益片段（RL g=0.94）很少超标，
      标黄量与增益强弱混淆，无法横向比较。
      改用「相对自身增益的超出比」，四个片段的超额程度就落在同一尺度
      （实测 1.00–1.29×），含义是「比应有的代偿多转了多少」。

    gain   : 该片段的回归增益（None 时退化为 |眼速|>|头速|）
    ratio  : 超出比门限（1.25 = 比预期的 1.25 倍还多）
    min_ms : 最短持续时间（低于此视为噪声，默认 16ms ≈ 3 帧 @190fps）
    """
    ve = np.asarray(ve_eye, float)
    vha = np.abs(np.asarray(vh_head, float))
    t = np.asarray(t_ms, float)
    n = min(len(ve), len(vha), len(t))
    if n < 10:
        return []
    vh_ref = np.nanmax(vha[:n])
    if not np.isfinite(vh_ref) or vh_ref <= 0:
        return []
    _g = abs(float(gain)) if (gain is not None and np.isfinite(gain)
                              and abs(float(gain)) > 0.2) else 1.0
    expect = _g * vha[:n]
    # 只在「头已有足够速度」的时段比较，避免头静止时的噪声被当成超额
    gate = vha[:n] > 0.15 * vh_ref
    over = gate & (np.abs(ve[:n]) > ratio * expect)
    segs, i = [], 0
    while i < n:
        if not over[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and over[j + 1]:
            j += 1
        dur = float(t[min(j + 1, n - 1)] - t[i])
        if dur >= min_ms:
            segs.append((float(t[i]), float(t[min(j + 1, n - 1)])))
        i = j + 1
    return segs


_GEO_CACHE = {}


_CORNERS_TABLE = {}


def load_corners(clip_name, source="videos", method="locotrack"):
    """读该片段的眼角轨迹（mediapipe / locotrack 产出）；没有则返回 None。

    眼角列名已按**病人视角**：l_* = 病人左眼外/内眼角，r_* = 病人右眼。
    """
    key = (source, method)
    if key not in _CORNERS_TABLE:
        p = os.path.join(FEATURES_BASE, source, method, "eye_corners.csv")
        _CORNERS_TABLE[key] = pd.read_csv(p) if os.path.exists(p) else None
    d = _CORNERS_TABLE[key]
    if d is None or len(d) == 0:
        return None
    d = d[d.clip_name == clip_name].sort_values("frame_id")
    return d if len(d) else None


def _geo_dirs(source, method=None):
    """几何目录候选：方法目录优先，回退到旧的共用目录。"""
    base = os.path.join(FEATURES_BASE, source)
    ds = []
    if method:
        ds.append(os.path.join(base, method, "geometry"))
    ds.append(os.path.join(base, "geometry"))
    return ds


def load_geometry(clip_name, source="videos", method=None):
    """读该片段的几何数据（head_pose / eye_in_orbit / calibration）

    查找顺序：`<source>/<method>/geometry/` → `<source>/geometry/`（旧位置）。
    这样新数据按方法自包含，历史数据的共用目录仍可读。

    head_pose 与 eye_in_orbit 是逐帧表（按 frame_id 排序）；
    calibration 是**每片段一行**，没有 frame_id，单独处理。

    三张表按 (目录, 文件名) 做**整表缓存**：单表数 MB，逐片段重复解析会
    拖死全量出图。缓存键带目录，避免方法目录与共用目录互相污染。
    """
    dirs = _geo_dirs(source, method)
    out = {}
    for key, fname in (("pose", "head_pose.csv"), ("eye", "eye_in_orbit.csv")):
        got = None
        for gdir in dirs:
            ck = (gdir, fname)
            if ck not in _GEO_CACHE:
                p = os.path.join(gdir, fname)
                if not os.path.exists(p):
                    continue
                _GEO_CACHE[ck] = pd.read_csv(p)
            d = _GEO_CACHE[ck]
            d = d[d.clip_name == clip_name].sort_values("frame_id")
            if len(d):
                got = d
                break
        if got is None:
            return None
        out[key] = got

    cal = None
    for gdir in dirs:
        ck = (gdir, "calibration.csv")
        if ck not in _GEO_CACHE:
            pc = os.path.join(gdir, "calibration.csv")
            if not os.path.exists(pc):
                continue
            _GEO_CACHE[ck] = pd.read_csv(pc)
        c = _GEO_CACHE[ck]
        c = c[c.clip_name == clip_name]
        if len(c):
            cal = c
            break
    if cal is None:
        return None
    out["cal"] = cal.iloc[0].to_dict()
    return out


def build_diag_signals(clip_name, geo, fps):
    """组装 θ_head / θ_eye（度），时间对齐到脉冲起始"""
    pose, eye = geo["pose"], geo["eye"]
    n = min(len(pose), len(eye))
    if n < 20:
        return None
    axis = CANAL_AXIS.get(get_canal_of(clip_name), "yaw")
    # 头转角用 **3D 头姿欧拉角**（solvePnP），不是杠杆臂估计。
    # 原因：眼残差是「实测瞳孔 − 刚性固连预期」，那个「预期」就是用这个 3D 姿态
    # 算出来的 —— 两者同源才自洽。改用杠杆臂会破坏相关性
    # （实测 r 从 0.986 掉到 0.18）。杠杆臂幅度虽更接近生理值，
    # 但口径不一致，不能混用。已与项目已验证结果对齐（r=0.966）。
    th = pose["yaw_deg" if axis == "yaw" else "pitch_deg"].to_numpy(float)[:n]
    # ── 头角双估计交叉校验（仅 yaw 轴）────────────────────────────
    # pose 表里有两套头角：Euler（3D 姿态欧拉角）与 lever（杠杆臂几何）。
    # 实测（四病人 8 段水平管）：两者跨度比值 1.01–1.13，高度一致；
    # 唯病例13 的 LL/RL 两段 Euler 为 58/60°、lever 仅 18/21°，
    # 而金标准印的甩头角度是 15.8° —— 即 Euler 一侧崩了、lever 才对。
    # 故不一致时改用 lever 估计，避免把 3.7 倍虚高的幅度当真实值。
    # 垂直管（pitch 轴）不做此步：实测 lever 的 pitch 系统性偏大 1.3–3.5 倍，
    # 且 p14 多段直接退化为 0，不可用。
    head_est = "euler"
    if axis == "yaw" and "yaw_lever_deg" in getattr(pose, "columns", []):
        _yl = pose["yaw_lever_deg"].to_numpy(float)[:n]
        _s1 = float(np.nanmax(th) - np.nanmin(th))
        _s2 = float(np.nanmax(_yl) - np.nanmin(_yl))
        if np.isfinite(_s1) and np.isfinite(_s2) and _s1 > 1e-6 and _s2 > 1e-6:
            if _s2 / _s1 < 0.65 or _s2 / _s1 > 1.45:
                head_est = "lever"
                th = _yl.copy()
    te = eye["eye_r_deg_x" if axis == "yaw" else "eye_r_deg_y"].to_numpy(float)[:n]
    rmse = (pose["reproj_rmse"].to_numpy(float)[:n]
            if "reproj_rmse" in pose else np.full(n, np.nan))
    okf = pose["ok"].to_numpy(int)[:n] if "ok" in pose else np.ones(n, int)

    # 坏帧：① 重投影误差暴涨 ② 姿态「解翻转」（PnP 歧义，误差几乎不变，
    #   只能靠物理约束抓：头动再快也不超过 ~1500°/s）
    bad = np.zeros(n, bool)
    fin = np.isfinite(rmse)
    if fin.sum() > 10:
        med = np.median(rmse[fin])
        bad |= fin & (rmse > max(3.0 * med, med + 15.0))
    step = 1500.0 / max(fps, 1.0)
    bad |= np.abs(np.diff(th, prepend=th[0])) > step
    bad |= np.abs(np.diff(te, prepend=te[0])) > step * 3
    bad &= np.isfinite(th)

    # 区分「孤立单帧跳变」与「连续多帧解翻转」在这里**不做修复**：
    # 试过把孤立点插值补上，结果连续 5 帧的大洞被压成 1 帧，斜坡更陡，
    # 峰值反而从 666 升到 717 °/s —— 因为跨缺口的那段斜率本来就没有物理含义，
    # 无论怎么填都是在编造一个速度。正确做法是**保留缺口**，并在求导后
    # 把速度在缺口上置缺失，让取峰只用真实相邻帧的斜率。
    exp = bad.copy()
    for k in (1, 2):
        exp[k:] |= bad[:-k]
        exp[:-k] |= bad[k:]
    th, te = th.copy(), te.copy()
    th[exp] = np.nan
    te[exp] = np.nan

    # 不做起始点检测/窗口裁剪：已验证的做法是**全程回归**
    # （`slope(yaw3d, res_x)` 覆盖所有帧）。加窗口反而会截掉头部摆位段，
    # 使回归退化（实测把 r 从 0.986 打到 −0.38）。
    t_ms = np.arange(n) / max(fps, 1.0) * 1000.0
    vh_full = diag_clean(np.gradient(diag_clean(th, 9)) * fps, 9)
    # 曲线本身保持连续（画出断口会让 _show_smooth 的中值滤波把缺口撑得更大、
    # 峰被压掉，图例与曲线自相矛盾）；缺口只通过 vh_ok 掩膜排除在「取峰」之外。
    base = max(5, n // 10)
    return {
        "t_ms": t_ms, "th": th, "te": te, "axis": axis, "fps": fps,
        "vh": vh_full,
        "th0": np.nanmedian(th[:base]), "te0": np.nanmedian(te[:base]),
        "rmse": rmse, "ok": okf, "n_bad": int(exp.sum()),
        "vh_ok": ~exp, "head_est": head_est,
    }


def diag_gain(s):
    """回归斜率口径的 VOR 增益 → (gain, r, n_pts)

    **不做离群剔除**：信号集中在脉冲那几帧，其余帧接近平坦，MAD 很小，
    离群剔除会把脉冲点本身当离群剔掉（实测把 r 从 0.986 打到 −0.23）。
    与已验证实现 `slope(yaw3d, res_x)` 完全一致：全程、不筛点。

    也不用固定时间窗：这些素材的头动含摆位段，加窗会截掉有效数据。
    """
    th = s["th"] - s["th0"]
    te = s["te"] - s["te0"]
    good = np.isfinite(th) & np.isfinite(te)
    x, y = th[good], te[good]
    if len(x) < 20 or x.std() == 0:
        return np.nan, np.nan, 0
    A = np.vstack([x, np.ones_like(x)]).T
    slope = float(np.linalg.lstsq(A, y, rcond=None)[0][0])
    r = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else np.nan
    return slope, r, int(len(x))


def diag_gain_vp(s, peak_frac=0.5, win_post_ms=60.0):
    """按 vHIT 临床定义算速度域 / 位置域增益 → (Gv, Gp, 窗口(ms, ms))

    Gv（速度域，临床标准）：
        取头速峰值附近窗口内，平均|眼速| / 平均|头速|
        窗口 = 从 |头速| 首次超过 peak_frac×峰值的帧，到峰值后 win_post_ms。
        对应「矫正扫视前的前庭眼反射慢相眼速」，不受位置累积偏移干扰。

    Gp（位置域，辅助）：
        同一窗口内，眼位置极差 / 头位置极差。
        ⚠️ 会把纠正性扫视的眼球位置偏移一起算进去 → 可造成假正常
        （外周前庭损伤时眼球末位置追到头的位置，Gp 看起来接近 1）。
        本批 60 段实测检出 0 个扫视，故 Gp≈Gv（r=0.993），仅作辅助展示。

    与 diag_gain（全程回归斜率）的区别：
        回归斜率用全段，含摆位段与脉冲后的平段，会把斜率拉低；
        实测同一片段 回归 0.94 vs Gv 1.20。临床应报 Gv。
    """
    t = np.asarray(s["t_ms"], float)
    th = np.asarray(s["th"], float) - s["th0"]
    te = np.asarray(s["te"], float) - s["te0"]
    vh = np.asarray(s["vh"], float)
    n = min(len(t), len(th), len(te), len(vh))
    if n < 30:
        return np.nan, np.nan, (np.nan, np.nan)
    t, th, te, vh = t[:n], th[:n], te[:n], vh[:n]

    ve = np.gradient(diag_clean(te, 9)) * float(s.get("fps") or 190.0)
    vha = np.abs(vh)
    pk = float(np.nanmax(vha))
    if not np.isfinite(pk) or pk <= 0:
        return np.nan, np.nan, (np.nan, np.nan)

    i_pk = int(np.nanargmax(vha))
    above = vha > peak_frac * pk
    i0 = int(np.argmax(above)) if above.any() else max(0, i_pk - 10)
    dt = float(t[1] - t[0]) if n > 1 else 5.0
    i1 = min(n - 1, i_pk + int(round(win_post_ms / dt)) if dt > 0 else n - 1)
    if i1 <= i0:
        return np.nan, np.nan, (np.nan, np.nan)

    # Gv：窗口内平均眼速 / 平均头速
    vh_w, ve_w = vha[i0:i1 + 1], np.abs(ve[i0:i1 + 1])
    m = np.isfinite(vh_w) & np.isfinite(ve_w)
    gv = (float(np.nanmean(ve_w[m]) / np.nanmean(vh_w[m]))
          if m.sum() > 5 and np.nanmean(vh_w[m]) > 0 else np.nan)

    # Gp：窗口内位置极差之比
    th_w, te_w = th[i0:i1 + 1], te[i0:i1 + 1]
    m2 = np.isfinite(th_w) & np.isfinite(te_w)
    if m2.sum() > 5:
        a_th = float(np.nanmax(th_w[m2]) - np.nanmin(th_w[m2]))
        a_te = float(np.nanmax(te_w[m2]) - np.nanmin(te_w[m2]))
        gp = a_te / a_th if a_th > 1e-3 else np.nan
    else:
        gp = np.nan

    return gv, gp, (float(t[i0]), float(t[i1]))


def diag_quality(s, r=None):
    """脉冲质量 —— 以**眼残差与头转角的相关系数 |r|** 为主判据。

    为什么不用生理区间：头转角取 3D 姿态欧拉角（与眼残差同源，见 build_diag_signals
    的说明），其幅度会包含头部摆位过程，中位可达 60–80°，超出 vHIT 脉冲的
    15–30°，所以「幅度/峰速落在生理区间」这类判据在这里不适用。

    真正决定这次测量可不可信的是：**眼残差是否真的跟着头动走**，即回归的 |r|。
    项目已验证的可用片段 |r| 中位 0.966，所以 0.8 是个合理的分界。
    """
    res = s["te"] - s["te0"]
    fin = np.isfinite(res)
    amp = float(np.nanmax(res) - np.nanmin(res)) if fin.any() else np.nan

    if r is None or not np.isfinite(r):
        return {"res_amp_deg": amp, "grade": "poor", "reason": "无法拟合"}
    ar = abs(r)
    if ar >= 0.8:
        grade, reason = "good", f"r={r:.2f}"
    elif ar >= 0.5:
        grade, reason = "fair", f"r={r:.2f}"
    else:
        grade, reason = "poor", f"r={r:.2f}（残差与头动不相关）"
    return {"res_amp_deg": amp, "grade": grade, "reason": reason}


def diag_eye_velocity(s, smooth_win=9):
    """几何口径的眼在眶内角速度（deg/s）—— **不要用于出图或报数**。

    s["te"] 来自几何残差，幅度 58–67px（≈100°），远超生理极限，
    求导后峰值可达 3000+ °/s。真实扫视速度一律走 `saccade_velocity()`。
    保留此函数只为对照诊断，主流程无调用点。
    """
    return np.gradient(diag_clean(s["te"], smooth_win)) * float(s["fps"])


# ── 扫视速度口径 ───────────────────────────────────────────────────
# 速度用 **Savitzky-Golay 微分滤波器**（一步求导），不是「先平滑再差分」。
# 两步法会二次压低曲率最大的部分。注入标定（已知波形 + 0.2px 抖动）：
#   80ms 平滑 + np.gradient → 只回收真值的 0.36–0.70；
#   30ms SG 微分（2 阶）    → 回收 0.76–0.96，噪声底约 10 °/s。
# 参考：Nyström & Holmqvist 2010, Behav Res Methods 42:188–204；
#       Behrens, MacKeben & Schröder-Preikschat 2010, Behav Res Methods 42:701–708。
SACC_SG_WIN_S = 0.030        # 按**时间**定窗，190/480fps 下等效
SACC_SG_ORDER = 2
SACC_THR_MIN = 60.0          # 眼速阈值下限 (°/s)，用于定「起点」
SACC_THR_LAMBDA = 4.0        # 自适应阈值 = λ × 噪声底
SACC_THR_LO_MIN = 30.0       # 滞回低阈下限 (°/s)，用于定「边界」
SACC_THR_LO_LAMBDA = 2.0
SACC_MIN_DUR_MS = 8.0        # 事件最短时长
SACC_MAX_DUR_MS = 200.0      # 事件最长时长
SACC_MERGE_GAP_MS = 30.0     # 同向相邻事件的最大间隔，超过则不合并
SACC_MIN_AMP_DEG = 1.0       # 事件最小位移幅度
SACC_HEAD_END_FRAC = 0.10    # 头动结束 = 头速回落到峰值的这一比例
R_EYE_MM = 12.0

# ── 脉冲充分性 ─────────────────────────────────────────────────────
# 商业 vHIT 软件（Otometrics / Interacoustics）默认剔除峰值头速过低的脉冲：
# 头动太慢时 VOR 未被充分激发，增益与矫正性扫视都不可靠。
# ⚠️ 门槛按半规管分档：水平 ≥150 °/s、垂直 ≥120 °/s。
#    依据 Curthoys et al. 2023（垂直管头动天然更慢，门槛本就该低）。
#    曾统一用 150：实测垂直管「不足」占比被高估 21 个百分点（94% vs 73%，
#    p8p9p11p21 子集 n=285）——把可用片段误判成不可用。
# 参见 Wittmeyer Cedervall et al. 2021, Front Neurol 12:692196（垂直管 vHIT
# 的增益随测试平面与记录装置位置系统性偏移，且明确以头速达标为纳入前提）。
HEAD_PEAK_MIN_DPS = 150.0           # 水平管最低峰值头速
HEAD_PEAK_MIN_DPS_VERTICAL = 120.0  # 垂直管最低峰值头速（更低）
HEAD_PEAK_GOOD_DPS = 300.0
HEAD_ONSET_DPS = 30.0       # 脉冲起始判据：从峰值往回，最后一个低于此值的样本


def _head_peak_min(canal):
    """该半规管对应的最低峰值头速（°/s）。

    垂直管（LA/LP/RA/RP，代码第 2 位是 A 或 P）用 120，水平管用 150。
    canal 为空/无法识别时退回水平管的 150（保守）。
    """
    c = str(canal or "").upper()
    if len(c) >= 2 and c[1] in ("A", "P"):
        return HEAD_PEAK_MIN_DPS_VERTICAL
    return HEAD_PEAK_MIN_DPS


def _sg_deriv(x, fps, win_s=SACC_SG_WIN_S, order=SACC_SG_ORDER):
    """Savitzky-Golay 微分滤波器：直接从多项式拟合的导数取速度。

    与「先 savgol 平滑位置、再 np.gradient」的区别在于只做一次算子，
    不会二次削弱峰值。窗口不足时退化为 np.gradient。
    """
    x = np.asarray(x, float)
    n = len(x)
    fps = float(fps or 190.0)
    w = int(round(win_s * fps)) | 1
    w = max(5, w)
    if n >= 5:
        w = min(w, (n // 2) * 2 - 1)
    if w <= order or n < 5:
        return np.gradient(x) * fps
    try:
        from scipy.signal import savgol_filter
        return savgol_filter(x, w, order, deriv=1, delta=1.0 / fps)
    except Exception:                                        # noqa: BLE001
        return np.gradient(x) * fps


def _eye_orbit_deg(clip_name, tracks, geo, side, col, source, method,
                   smooth_win=9, drift_win=0):
    """单眼「虹膜 − 眼角中点」投影到指定轴的角位置（度）。

    side: "l"/"r"（病人视角）；col: 0=x / 1=y。
    眼角随头刚性运动、不随眼动 → 相减后得到眼在眶内位移。

    **先各自平滑，再相减**：虹膜与眼角在整段都会同步移动 65–70px，
    直接相减会把两者的检测噪声全部留下（差值只有 2–3px，噪声占比高）。
    分别平滑后再减，可显著压低噪声，同时保留共模位移的抵消。

    **再去漂移**（drift_win > 0）：虹膜与眼角的关键点相对位置在整段内
    存在缓慢漂移（非眼动，来自检测偏差随头部姿态变化）。
    用长窗口滑动均值做高通，只保留脉冲频段。drift_win=0 关闭。

    无眼角 / 无标定 / 无虹膜轨迹时返回 None。
    """
    cr = load_corners(clip_name, source, method)
    cal = (geo or {}).get("cal") or {}
    mpx = cal.get("mm_per_px")
    if cr is None or not mpx or not np.isfinite(mpx):
        return None
    iris = tracks.get("left" if side == "l" else "right")
    if iris is None:
        return None
    ax = "x" if col == 0 else "y"
    need = [f"{side}_out_{ax}", f"{side}_in_{ax}"]
    if not all(c in cr.columns for c in need):
        return None
    n = min(len(iris), len(cr))
    mid = (cr[need[0]].to_numpy(float)[:n] + cr[need[1]].to_numpy(float)[:n]) / 2.0
    ir = np.asarray(iris, float)[:n, col]

    # 分别补插值 → 分别平滑 → 相减
    def _clean(v):
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        if ok.sum() < 20:
            return None
        idx = np.arange(len(v))
        v = np.interp(idx, idx[ok], v[ok])
        w = int(smooth_win or 1)
        if w > 1:
            v = (pd.Series(v).rolling(w, center=True, min_periods=1)
                 .mean().to_numpy())
        return v

    ic = _clean(ir)
    mc = _clean(mid)
    if ic is None or mc is None:
        return None
    # 符号约定：d 正 = 眼球朝「该轴正方向」转
    #   x 轴：图像 x 向右为正 —— 与 yaw「鼻尖转右为正」一致
    #   y 轴：图像 y **向下**为正，但 pitch「低头为正」也是向下，
    #         两者看似一致，实测却得到 r(头,眼)=+0.85（同向，违反 VOR）。
    #   实测 RL(x轴) r=-0.94（正确反向）、LP/RA(y轴) r=+0.8x（同向），
    #   说明 y 轴需再取反才能与 x 轴统一到「眼相对头反向」的判读口径。
    d = -(ic - mc)
    if col == 1:
        d = -d

    # 去漂移：减去长窗口滑动均值（高通）
    dw = int(drift_win or 0)
    # 窗口上限取序列长度的 1/3：再大时滚动均值会吃掉脉冲本身
    if dw > len(d) // 3:
        dw = len(d) // 3
    if dw > 1:
        trend = (pd.Series(d).rolling(dw, center=True, min_periods=1)
                 .mean().to_numpy())
        d = d - trend

    return np.degrees(d * float(mpx) / R_EYE_MM)


def saccade_velocity(clip_name, tracks, geo, fps, source="videos", smooth_win=9,
                     method="locotrack", drift_win=0, side_override=None):
    """扫视速度（deg/s）+ 眼在眶内角位置（deg）——**把头视为静止**。

    口径：虹膜 − 眼角中点 → 按半规管轴向投影 → mm_per_px 与 R_eye=12mm
    换算成角度 → SG 微分滤波求导。

    **只用同侧眼**（`L*` 管用病人左眼）：vHIT 判定的是被检侧半规管，
    同侧眼才是该管驱动的那只。曾试过双眼平均，实测反而把峰值稀释
    （两眼幅度比 1.3–1.8×、相关仅 0.70–0.90，平均后峰值降 10–28%），
    因为两眼的波形不完全同形，平均等于做了一次不等权重的低通。已撤销。

    **没有眼角数据时返回 None（不退回几何残差口径）**：几何残差的幅度是
    眼角法的 10 倍以上，求导后峰值可达 3000+ °/s，画出来是失真值。
    `-m locotrack` 与 `-m mediapipe` 都会写 `eye_corners.csv`；
    `cotracker_*` 不跟踪眼角，故无扫视速度曲线。

    返回 (t_ms, vel_deg_s, pos_deg, src) 或 None
    """
    canal = get_canal_of(clip_name)
    axis = CANAL_AXIS.get(canal, "yaw")
    col = 0 if axis == "yaw" else 1
    # side_override：强制指定眼别（"l"/"r"，病人视角），供双眼对照用
    side = side_override or ("l" if str(canal)[:1].upper() == "L" else "r")

    pos = _eye_orbit_deg(clip_name, tracks, geo, side, col, source, method,
                         smooth_win=smooth_win, drift_win=drift_win)
    if pos is None:
        return None
    # 去基线：去漂移后整段均值已在 0 附近，仍用前 10% 中位作为稳健起点
    base = max(5, len(pos) // 10)
    pos = pos - float(np.nanmedian(pos[:base]))

    vel = _sg_deriv(pos, fps)
    t = np.arange(len(pos)) / float(fps or 1.0) * 1000.0
    return t, vel, pos, "corners"


def vel_noise_floor(ve):
    """眼速信号的**观测起伏**（°/s）—— 用 MAD 稳健估计。

    这个量包含真实的小幅眼动（漂移、微扫视）与跟踪抖动两部分，
    所以它比纯白噪声底大 3–5 倍。**不要用它做检测阈值**：
    信号越大它越大，会把真扫视一起抬到阈值以下（实测垂直管因此整段漏检）。
    阈值请用 `vel_noise_white()`。
    """
    v = np.asarray(ve, float)
    v = v[np.isfinite(v)]
    if len(v) < 20:
        return np.nan
    med = np.median(v)
    return float(1.4826 * np.median(np.abs(v - med)))


def vel_noise_white(ve):
    """眼速的**白噪声底**（°/s）—— 由速度的一阶差分估计。

    慢变的真实眼动在差分里被消掉，剩下的主要是跟踪抖动。
    实测 locotrack 3.3–7.5 °/s、mediapipe 约 4 倍于此，跨片段稳定，
    适合作为 λ·σ 阈值里的 σ。
    """
    d = np.diff(np.asarray(ve, float))
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return np.nan
    return float(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2.0))


def head_impulse_grade(head_peak, canal=None):
    """脉冲充分性分级：充分 / 够用 / 不足。

    门槛按半规管分档（见 `_head_peak_min`）：**水平 150、垂直 120 °/s**。
    头动太慢时 VOR 未被充分激发，增益会系统性偏低、矫正性扫视也可能
    根本不出现。

    实测全量 448 片段：垂直管（n=241）峰值头速中位 118 °/s、水平管
    （n=207）中位 1000 °/s。统一按 150 判时垂直管 63% 不足；改按 120 判
    会明显下降（p8p9p11p21 子集实测 94% → 73%）——
    **这是垂直管扫视「效果差」的首要原因，属采集端问题，算法无法弥补。**

    canal 为空时退回水平管的 150（保守）。
    """
    if not np.isfinite(head_peak):
        return "n/a"
    if head_peak >= HEAD_PEAK_GOOD_DPS:
        return "充分"
    if head_peak >= _head_peak_min(canal):
        return "够用"
    return "不足"


def clip_reliability(head_grade, r, eye_snr, min_dps=None):
    """综合可信度 good / fair / poor + 扣分原因。

    三个维度取最差：① 脉冲充分性（采集端）② 增益相关性 |r| ③ 眼速信噪比。
    分开放的原因：垂直管大量片段栽在 ① 上，这不是跟踪或算法的问题，
    换算法救不回来，只有重拍才有效。

    min_dps：该半规管的脉冲门槛，仅用于把阈值写进扣分原因（文本正确性）。
    """
    score, flags = 2, []
    if head_grade == "不足":
        score = 0
        thr = HEAD_PEAK_MIN_DPS if min_dps is None else float(min_dps)
        flags.append(f"脉冲<{thr:.0f}°/s")
    elif head_grade == "够用":
        score = min(score, 1)
    if np.isfinite(r):
        if abs(r) < 0.5:
            score = 0
            flags.append(f"|r|={abs(r):.2f}")
        elif abs(r) < 0.8:
            score = min(score, 1)
    if np.isfinite(eye_snr):
        if eye_snr < 4:
            score = 0
            flags.append(f"眼速SNR={eye_snr:.1f}")
        elif eye_snr < 6:
            score = min(score, 1)
    return {2: "good", 1: "fair", 0: "poor"}[score], ("；".join(flags) or "—")


def head_motion_onset(t_ms, vh, thr=HEAD_ONSET_DPS):
    """头动脉冲起始时刻（ms）：**从峰值往回**找最后一个 |头速| < thr 的样本。

    扫视潜伏期在临床上是相对**脉冲起始**计量的，不是相对片段起点。
    本项目的片段起点通常早于脉冲 100–300 ms，不校正会把潜伏期系统性高估。

    为什么必须「往回找」而不是「向前找第一个超阈」：
    片段开头普遍有 20–40 °/s 的摆位漂移，向前找会在首帧就触发、起点永远是 0；
    而用「峰值的一个比例」当阈值，强脉冲（>1000 °/s）的 20% 已到 400 °/s，
    起点会被推到脉冲中段，潜伏期算出来是负数（实测 RL 两个片段 −44/−68 ms）。

    全程都高于阈值 → 脉冲早于片段开始，返回 NaN，不要伪造 0。
    """
    t = np.asarray(t_ms, float)
    a = np.abs(np.asarray(vh, float))
    if not np.isfinite(a).any():
        return np.nan
    i_pk = int(np.nanargmax(np.where(np.isfinite(a), a, -np.inf)))
    below = [i for i in range(i_pk, -1, -1) if np.isfinite(a[i]) and a[i] < thr]
    if not below:
        return np.nan
    i0 = below[0] + 1
    return float(t[i0]) if i0 <= i_pk else np.nan


def head_motion_end(t_ms, vh, frac=SACC_HEAD_END_FRAC):
    """头动结束时刻（ms）：头速峰值之后首次回落到 frac×峰值。

    covert/overt 的临床定义是「扫视发生在头还在动 / 头已停下」，
    不是固定时刻。实测本批素材头动结束在 27–273 ms（中位 197 ms），
    固定 200 ms 会双向误判，故改用头速回落判定。
    """
    t = np.asarray(t_ms, float)
    v = np.asarray(vh, float)
    ok = np.isfinite(v)
    if ok.sum() < 20:
        return np.nan
    i_pk = int(np.nanargmax(np.where(ok, np.abs(v), -np.inf)))
    pk = abs(v[i_pk])
    if not np.isfinite(pk) or pk <= 0:
        return np.nan
    below = np.where(ok[i_pk:] & (np.abs(v[i_pk:]) < frac * pk))[0]
    return float(t[i_pk + below[0]]) if len(below) else np.nan


HEAD_END_HOLD_MS = 15.0     # 头动结束须连续低于阈值的时长（ms）


def head_motion_end_idx(t_ms, vh, frac=SACC_HEAD_END_FRAC,
                        floor=HEAD_ONSET_DPS, hold_ms=HEAD_END_HOLD_MS):
    """头动结束的帧下标：从 |vh| 峰值向后，首次 |vh| < max(frac×峰值, floor)
    且连续 ≥ hold_ms 低于阈值。

    取代旧实现 `nanargmin(vh_curve)`（画“头速最低点”竖线）——旧法不严密：
      · 会被脉冲前的基线漂移带走：389 段里 45 段（11.6%）线落在头动开始之前，
        例 LL_negative_p1_7：t=0 处 vh=−33°/s（初始漂移）而峰值 330°/s 在 195 ms；
      · 即便限制在峰值之后，argmin 也常落在噪声里（p1_7 段后最小只有 −10°/s）。
    与 `head_motion_end`（峰值后首次 < frac×峰值、无持续要求）相比：
      加 floor 绝对噪声底（避免低峰片段阈值低于噪声、永远判不出）与 hold 持续时长
      （避免瞬时穿越阈值即被当结束）。判不出（如脉冲被片段截断）返回 None。
    """
    t = np.asarray(t_ms, float)
    v = np.asarray(vh, float)
    ok = np.isfinite(v)
    if ok.sum() < 20:
        return None
    i_pk = int(np.nanargmax(np.where(ok, np.abs(v), -np.inf)))
    pk = abs(v[i_pk])
    if not np.isfinite(pk) or pk <= 0:
        return None
    thr = max(frac * pk, float(floor))
    below = ok & (np.abs(v) < thr)
    i, n = i_pk, len(v)
    while i < n:
        if not below[i]:
            i += 1
            continue
        j = i
        while j < n and below[j]:
            j += 1
        if (t[j - 1] - t[i]) >= hold_ms or j >= n:
            return int(i)
        i = j
    return None


def diag_saccades(t_ms, ve, pos_deg=None, thresh=None, t_head_end=None,
                  t_head_onset=None):
    """代偿扫视事件：眼速超阈、且满足时长/幅度门限的连续帧段。

    ⚠️ `ve` 必须来自 `saccade_velocity()`（虹膜 − 眼角中点）。
    曾经这里自己用 `np.gradient(s["te"])*fps` 求导，而 `te` 是几何残差口径，
    幅度放大十几倍 → 几乎整段都超阈值（实测 0–400 ms 全被标成扫视）。

    三重门限（缺一不可）：
      ① 眼速 > max(60, 4σ)  —— 噪声自适应（Engbert & Kliegl 2003 的 λ·σ）
      ② 时长 8–200 ms        —— 低于 8 ms 是噪声毛刺，高于 200 ms 不是扫视
      ③ 位移 ≥ 1.0°          —— 亚度级起伏在本分辨率下不可信
    垂直管的眼动幅度只有水平管的约一半（实测 4.0° vs 7.1°），峰值也更低，
    只靠眼速阈值会把噪声当扫视；位移门限是区分二者的关键。

    返回 (events, kind, thr)
      events: list[dict(start, end, dur, amp, peak)]
      kind: covert / overt / covert+overt / none / n/a
    """
    t = np.asarray(t_ms, float)
    ve = np.asarray(ve, float)
    # 允许不传这两个时刻（velocity 产物就不传）：None 会炸 np.isfinite
    t_head_end = np.nan if t_head_end is None else float(t_head_end)
    t_head_onset = np.nan if t_head_onset is None else float(t_head_onset)
    nz = vel_noise_white(ve)          # 阈值用**白噪声底**，不用观测起伏
    if thresh is None:
        thresh = (max(SACC_THR_MIN, SACC_THR_LAMBDA * nz)
                  if np.isfinite(nz) else SACC_THR_MIN)
    # 滞回：高阈定「起点」，低阈定「边界」。
    # 只用一个高阈会把事件裁成尖端几帧（垂直管峰值仅略高于阈值时，
    # 时长不足 8ms 被门限丢掉，实测 LA 就整段漏检）。
    thr_lo = (max(SACC_THR_LO_MIN, SACC_THR_LO_LAMBDA * nz)
              if np.isfinite(nz) else SACC_THR_LO_MIN)
    thr_lo = min(thr_lo, thresh)

    on = np.where(np.isfinite(ve) & (np.abs(ve) > thresh))[0]
    if len(on) == 0:
        return [], "none", thresh

    # 先按高阈聚段，再向两侧扩展到低阈
    groups, cur = [], [on[0]]
    for i in on[1:]:
        if i - cur[-1] <= 3:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)

    n = len(ve)
    ext = []
    for g in groups:
        a, b = g[0], g[-1]
        while a > 0 and np.isfinite(ve[a - 1]) and abs(ve[a - 1]) > thr_lo:
            a -= 1
        while b < n - 1 and np.isfinite(ve[b + 1]) and abs(ve[b + 1]) > thr_lo:
            b += 1
        ext.append((a, b))

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    p = np.asarray(pos_deg, float) if pos_deg is not None else None

    # ① 并集：高阈的多个峰常常扩展到同一段低阈边界，会产生**完全重复**的区间
    #    （实测 RA_negative_p3_26 因此把 5 段报成 9 段）。先排序取并集。
    ext.sort()
    uni = []
    for a, b in ext:
        if uni and a <= uni[-1][1]:
            uni[-1] = (uni[-1][0], max(uni[-1][1], b))
        else:
            uni.append((a, b))
    ext = uni

    # ② 同向合并：一次 5° 的连续台阶若被阈值切成 3 段（垂直管常见，因为台阶速度
    #    只有 ~50 °/s、与阈值同量级），会把「一次扫视」误报成「三次」。
    #    判据：间隔 ≤ 30 ms，两侧位移同向，且间隔内没有反向位移。
    if p is not None and len(ext) > 1:
        merged = [ext[0]]
        for a, b in ext[1:]:
            pa, pb = merged[-1]
            gap_ms = t[a] - t[pb]
            d_prev = p[pb] - p[pa]
            d_next = p[b] - p[a]
            d_gap = p[a] - p[pb]
            same = (np.sign(d_prev) == np.sign(d_next)) and (d_gap * d_prev >= 0)
            if gap_ms <= SACC_MERGE_GAP_MS and same:
                merged[-1] = (pa, b)
            else:
                merged.append((a, b))
        ext = merged

    ev = []
    for a, b in ext:
        dur = t[b] - t[a] + dt
        if not (SACC_MIN_DUR_MS <= dur <= SACC_MAX_DUR_MS):
            continue
        amp = np.nan
        if p is not None and len(p) > b:
            amp = float(p[b] - p[a])
            if abs(amp) < SACC_MIN_AMP_DEG:
                continue
        ev.append({"start": float(t[a]), "end": float(t[b]),
                   "dur": float(dur), "amp": amp,
                   "peak": float(np.nanmax(np.abs(ve[a:b + 1])))})
    if not ev:
        return [], "none", thresh
    # 分类：脉冲起始之前的事件不是代偿扫视（是自发眼动），单列「前脉冲」，
    # 不计入 sacc_n，也不参与 covert/overt 判定。
    for e in ev:
        if np.isfinite(t_head_onset) and e["start"] < t_head_onset:
            e["kind"] = "前脉冲"
        elif not np.isfinite(t_head_end):
            e["kind"] = "n/a"
        else:
            e["kind"] = "covert" if e["start"] < t_head_end else "overt"
    kinds = {e["kind"] for e in ev} - {"前脉冲", "n/a"}
    if not kinds:
        kind = "无（仅前脉冲）" if ev else "none"
    elif len(kinds) == 1:
        kind = kinds.pop()
    else:
        kind = "covert+overt"
    return ev, kind, thresh


def flag_head_contaminated(events, t, vh, frac_thr=0.5):
    """把「落在头速高位段内」的事件标成「疑头动」。

    为什么需要：`虹膜 − 眼角中点` 的导数里含大量头动成分（高增益片段
    vd ≈ α·vh，α 可达 0.99）。事件若整个落在头动主段内，很可能只是
    「眼随头动」而不是扫视。标出来而不是直接删掉，是为了让读者自己看
    ② 位置面板有没有独立台阶。

    frac_thr：事件窗口内 |头速| > 50% 峰值的帧占比阈值。
    返回被标记的事件数。
    """
    t = np.asarray(t, float)
    v = np.asarray(vh, float)
    if not (np.isfinite(v).any() and len(events)):
        return 0
    pk = float(np.nanmax(np.abs(v)))
    if pk <= 0:
        return 0
    n = 0
    for e in events:
        m = (t >= e["start"]) & (t <= e["end"])
        if not m.any():
            continue
        frac = float(np.mean(np.abs(v[m]) > 0.5 * pk))
        e["head_frac"] = frac
        if frac >= frac_thr and e.get("kind") in ("covert", "overt"):
            e["kind"] = "疑头动"
            n += 1
    return n


def _robust_alpha(vh, vd, frac=0.20, abs_floor=30.0, iters=2):
    """稳健估计 vd ≈ α·vh 的斜率 α（去 VOR 用）。

    只取 |头速| 足够大的样本（头动主段），再用 3σ 迭代剔除异常点——
    扫视本身也是异常点，不剔掉会把 α 拉偏。
    返回 NaN 表示样本不足（头动太弱，无法定标），调用方应退回 α=0。
    """
    x = np.asarray(vh, float)
    y = np.asarray(vd, float)
    if not (np.isfinite(x).any() and np.isfinite(y).any()):
        return np.nan
    thr = max(abs_floor, frac * np.nanmax(np.abs(x)))
    m = np.isfinite(x) & np.isfinite(y) & (np.abs(x) > thr)
    if m.sum() < 30:
        return np.nan
    xs, ys = x[m], y[m]
    a = float(np.dot(xs, ys) / np.dot(xs, xs)) if np.dot(xs, xs) > 0 else np.nan
    if not np.isfinite(a):
        return np.nan
    for _ in range(iters):
        rr = ys - a * xs
        s = 1.4826 * np.median(np.abs(rr - np.median(rr)))
        if not np.isfinite(s) or s <= 0:
            break
        keep = np.abs(rr - np.median(rr)) < 3.0 * s
        if keep.sum() < 30:
            break
        xs, ys = xs[keep], ys[keep]
        a = float(np.dot(xs, ys) / np.dot(xs, xs))
    return a


def desaccade(vh, vd):
    """去掉 VOR 成分：resid = vd − α·vh。

    为什么必须做：`虹膜 − 眼角中点` 的导数里**主要是头动**（实测高增益片段
    α≈0.99，眼速曲线几乎与头速重合）。直接在 vd 上卡阈值，检出的就是头动斜坡
    本身。减掉 α·vh 后剩下的才是扫视。

    α 自动吸收两路信号的尺度差，不需要额外标定；α 接近 0（增益极低）时
    resid ≈ vd，行为与不做去扫视一致。
    """
    alpha = _robust_alpha(vh, vd)
    if not np.isfinite(alpha):
        return np.asarray(vd, float).copy(), np.nan
    return np.asarray(vd, float) - alpha * np.asarray(vh, float), alpha


# ═══════════════════════════════════════════════════════════════════
# 追踪点坐标零相位平滑（2026-12-28）——屏蔽「瞳孔不动但追踪点帧间浮动」
# ═══════════════════════════════════════════════════════════════════
# 现象：瞳孔已静止时，虹膜/眼角跟踪点仍因帧间画质差异浮动（帧间中位 ~0.2–0.4px，
#   眼位噪声 σ≈0.21°）；求导后还会进速度/幅度/增益/双眼一致性。
# 方案：对追踪坐标（虹膜 x/y、眼角 x/y）做零相位 Savitzky-Golay（不平移相位、不改时序）：
#   窗 7 帧（≈37 ms@190fps）、3 阶多项式。实测 22 片段/44 眼（works/temp/_exp_smooth_eval.py）：
#     · 静止段眼位噪声 σ：0.206° → 0.055°（×0.25）；帧间步长 0.217→0.093 °/帧
#     · 眼动幅度保留 96.3%（中位，最小 0.90）——原幅度含噪声极值，去掉更接近真值
#     · 峰值眼速保留 98.1%（中位，最小 0.87）；corr(头,眼) 变化 < 0.01
#   注意：SG 只削高频，不削 20–100 ms 的脉冲/扫视形态；不要换成大窗滑动均值（会抹平峰值）。
# 环境变量 IHIT_TRACK_SMOOTH：sg7_3（默认）/ sg9_3 / sg7_2 / med3_sg7 / off（回原口径）
TRACK_SMOOTH_DEFAULT = "sg7_3"
_TRACK_SMOOTH_PRESETS = {"sg7_3": (7, 3), "sg9_3": (9, 3), "sg7_2": (7, 2)}


def track_smooth_kind():
    k = str(os.environ.get("IHIT_TRACK_SMOOTH", "") or "").strip().lower()
    return k or TRACK_SMOOTH_DEFAULT


def smooth_track_1d(a, kind=None):
    """1D 追踪坐标零相位平滑（NaN 原位保留，不跨缺口造数）。kind 缺省读环境/默认。"""
    v = np.asarray(a, float)
    n = v.size
    if n < 5:
        return v.copy()
    kind = str(kind or track_smooth_kind()).strip().lower()
    if kind in ("off", "none", "0", ""):
        return v.copy()
    bad = ~np.isfinite(v)
    if bad.all():
        return v.copy()
    b = v.copy()
    if bad.any():
        idx = np.arange(n)
        b = np.interp(idx, idx[~bad], b[~bad])
    w_max = n if n % 2 else n - 1
    if kind == "med3_sg7":
        try:
            from scipy.ndimage import median_filter
            b = median_filter(b, size=3, mode="nearest")
        except Exception:                                    # noqa: BLE001
            pass
        w, order = 7, 3
    else:
        w, order = _TRACK_SMOOTH_PRESETS.get(
            kind, _TRACK_SMOOTH_PRESETS[TRACK_SMOOTH_DEFAULT])
    w = min(w_max, w | 1)
    if w >= 5 and w > order:
        try:
            from scipy.signal import savgol_filter
            b = savgol_filter(b, w, order, mode="interp")
        except Exception:                                    # noqa: BLE001
            k = w // 2
            pad = np.pad(b, (k, k), mode="edge")
            b = np.convolve(pad, np.ones(w) / w, mode="valid")
    if bad.any():
        b[bad] = np.nan
    return b


def smooth_track_xy(x, y=None, kind=None):
    """2D 轨迹逐坐标平滑：传 (n,2) 返回 (n,2)；传 (x, y) 返回 (x_s, y_s)。"""
    if y is None:
        arr = np.asarray(x, float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            return arr.copy()
        k = kind or track_smooth_kind()
        return np.stack([smooth_track_1d(arr[:, 0], k),
                         smooth_track_1d(arr[:, 1], k)], 1)
    return smooth_track_1d(x, kind), smooth_track_1d(y, kind)


def track_trajectory(clip_name, source="videos", method="locotrack",
                     side=None, smooth=None):
    """总体追踪轨迹：瞳孔在「眼眶归一化坐标」中的逐帧位置。

    为什么用眼眶归一化：
      眼角长在头骨上、不随眼球转动。以内外眼角中点作原点、眼角距作尺度，
      头的前后左右移动与远近变化都被抵消，剩下的就是**眼球相对眼眶的运动**。
      这是判断「瞳孔到底跟不跟头动」最直接的可视化。

    返回 (P, tt, side, span_x, span_y) 或 None
      P     : (n,2) 归一化坐标，单位 = 眼角距百分比（%）
      tt    : (n,) 对应时间 ms
      span  : 两个方向的跨度（% 眼角距）
    """
    cr = load_corners(clip_name, source, method)
    if cr is None:
        return None
    nose, leye, reye, qq, meta = load_features(
        os.path.join("results", "features", source, method))
    if side is None:
        canal = get_canal_of(clip_name)
        side = "l" if str(canal)[:1].upper() == "L" else "r"
    raw = (leye if side == "l" else reye).get(clip_name)
    if raw is None:
        return None
    try:
        iris = np.asarray(raw, float)
        if iris.ndim != 2 or iris.shape[1] != 2:
            return None
    except (ValueError, TypeError):
        # load_features 把 ok=0 的帧记作 None → 直接 np.asarray 会因「不规则嵌套」抛异常；
        # 与主项目同步（2026-12-28）：逐项转 NaN 行。
        try:
            iris = np.array([[np.nan, np.nan] if v is None else v for v in raw], dtype=float)
        except Exception:                                    # noqa: BLE001
            return None


    xo = cr[f"{side}_out_x"].to_numpy(float)
    yo = cr[f"{side}_out_y"].to_numpy(float)
    xi = cr[f"{side}_in_x"].to_numpy(float)
    yi = cr[f"{side}_in_y"].to_numpy(float)
    n = min(len(cr), len(iris))
    if n < 20:
        return None
    # 2026-12-28：先对追踪坐标做零相位平滑（SG 7 帧/3 阶），屏蔽瞳孔静止时的帧间浮动；
    # IHIT_TRACK_SMOOTH=off 可关闭（回到原口径）。NaN 原位保留。
    # smooth=None 用默认（env/默认 SG7）；smooth="off" 关平滑（扫视检测等需要未平滑轨迹时用）
    _sk = (smooth if smooth is not None else track_smooth_kind())
    iris_s = smooth_track_xy(iris[:n], kind=_sk)
    xo_s, yo_s = smooth_track_xy(xo[:n], yo[:n], kind=_sk)
    xi_s, yi_s = smooth_track_xy(xi[:n], yi[:n], kind=_sk)
    mid_x = (xo_s + xi_s) / 2.0
    mid_y = (yo_s + yi_s) / 2.0
    L = np.hypot(xo_s - xi_s, yo_s - yi_s)
    ok = np.isfinite(L) & (L > 5)
    if ok.sum() < 20:
        return None
    # 归一化：位移 ÷ 眼角距，单位换成百分比
    px = (iris_s[:, 0] - mid_x) / L * 100.0
    # 图像 y 向下为正；取反使「眼球向上 = 正值」，与解剖表述一致
    py = -(iris_s[:, 1] - mid_y) / L * 100.0
    px[~ok] = np.nan
    py[~ok] = np.nan

    # 与诊断信号同一时间轴（geo 由外部传入更准，缺失时退回默认时长）
    try:
        _geo = load_geometry(clip_name, source, method)
        s = build_diag_signals(clip_name, _geo, 190.0)
        tt = (np.asarray(s["t_ms"], float)[:n] if s is not None
              else np.arange(n) * 1000.0 / 190.0)
    except Exception:                                        # noqa: BLE001
        tt = np.arange(n) * 1000.0 / 190.0
    if len(tt) < n:
        tt = np.concatenate([tt, np.full(n - len(tt), np.nan)])

    fin = np.isfinite(px) & np.isfinite(py)
    if fin.sum() < 20:
        return None
    span_x = float(np.nanmax(px[fin]) - np.nanmin(px[fin]))
    span_y = float(np.nanmax(py[fin]) - np.nanmin(py[fin]))
    return (np.stack([px, py], 1), tt, side, span_x, span_y)


def orbit_eye_deg(clip_name, side, source="videos", method="locotrack",
                   r_eye_mm=12.5, canthal_mm=30.0, plane_factor=1.0,
                   axis="yaw", smooth=None):
    """由眶内位移换算眼球转角（度），**保留符号**。

    只取与测试轴对应的那个分量（yaw→水平 x，pitch→垂直 y），
    因为斜向平面（LARP/RALP）的眼动含扭转分量，二维无法测到；
    用模长会把不可测的扭转当成主成分。

    位移(mm) = pct/100 × 眼角距(mm)
    转角 θ  = sign · arcsin(|位移| / 眼球半径)
    再乘平面校正系数（见 vor_standalone.PLANE_CALIBRATION）

    返回 (deg, t_ms) 或 None
    """
    tj = track_trajectory(clip_name, source, method, side=side, smooth=smooth)
    if tj is None:
        return None
    P, tt, _sd, _sx, _sy = tj
    col = 0 if axis == "yaw" else 1
    pct = P[:, col]
    base = max(5, len(pct) // 10)
    if np.isfinite(pct[:base]).any():
        pct = pct - float(np.nanmedian(pct[:base]))
    out = np.full(len(pct), np.nan)
    for k in range(len(pct)):
        v = pct[k]
        if not np.isfinite(v):
            continue
        mag = abs(v) / 100.0 * canthal_mm
        mag = min(mag, r_eye_mm * 0.999)
        theta = np.degrees(np.arcsin(mag / r_eye_mm))
        out[k] = np.sign(v) * theta * plane_factor
    return out, tt


# 单帧姿态突变阈值（度/帧）。190fps 下 600°/s 的猛甩也只有 3.2°/帧，
# 超过 4°/帧只能是 3D 求解跳到别的解分支，不是真实运动。
POSE_JUMP_THR = 4.0
# 重投影误差提示阈值（像素）。实测四病人中位 2.1–10.3px，病例13 全线 ~24px。
RMSE_WARN_PX = 12.0



def make_diagnostic(source, clip_name, tracks, save_path, fps=190.0, geo=None,
                    times=None, smooth_win=9, src_tag="videos",
                    method="locotrack"):
    """三面板：① 速度(°/s) ② 位置(°) ③ 轨迹叠加。

    V 为 visualize_features 模块（复用其中的常量与工具函数）。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    setup_plot_font(verbose=False)
    # 主题：默认白底（印刷/投稿友好）。DIAG_THEME=dark 可切回深色。
    _dark = os.environ.get("DIAG_THEME", "light").strip().lower() == "dark"
    if _dark:
        bg, fg = "#0f1115", "#e8e8e8"
        c_spine, c_grid, c_axis, c_note = "#3a3f47", "#6b7280", "#6b7280", "#9ca3af"
        band_alpha = 0.16
        # 病人左眼=绿、病人右眼=红（与图例文案一致；此前 c_r 误用蓝色）
        c_head, c_l, c_r = "#f59e0b", "#22c55e", "#ef4444"
        c_sacc = "#facc15"
    else:
        bg, fg = "#ffffff", "#1f2937"
        c_spine, c_grid, c_axis, c_note = "#d1d5db", "#e5e7eb", "#9ca3af", "#6b7280"
        band_alpha = 0.20
        # 白底上要压深一档，否则琥珀/绿在浅色上发虚
        c_head, c_l, c_r = "#d97706", "#16a34a", "#dc2626"
        # 扫视用高饱和亮黄：头部是深橙，靠明度差分开，同科色也不糊
        c_sacc = "#facc15"

    s = build_diag_signals(clip_name, geo, fps) if geo is not None else None
    if s is None:
        return False, {"clip_name": clip_name, "method": method}

    canal = get_canal_of(clip_name)
    axis = CANAL_AXIS.get(canal, "yaw")
    side_key = "x" if axis == "yaw" else "y"

    t = np.asarray(s["t_ms"], float)
    n = len(t)
    th = np.asarray(s["th"], float) - s["th0"]
    vh = np.asarray(s["vh"], float)
    _t_on0 = head_motion_onset(t, vh)

    # 以「头动主方向」为正向：位移最大处为负则整段取反，头、眼、速度共用同一符号，
    # 保证相对关系（代偿与否）不受甩头方向影响。
    if np.isfinite(th).any():
        _kk = int(np.nanargmax(np.abs(th)))
        sign = 1.0 if th[_kk] >= 0 else -1.0
    else:
        sign = 1.0
    th = th * sign
    vh = vh * sign

    # ── 眼位：双眼各一条曲线 ──────────────────────────────────────
    # 左右眼命名一律按**病人视角**（生理位置），不是图像方位：
    #   eye_l_*_deg  = 病人左眼（图像右，MediaPipe 473）
    #   eye_r_*_deg  = 病人右眼（图像左，MediaPipe 468）
    # 该映射由 extract_features 的 PATIENT_LEFT_LM=473 完成，
    # 并已用 left_eye.csv 的 x 坐标比 right_eye.csv 大 136px 验证（60/60 段）。
    #
    # 口径（环境变量 DIAG_EYE）：
    #   corner（默认）→ 眼角法（虹膜 − 眼角中点），信号弱但幅度符合生理
    #   e1           → 3D 残差取反（与头镜像，vHIT 惯例）
    #   e1f          → 3D 残差原样（与头重合，便于直接比幅度）
    _eye_mode = os.environ.get("DIAG_EYE", "corner").strip().lower()

    # 主判读眼：按半规管侧别取同侧眼（L* 管看病人左眼，R* 管看病人右眼）
    _primary = "l" if str(canal)[:1].upper() == "L" else "r"

    eye_pos_l = np.full(n, np.nan)
    eye_vel_l = np.full(n, np.nan)
    # 轻处理轨迹（orbit 模式下填充），供扫视检测；其它口径保持 None
    _raw_orb = {"l": None, "r": None}
    eye_pos_r = np.full(n, np.nan)
    eye_vel_r = np.full(n, np.nan)
    eye_snr = np.nan

    if _eye_mode == "orbit":
        # 轨道归一化 + 平面校正：唯一与金标准可比的眼动口径
        # 平面判定用初始 yaw（与 vor_standalone 同一规则）
        try:
            from vor_standalone import (PLANE_CALIBRATION,
                                        PLANE_CALIBRATION_ENABLED,
                                        PLANE_YAW_THR)
        except Exception:                                # noqa: BLE001
            PLANE_CALIBRATION, PLANE_CALIBRATION_ENABLED = {}, False
            PLANE_YAW_THR = 20.0
        _yaw = (np.asarray(geo["pose"]["yaw_deg"], float)
                if geo is not None and "pose" in geo else np.full(n, np.nan))
        _n0 = max(5, min(len(_yaw), n) // 10)
        _yi = float(np.nanmedian(_yaw[:_n0])) if np.isfinite(_yaw[:_n0]).any() \
            else 0.0
        # 平面判定：**以半规管方向为准**，yaw 只作兜底。
        # 水平管的平面与初始朝向无关：LL/RL 一定在 LAT 平面。
        # 早先只用 yaw 阈值，把「初始左偏 >20°」的水平管片段误判成 LARP，
        # 于是 _psign 取了 −1，眼曲线被整体翻反（LL_positive_p14_30 即此例：
        # 标题写「平面 LARP」而管的实际平面是 LAT，眼与头反向）。
        # 这样也与 validate_shape_multi / _fit_plane / direction_avg_vel 的 PLANE 表一致。
        _CANAL_PLANE = {"LA": "LARP", "RP": "LARP",
                        "RA": "RALP", "LP": "RALP",
                        "LL": "LAT", "RL": "LAT"}
        _plane = _CANAL_PLANE.get(str(canal).upper())
        if _plane is None:
            if _yi <= -PLANE_YAW_THR:
                _plane = "LARP"
            elif _yi >= PLANE_YAW_THR:
                _plane = "RALP"
            else:
                _plane = "LAT"
        _pf = (PLANE_CALIBRATION.get(_plane, 1.0)
               if PLANE_CALIBRATION_ENABLED else 1.0)
        # 分平面符号：垂直/斜向管的眼动垂直分量方向随平面翻转，
        # 统一 pitch 符号会让 LARP/RALP 与金标准反号（四病人实测 22/24 证实）
        _psign = {"LAT": 1.0, "LARP": -1.0, "RALP": -1.0}.get(_plane, 1.0)
        _dirplane = (_plane, _pf)
        # 保留轻处理后的眶内轨迹（未做 9 帧平滑），供扫视检测用：
        # 绘图用的 eye_vel_* 经过两次 9 帧平滑（≈47ms）再求导，
        # 20–30ms 的扫视会被整段抹平，检测不出来。
        for _side, _dstp in (("l", eye_pos_l), ("r", eye_pos_r)):
            r = orbit_eye_deg(clip_name, _side, src_tag, method,
                              plane_factor=_pf, axis=axis)
            # 2026-12-28：眼位/眼速用平滑轨迹；扫视检测的 _raw_orb 仍用未平滑轨迹
            # （否则噪声底变低，扫视段数会漂移）
            _r_raw = None
            if str(track_smooth_kind()) not in ("off", "none", "0", ""):
                try:
                    _r_raw = orbit_eye_deg(clip_name, _side, src_tag, method,
                                           plane_factor=_pf, axis=axis, smooth="off")
                except Exception:                            # noqa: BLE001
                    _r_raw = None
            if r is None:
                continue
            a, _tt = r
            a_raw = np.asarray(_r_raw[0], float) if _r_raw is not None else a
            m = min(len(a), n)
            # 眶内位移是**代偿方向**（与头相反）：
            #   头向右 (+)，眼相对眼眶向左 (−)。
            # 「各自方向为正」要把眼翻到与头同向，故乘 −sign。
            # 这样两条曲线都向上，斜率即为增益（正值）。
            _flip = -sign * _psign
            _dstp[:m] = a[:m] * _flip
            # 存**未乘平面系数**的轨迹：扫视判据是「眼速明显高于头速」，
            # 属于物理比较，平面系数只是增益标定乘子（LAT 0.39/RALP 0.36），
            # 乘进去会把眼速整体压低 2.6–2.8 倍，使阈值失效。
            _raw_orb[_side] = (a_raw[:m] / _pf * _flip).copy() if _pf else \
                (a_raw[:m] * _flip).copy()
            v = np.gradient(diag_clean(a, smooth_win)) * float(fps)
            (_dst := (eye_vel_l if _side == "l" else eye_vel_r))
            _dst[:m] = diag_clean(v, smooth_win)[:m] * _flip
        sv = None
        no_corner_note = not np.isfinite(eye_pos_l).any() and \
            not np.isfinite(eye_pos_r).any()
    elif _eye_mode in ("e1", "e1f") and geo is not None and "eye" in geo:
        ey = geo["eye"]
        _signflip = -1.0 if _eye_mode == "e1" else 1.0
        _got = False
        for _side, _dstp, _dstv in (("l", eye_pos_l, eye_vel_l),
                                    ("r", eye_pos_r, eye_vel_r)):
            k_pos = f"eye_{_side}_deg_{side_key}"
            k_vel = f"eye_{_side}_deg_{side_key}_rate"
            if k_pos not in ey.columns:
                continue
            a = ey[k_pos].to_numpy(float)
            m = min(len(a), n)
            base = max(5, n // 10)
            a = a - float(np.nanmedian(a[:base]))
            _dstp[:m] = a[:m] * sign * _signflip
            if k_vel in ey.columns:
                v = ey[k_vel].to_numpy(float)
                mv = min(len(v), n)
                _dstv[:mv] = v[:mv] * sign * _signflip
            else:
                v = np.gradient(diag_clean(a, smooth_win)) * float(fps)
                _dstv[:m] = diag_clean(v, smooth_win)[:m] * sign * _signflip
            if _side == _primary:
                _d2 = np.abs(np.diff(diag_clean(a, smooth_win), 2))
                _jit = float(np.nanmedian(_d2)) if len(_d2) else np.nan
                _rng = float(np.nanmax(a) - np.nanmin(a))
                if np.isfinite(_jit) and _jit > 1e-9:
                    eye_snr = _rng / _jit
            _got = True
        sv = None
        no_corner_note = not _got
    else:
        # 眼角法：saccade_velocity 内部已按半规管侧别选同侧眼，
        # 这里再把另一只眼也补上（供双眼对照）
        sv = None
        no_corner_note = True
        if geo is not None:
            _sv_p = saccade_velocity(clip_name, tracks, geo, fps, src_tag,
                                     smooth_win, method)
            if _sv_p is not None:
                _te, _ve, _pos, _src = _sv_p
                m = min(len(_pos), n)
                pos = np.asarray(_pos, float)[:m] * sign
                vel = np.asarray(_ve, float)[:m] * sign
                if _primary == "l":
                    eye_pos_l[:m] = pos
                    eye_vel_l[:m] = vel
                else:
                    eye_pos_r[:m] = pos
                    eye_vel_r[:m] = vel
                _d2 = np.abs(np.diff(diag_clean(pos, smooth_win), 2))
                _jit = float(np.nanmedian(_d2)) if len(_d2) else np.nan
                _rng = (float(np.nanmax(pos) - np.nanmin(pos))
                        if np.isfinite(pos).any() else np.nan)
                if np.isfinite(_jit) and _jit > 1e-9:
                    eye_snr = _rng / _jit
                no_corner_note = False
        # 对侧眼：换 side 再算一次（眼角法支持指定侧）
        _other = "r" if _primary == "l" else "l"
        _sv_o = saccade_velocity(clip_name, tracks, geo, fps, src_tag,
                                 smooth_win, method, side_override=_other)
        if _sv_o is not None:
            _te2, _ve2, _pos2, _src2 = _sv_o
            m2 = min(len(_pos2), n)
            pos2 = np.asarray(_pos2, float)[:m2] * sign
            vel2 = np.asarray(_ve2, float)[:m2] * sign
            if _other == "l":
                eye_pos_l[:m2] = pos2
                eye_vel_l[:m2] = vel2
            else:
                eye_pos_r[:m2] = pos2
                eye_vel_r[:m2] = vel2

    # ── 各自运动方向为正（DIAG_SIGN=self，默认）──────────────────
    # 头向左 → 头曲线取「左」为正；眼球向右 → 眼曲线取「右」为正。
    # 这样头、眼两条线都向上，可直接比幅度与形态（重合即增益≈1）。
    # 与 DIAG_SIGN=head（共用头动符号，眼呈镜像）相对。
    #
    # 实现：eye_pos_l/r 与 eye_vel_l/r 按**各自的峰值符号**独立翻转；
    # 头角 th / 头速 vh 已在上方按主方向为正，无需再处理。
    _sign_mode = os.environ.get("DIAG_SIGN", "self").strip().lower()
    # orbit 模式跳过：该口径已在上面用 _flip = -sign*_psign 把眼翻到与头同向，
    # 这里再按「各自峰值」翻一次会把刚建立的同向关系抹掉（R/LARP 尤甚），
    # 使 r 失去意义、幅度比恒为正。其它口径（corner/e1/e1f）保留原行为。
    if _sign_mode == "self" and _eye_mode != "orbit":
        for _arr in (eye_pos_l, eye_pos_r):
            _fin = np.isfinite(_arr)
            if _fin.sum() > 5:
                _k = int(np.nanargmax(np.abs(_arr)))
                if _arr[_k] < 0:
                    np.negative(_arr, out=_arr)
        for _arr in (eye_vel_l, eye_vel_r):
            _fin = np.isfinite(_arr)
            if _fin.sum() > 5:
                _k = int(np.nanargmax(np.abs(_arr)))
                if _arr[_k] < 0:
                    np.negative(_arr, out=_arr)

    # 出图美化：只作用于画图的副本，不改上面用于统计的 eye_pos_*/eye_vel_*
    eye_pos_l_plot = _show_smooth(eye_pos_l)
    eye_pos_r_plot = _show_smooth(eye_pos_r)
    eye_vel_l_plot = _show_smooth(eye_vel_l, 5, 15)
    eye_vel_r_plot = _show_smooth(eye_vel_r, 5, 15)
    th_plot = _show_smooth(th)
    _vh_plot = _show_smooth(vh, 5, 15)

    # ── 代偿扫视段：与商用设备一致，把这段眼曲线本身标成黄色 ──────────
    # 判据用**相对突增**：扫视是短暂的快速眼动，其速度远高于前后慢相。
    # 取 ±150ms 局部中位作慢相基线，|v| 超过基线 3 倍且持续 ≥16ms、
    # 且段后必然回落（局部凸起），即判为扫视。
    #
    # 为什么换掉前三种判据（都实测失败，勿重犯）：
    #   ① diag_saccades 绝对阈值 60°/s —— 本数据 VOR 慢相就有 100+°/s，
    #      整个上升段被标黄；
    #   ② 「眼速 > 头速」—— 眼速相位超前约 100ms，上升段短暂成立，误报；
    #   ③ 解开平面系数再比 —— 眼速与头速几乎等幅（136 vs 139°/s），
    #      交叉点遍布全程。
    # ①③ 的共同病根是都依赖**绝对幅度**，而原始几何眼幅高估了 2–3 倍
    # （算出增益≈1.0，设备测 0.29）。相对判据对整体缩放不敏感，故可用。
    _sacc = {"l": [], "r": []}
    _sacc_on = os.environ.get("DIAG_SACCADE", "1").strip() != "0"
    if _sacc_on:
        _dt = float(np.median(np.diff(t))) if len(t) > 2 else 5.26
        _kw = int(max(3, round(150.0 / _dt))) | 1        # ±150ms 局部窗
        _tail = int(max(2, round(40.0 / _dt)))
        for _sd, _vr in (("l", eye_vel_l), ("r", eye_vel_r)):
            # 优先用轻处理轨迹重算速度：9 帧平滑后的 eye_vel_* 会把
            # 20–30ms 的扫视抹平（本例眼速峰值只剩 29°/s）。
            _rp = _raw_orb.get(_sd)
            if _rp is not None and np.isfinite(_rp).any():
                _p = np.asarray(_rp, float)
                _ok2 = np.isfinite(_p)
                _ix2 = np.arange(len(_p))
                _p = np.interp(_ix2, _ix2[_ok2], _p[_ok2])
                try:
                    from scipy.signal import savgol_filter as _sgf2
                    _w2 = 5 if len(_p) > 5 else 3
                    _p = _sgf2(_p, _w2 | 1, 2, mode="interp")
                except Exception:                        # noqa: BLE001
                    pass
                _vv = np.abs(np.gradient(_p) * float(fps))
                _v = np.full(n, np.nan)
                _k = min(len(_vv), n)
                _v[:_k] = _vv[:_k]
            else:
                _v = np.abs(np.asarray(_vr, float))
            if not np.isfinite(_v).any():
                continue
            _ok = np.isfinite(_v)
            _ix = np.arange(len(_v))
            _vi = np.interp(_ix, _ix[_ok], _v[_ok])
            # ── 判据：眼速**明显**高于头速 ─────────────────────────────
            # 这是临床定义：代偿扫视就是眼速突然超过头速的追赶眼动。
            # 「明显」= 带 2 倍裕度；不加裕度时原始几何增益≈1，
            # 眼速本来就贴着 head 走，任何微小差异都会穿越（误报满屏）。
            # 实测 1.5 倍仍会放过「眼 60 / 头 40」这种勉强过线的点，
            # 那只是慢相与头速衰减速率不同，不是扫视。
            # 另需噪声底：头静止时 |vh|≈0，比值会爆炸（实测 max_ratio 达 2442），
            # 不设底会标出 181 次全是静息噪声。
            try:
                _nf = float(vel_noise_white(_vi))
            except Exception:                            # noqa: BLE001
                _nf = np.nan
            _floor = max(30.0, 3.0 * _nf) if np.isfinite(_nf) else 30.0
            _over = (_vi > 2.0 * np.abs(vh)) & (_vi > _floor)
            _segs, _i = [], 0
            while _i < n:
                if not _over[_i]:
                    _i += 1
                    continue
                _j = _i
                while _j + 1 < n and _over[_j + 1]:
                    _j += 1
                _x0 = float(t[_i])
                _x1 = float(t[min(_j + 1, n - 1)])
                # 扫视时长 16–200ms：更短是毛刺，更长不是扫视
                if 16.0 <= _x1 - _x0 <= 200.0:
                    _tpk = float(t[_i + int(np.argmax(_vi[_i:_j + 1]))])
                    _segs.append((_x0, _x1, _tpk))
                _i = _j + 1
            _sacc[_sd] = _segs
            if os.environ.get("DIAG_SACC_DEBUG"):
                print(f"[sacc] {clip_name} {_sd} floor={_floor:.1f} "
                      f"vmax={np.nanmax(_vi):.0f} vhmax={np.nanmax(np.abs(vh)):.0f} "
                      f"n={len(_segs)} {[f'{a:.0f}-{b:.0f}' for a, b, _ in _segs[:4]]}")

    def _local_peak_idx(curve, mask=None):
        """找**局部极大（波峰）**的帧号，返回其中最大者的下标。

        为什么不能直接用 argmax(|曲线|)：排除扫视段之后，最大绝对值往往落在
        扫视区间的边界帧上（速度正从慢相冲上尖峰的那一帧），那是**肩部**不是波峰，
        线画在那儿看着像标错了位置。局部极大要求 v[i-1] < v[i] >= v[i+1]。
        """
        v = np.asarray(curve, float)
        ok = np.isfinite(v)
        if mask is not None:
            ok = ok & np.asarray(mask, bool)
        cand = [i for i in range(1, len(v) - 1)
                if ok[i] and ok[i - 1] and ok[i + 1]
                and v[i] > v[i - 1] and v[i] >= v[i + 1]]
        if cand:
            return max(cand, key=lambda i: v[i])
        w = np.where(ok, np.abs(v), np.nan)      # 退化：无局部峰时退回绝对值最大
        return int(np.nanargmax(w)) if np.isfinite(w).any() else None

    def _sacc_mask_of(sd):
        m = np.zeros(n, bool)
        for _x0, _x1, _tp in _sacc.get(sd, []):
            m |= (t >= _x0) & (t <= _x1)
        return m


    def _peak_line(ax, curve, k, color, lw=1.6, ls="-"):
        """在**指定帧** k 处，从 0 垂直画到该曲线上该帧的值。"""
        if k is None or not (0 <= int(k) < len(curve)):
            return
        y = float(curve[int(k)])
        if not np.isfinite(y) or abs(y) < 1e-9:
            return
        ax.plot([t[int(k)], t[int(k)]], [0.0, y], color=color, lw=lw, ls=ls,
                zorder=4, solid_capstyle="butt")

    def _paint_sacc(ax, curve, sd, lw=3.2):
        """把该眼曲线上落在扫视区间内的那一段直接染黄。

        左右眼各自判定、各自染色（判据是各自眼的 |ve| 与头速之比），
        不做共轭绑定——两眼扫视起点常差 20ms，绑在一起会互相牵连。
        """
        for _x0, _x1, _tp in _sacc.get(sd, []):
            _m = (t >= _x0) & (t <= _x1)
            if _m.sum() < 2:
                continue
            ax.plot(t, np.where(_m, curve, np.nan), color=c_sacc, lw=lw,
                    solid_capstyle="round", zorder=6)

    # 主判读眼（供增益与标注使用）
    eye_pos = eye_pos_l if _primary == "l" else eye_pos_r
    eye_vel = eye_vel_l if _primary == "l" else eye_vel_r

    # 不做去漂移：滚动均值高通会在脉冲边缘产生振铃（实测把 r 从 −0.99 拉到 −0.98，
    # 同时把眼幅砍掉 60%）。缓慢漂移不影响脉冲段的相位判读，只平滑即可。
    # 注意：若上面已用 E1/e1f 口径填充，这里不能再调 saccade_velocity（会覆盖）。
    sv = None
    if _eye_mode not in ("e1", "e1f", "orbit"):
        # 注意：orbit 模式必须排除，否则会被眼角法覆盖
        sv = (saccade_velocity(clip_name, tracks, geo, fps, src_tag, smooth_win, method)
              if geo is not None else None)
    if sv is not None:
        _te, _ve, _pos, _src = sv
        m = min(len(_pos), n)
        pos = np.asarray(_pos, float)[:m] * sign
        vel = np.asarray(_ve, float)[:m] * sign
        eye_pos[:m] = pos
        eye_vel[:m] = vel
        # SNR = 幅值 / 帧间抖动（二阶差分中位），用于标注可信度
        _d2 = np.abs(np.diff(diag_clean(pos, smooth_win), 2))
        _jit = float(np.nanmedian(_d2)) if len(_d2) else np.nan
        _rng = float(np.nanmax(pos) - np.nanmin(pos)) if np.isfinite(pos).any() else np.nan
        if np.isfinite(_jit) and _jit > 1e-9:
            eye_snr = _rng / _jit
        no_corner_note = False

    gain, r, _ = diag_gain(s)
    # 速度域/位置域增益（vHIT 临床口径）
    _gv, _gp, _gwin = diag_gain_vp(s)

    if _eye_mode == "orbit":
        # orbit 模式下 diag_gain/diag_gain_vp 都基于 3D 残差，不适用。
        # 增益改为「轨道眼动角 ~ 头角」的回归斜率，与 ey_amp/head_amp 自洽。
        # 用**幅度比**而非回归斜率：轨道眼动角与头角并非逐点线性
        # （眼在脉冲后才缓慢回位，头已停），斜率会把回位段拉低。
        # 与 vor_standalone.analyze() 同一口径：眼幅/头幅。
        _ep = eye_pos_l if _primary == "l" else eye_pos_r
        _amp_e = (float(np.nanmax(_ep) - np.nanmin(_ep))
                  if np.isfinite(_ep).any() else np.nan)
        _amp_h = float(np.nanmax(th) - np.nanmin(th))
        gain = (_amp_e / _amp_h if np.isfinite(_amp_e) and _amp_h > 1e-3
                else np.nan)
        _m = np.isfinite(th) & np.isfinite(_ep)
        r = (float(np.corrcoef(th[_m], _ep[_m])[0, 1])
             if _m.sum() > 30 and np.nanstd(th[_m]) > 1e-6 else np.nan)
        _gv, _gp = gain, gain
    # 取峰排除姿态解翻转留下的缺口帧：跨缺口的斜率是插值编的，不是真实头速。
    _vh_ok = s.get("vh_ok")
    if _vh_ok is not None and np.isfinite(vh).any():
        _vhv = np.where(np.asarray(_vh_ok, bool)[:len(vh)], np.abs(vh), np.nan)
        head_peak = float(np.nanmax(_vhv)) if np.isfinite(_vhv).any() else 0.0
    else:
        head_peak = float(np.nanmax(np.abs(vh)))

    # 「超额眼动」时段（眼速超出 gain×头速 的 1.25 倍）——已不再直接画成竖带。
    # 现在改用 diag_saccades 的正式检测并把眼曲线本体染黄（见下方 _sacc），
    # 与商用设备的呈现一致；这里保留计算是因为它仍是「代偿是否超额」的旁证。
    _exc_base = _gv if np.isfinite(_gv) else gain
    _exc_l = _excess_segments(eye_vel_l_plot, _vh_plot, t, gain=_exc_base)
    _exc_r = _excess_segments(eye_vel_r_plot, _vh_plot, t, gain=_exc_base)
    # 初始朝向（前 10% 中位）：用于标注「方向相关偏差」的可疑程度
    _yaw0 = (float(np.nanmedian(
        geo["pose"]["yaw_deg"].to_numpy(float)[:max(5, n // 10)]))
        if geo is not None and "pose" in geo and "yaw_deg" in geo["pose"]
        else np.nan)

    fig = plt.figure(figsize=(12.6, 8.2), facecolor=bg)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.12],
                          left=0.07, right=0.98, top=0.845, bottom=0.07,
                          hspace=0.30, wspace=0.16)

    def _sty(ax, title):
        ax.set_facecolor(bg)
        ax.tick_params(colors=fg, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color(c_spine)
        ax.grid(True, alpha=0.35, lw=0.6, color=c_axis)
        ax.set_title(title, color=fg, fontsize=11.5, loc="left", pad=8)

    # 眼曲线样式：病人左眼=绿、病人右眼=红（生理位置，非图像位置）
    _eye_style = {
        "l": (c_l, "病人左眼"),
        "r": (c_r, "病人右眼"),
    }

    def _eye_amp(v):
        return (float(np.nanmax(v) - np.nanmin(v))
                if np.isfinite(v).any() else np.nan)

    # ── 双眼平均（额外一条线，供对照；不改现有单眼曲线） ─────────────
    # 理由：两眼光动共轭（同向、同幅度），平均可抑制单眼追踪噪点。
    # 实测（24 格/389 段）双眼平均增益 r 0.25→0.37、MAE 0.281→0.214。
    def _mean_arr(*arrs):
        arrs = [np.asarray(a, float) for a in arrs if a is not None]
        arrs = [a for a in arrs if a.size and np.isfinite(a).any()]
        if not arrs:
            return None
        ssum = np.zeros(len(arrs[0]))
        cnt = np.zeros(len(arrs[0]), int)
        for a in arrs:
            _m = np.isfinite(a)
            ssum[_m] += a[_m]
            cnt[_m] += 1
        out = np.full(len(arrs[0]), np.nan)
        out[cnt > 0] = ssum[cnt > 0] / cnt[cnt > 0]
        return out

    _vm_plot = _mean_arr(eye_vel_l_plot, eye_vel_r_plot)
    _amp_h_ms = (float(np.nanmax(th) - np.nanmin(th))
                 if np.isfinite(th).any() else np.nan)
    _a_l, _a_r = _eye_amp(eye_pos_l), _eye_amp(eye_pos_r)
    _avals = [v for v in (_a_l, _a_r) if np.isfinite(v)]
    _amp_mean = float(np.mean(_avals)) if _avals else np.nan
    _g_mean = (_amp_mean / _amp_h_ms
               if np.isfinite(_amp_mean) and _amp_h_ms > 1e-3 else np.nan)
    _mean_lbl = (f"双眼平均（增益 {_g_mean:.2f}）" if np.isfinite(_g_mean)
                 else "双眼平均")

    # ① 速度
    ax_v = fig.add_subplot(gs[0, 0])
    _sty(ax_v, "① 速度（°/s，头速 vs 眼在眶内；各自方向为正）"
              if _sign_mode == "self" else "① 速度（°/s，头速 vs 眼在眶内）")
    _vh_curve = _show_smooth(vh, 5, 15)
    _vh_sig = _unc_sigma(vh, 15)
    # 峰值时刻**只在速度域确定一次**，位置图沿用它。
    # 位置域另找极值是错的：位置曲线的峰与速度的峰不在同一帧
    # （位置到达极大时速度已回零），两条竖线会对不上。
    _pk_idx = {"head": _local_peak_idx(_vh_curve)}
    for _sd in ("l", "r"):
        _pv = eye_vel_l_plot if _sd == "l" else eye_vel_r_plot
        if np.isfinite(_pv).any():
            _pk_idx[_sd] = _local_peak_idx(_pv, ~_sacc_mask_of(_sd))

    ax_v.fill_between(t, _vh_curve - 1.96 * _vh_sig, _vh_curve + 1.96 * _vh_sig,
                      color=c_head, alpha=band_alpha, lw=0, zorder=1)
    ax_v.plot(t, _vh_curve, color=c_head, lw=1.9,
              label=f"头部（峰 {head_peak:.0f}）")
    # ── 眼与头**默认共用同一根 y 轴**（与商用设备一致）──────────────
    # 必须共用：增益 = 眼幅/头幅，共轴时两条曲线的高低差**本身就是增益**；
    # 一旦给眼单独一根轴，这个信息就没了（曲线看起来总是一样高），
    # 读者只能去图例里读数字，判读最容易出错的地方恰恰在这里。
    # 早前之所以拆轴，是因为当时套着平面系数（LAT/RALP ×0.39/0.36），
    # 低增益片段眼曲线被压成贴底平线；2026-12-14 关闭该系数后眼幅与头幅同量级，
    # 拆轴的理由已不存在。极低增益片段若仍看不清，可用 DIAG_EYE_AXIS=separate。
    _sep_axis = (os.environ.get("DIAG_EYE_AXIS", "shared").strip().lower()
                 == "separate")
    ax_v2 = None
    if _sep_axis:
        ax_v2 = ax_v.twinx()
        ax_v2.set_facecolor("none")
        ax_v2.tick_params(colors=fg, labelsize=8.5)
        for _sp in ax_v2.spines.values():
            _sp.set_color(c_spine)
    _ax_e = ax_v2 if ax_v2 is not None else ax_v
    _sacc_mask = np.zeros(n, bool)
    for _sd0 in ("l", "r"):
        for _x0, _x1, _tp in _sacc.get(_sd0, []):
            _sacc_mask |= (t >= _x0) & (t <= _x1)
    _eye_ns = []
    for _sd, _vp, _vraw in (("l", eye_vel_l_plot, eye_vel_l),
                            ("r", eye_vel_r_plot, eye_vel_r)):
        if not np.isfinite(_vp).any():
            continue
        _col, _nm = _eye_style[_sd]
        _sig = _unc_sigma(_vraw, 15)
        _ax_e.fill_between(t, _vp - 1.96 * _sig, _vp + 1.96 * _sig,
                           color=_col, alpha=band_alpha, lw=0, zorder=1)
        _pk = float(np.nanmax(np.abs(_vp)))
        _star = "★" if _sd == _primary else ""
        _ax_e.plot(t, _vp, color=_col, lw=1.6, alpha=0.95,
                   label=f"{_nm}{_star}（峰 {_pk:.0f}）")
        _paint_sacc(_ax_e, _vp, _sd)
        _peak_line(_ax_e, _vp, _pk_idx.get(_sd), _col, lw=1.8, ls="--")
        _ns = np.where(~_sacc_mask, np.abs(_vp), np.nan)
        if np.isfinite(_ns).any():
            _eye_ns.append(float(np.nanmax(_ns)))
    if _vm_plot is not None and np.isfinite(_vm_plot).any():
        _ax_e.plot(t, _vm_plot, color=c_note, lw=1.7, ls="--", alpha=0.95,
                   zorder=5, label=_mean_lbl)
    if _sep_axis and _eye_ns:
        # 仅拆轴模式：量程按非扫视段峰值定，但要保证扫视峰不撞顶
        # （1.45× 会把 244°/s 的峰截成水平线，看起来像「眼速顶到天花板维持」）
        _allpk = float(np.nanmax([np.nanmax(np.abs(eye_vel_l_plot)),
                                  np.nanmax(np.abs(eye_vel_r_plot))]))
        _elim = max(1.5 * max(_eye_ns), 1.12 * _allpk)
        ax_v2.set_ylim(-_elim, _elim)
        ax_v2.set_ylabel("眼角速度 (°/s，右轴)", color=fg, fontsize=8.8)
    # 头速峰值标记线：从波峰垂直拉到 x 轴（与眼同款，虚线、头部同色）
    _peak_line(ax_v, _vh_curve, _pk_idx.get("head"), c_head, lw=1.6, ls="--")
    # 头速**最低**时刻的竖线：实线、头部同色，**贯穿整个面板**，
    # 作为回位谷底的时间标记（不再只画到谷值处）。线宽刻意低于头曲线(1.9)。
    _kv = int(np.nanargmin(np.asarray(_vh_curve, float)))
    _yv = float(_vh_curve[_kv])
    _t_min = float(t[_kv]) if np.isfinite(_yv) else None
    if _t_min is not None:
        ax_v.axvline(_t_min, color=c_head, lw=1.1, zorder=3, alpha=0.9)
    ax_v.axhline(0, color=c_axis, lw=0.8, ls="--")
    ax_v.set_ylabel("角速度 (°/s)", color=fg, fontsize=9.5)
    _h, _l = ax_v.get_legend_handles_labels()
    if ax_v2 is not None:
        _h2, _l2 = ax_v2.get_legend_handles_labels()
        _h += _h2
        _l += _l2
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    _h.append(Patch(facecolor=c_note, alpha=0.30))
    _l.append("阴影 = 95% 测量不确定度")
    if _sacc["l"] or _sacc["r"]:
        _h.append(Line2D([0], [0], color=c_sacc, lw=3.2))
        _l.append(f"代偿扫视（{len(_sacc['l']) + len(_sacc['r'])} 次）")
    # 图例统一放到 fig 右下角空白处（见下方 fig.legend）：
    # 峰值/谷值竖线随波峰走、落在中央，图例无论放左上还是右上都会压住它们，
    # 放到面板上方又会撞标题。

    # ② 位置：头、双眼共用一根 y 轴（真实反映幅度差，不做双轴放大）
    ax_p = fig.add_subplot(gs[1, 0], sharex=ax_v)
    _mode_txt = {"e1": "3D残差·镜像", "e1f": "3D残差·原样"}.get(
        _eye_mode, "眼角法·眶内")
    _sty(ax_p, (f"② 位置（°，眶内位移口径 + 平面校正；各自运动方向为正"
                if _eye_mode == "orbit" else
                f"② 位置（°，{_mode_txt}；"
                + ("各自运动方向为正" if _sign_mode == "self"
                   else "头动方向为正")))
    # 面板② 同样是**共轴**：眼位与头位都是「度」，本来就是同一个量，
    # 幅度差（眼位落后于头位多少）就是增益，拆轴把这条信息抹掉了。
    _ax_eye = None
    if _eye_mode == "orbit" and _sep_axis:
        _ax_eye = ax_p.twinx()
        _ax_eye.set_facecolor("none")
        _ax_eye.tick_params(colors=fg, labelsize=8.5)
        for _sp in _ax_eye.spines.values():
            _sp.set_color(c_spine)
        _ax_eye.set_ylabel("眼动角 (°，右轴；粗线=平滑)", color=fg,
                           fontsize=9)
        _ax_eye.axhline(0, color=c_axis, lw=0.6, ls=":")
    _ax_p_e = _ax_eye if _ax_eye is not None else ax_p
    _th_sig = _unc_sigma(th, 15)
    ax_p.fill_between(t, th_plot - 1.96 * _th_sig, th_plot + 1.96 * _th_sig,
                      color=c_head, alpha=band_alpha, lw=0, zorder=1)
    ax_p.plot(t, th_plot, color=c_head, lw=2.0,
              label=f"头（幅 {np.nanmax(th)-np.nanmin(th):.0f}°）")
    # 图例标「每眼的回归增益」，不标峰峰值幅度。
    # 原因：峰峰值 = max−min，会把各自的基线偏移和端点漂移都算进幅度。
    # 实测 RL_p21_10 增益 0.94（代偿正常）却被标成「幅 1.21 倍头幅」，
    # 读者会误判为过度代偿。峰峰值与增益在 4 个片段上最大差 0.65
    # （RA: 增益 2.15 vs 幅比 2.94），不能互换使用。
    # vHIT 惯例也是只报 gain、不报位置峰峰值。
    _ysd = {}
    for _sd, _pp in (("l", eye_pos_l_plot), ("r", eye_pos_r_plot)):
        if not np.isfinite(_pp).any():
            continue
        _col, _nm = _eye_style[_sd]
        _star = "★" if _sd == _primary else ""
        if _eye_mode == "orbit":
            # orbit 模式：用幅度比（与副标题「增益」同口径），
            # 否则回归斜率（≈0）会与副标题矛盾
            _pp_ = eye_pos_l if _sd == "l" else eye_pos_r
            _ae = (float(np.nanmax(_pp_) - np.nanmin(_pp_))
                   if np.isfinite(_pp_).any() else np.nan)
            _ah = float(np.nanmax(th) - np.nanmin(th))
            _g_eye = _ae / _ah if np.isfinite(_ae) and _ah > 1e-3 else np.nan
            _glab = (f"增益 {_g_eye:.2f}" if np.isfinite(_g_eye) else "增益 —")
        else:
            _g_eye = _eye_gain(eye_pos_l if _sd == "l" else eye_pos_r, th)
            _glab = (f"回归增益 {_g_eye:.2f}"
                     if np.isfinite(_g_eye) else "回归增益 —")
        # orbit 模式下眼幅远小于头幅（该病人增益≈0.2），
        # 若与头共用纵轴，眼曲线会被压成一条平线、看不出形状。
        # 因此眼曲线画在**右侧独立纵轴**上，按自身量程展开；
        # 幅度差异由图例里的增益数值体现，不靠共用轴体现。
        if _eye_mode == "orbit" and _ax_eye is not None:
            # 细线=原始，粗线=强平滑（SG≈35 帧 ≈ 185ms）
            # 原始曲线的低频漂移约 ±1°，与信号(≈3°)同阶，直接画会像噪声。
            try:
                from scipy.signal import savgol_filter as _sgf
                _idx = np.arange(len(_pp))
                _ok = np.isfinite(_pp)
                _yy = np.interp(_idx, _idx[_ok], _pp[_ok])
                _w = 35 if len(_yy) > 40 else (len(_yy) // 2) * 2 - 1
                _ys = _sgf(_yy, _w | 1, 2, mode="interp")
            except Exception:                            # noqa: BLE001
                _ys = _pp
            _ysd[_sd] = _ys
            _pp_raw = eye_pos_l if _sd == "l" else eye_pos_r
            _psig = _unc_sigma(_pp_raw, 15)
            _ax_p_e.fill_between(t, _ys - 1.96 * _psig, _ys + 1.96 * _psig,
                                 color=_col, alpha=band_alpha, lw=0, zorder=1)
            _ax_p_e.plot(t, _pp, color=_col, lw=0.8, alpha=0.35)
            _ax_p_e.plot(t, _ys, color=_col, lw=2.2, alpha=0.98,
                         label=f"{_nm}{_star}（{_glab}）")
            _paint_sacc(_ax_p_e, _ys, _sd, lw=3.0)
            _peak_line(_ax_p_e, _ys, _pk_idx.get(_sd), _col, lw=1.8,
                       ls="--")
        else:
            _pp_raw = eye_pos_l if _sd == "l" else eye_pos_r
            _psig = _unc_sigma(_pp_raw, 15)
            ax_p.fill_between(t, _pp - 1.96 * _psig, _pp + 1.96 * _psig,
                              color=_col, alpha=band_alpha, lw=0, zorder=1)
            ax_p.plot(t, _pp, color=_col, lw=1.7, alpha=0.95,
                      label=f"{_nm}{_star}（{_glab}）")
            _paint_sacc(ax_p, _pp, _sd, lw=2.8)
            _peak_line(ax_p, _pp, _pk_idx.get(_sd), _col, lw=1.8, ls="--")
    # 双眼平均曲线（位置）：与面板① 同一条「双眼平均」
    _pm_plot = (_mean_arr(*_ysd.values()) if _ysd
                else _mean_arr(eye_pos_l_plot, eye_pos_r_plot))
    if _pm_plot is not None and np.isfinite(_pm_plot).any():
        _ax_p_e.plot(t, _pm_plot, color=c_note, lw=1.8, ls="--", alpha=0.95,
                     zorder=5, label=_mean_lbl)
    # 头幅峰值线：与面板① 统一，改用头部同色虚线（不再是深蓝实线）
    _peak_line(ax_p, th_plot, _pk_idx.get("head"), c_head, lw=1.6, ls="--")
    ax_p.axhline(0, color=c_axis, lw=0.8, ls="--")
    ax_p.set_xlabel("时间 (ms)", color=fg, fontsize=9.5)
    ax_p.set_ylabel("角度 (°)", color=fg, fontsize=9.5)
    _h_p, _l_p = ax_p.get_legend_handles_labels()

    # ── 统一图例：放 fig 右下角空白区，两列 ──
    _hl = list(_h)
    _ll = list(_l)
    for _hh, _lb in zip(_h_p, _l_p):
        if not str(_lb).startswith("头") and _lb not in _ll:
            _hl.append(_hh)
            _ll.append(_lb)
    fig.legend(_hl, _ll, loc="lower right", bbox_to_anchor=(0.985, 0.015),
               ncol=2, facecolor=bg, edgecolor=c_spine, labelcolor=fg,
               fontsize=7.4, framealpha=0.95)

    # ③ 轨迹叠加
    # ③ 总体追踪轨迹（瞳孔在眼眶归一化坐标中的逐帧位置）
    # 取代原来的「轨迹叠加」（脸上画点）与商用软件的逐次散点图：
    # 那张散点图只是把该方向所有试验的增益列出来，对判读帮助有限；
    # 归一化轨迹能直接看出「瞳孔是否跟头动」，这才是关键。
    # DIAG_PANEL3=overlay 可退回旧的脸上叠加图。
    ax_o = fig.add_subplot(gs[:, 1])
    ax_o.set_facecolor(bg)
    for sp in ax_o.spines.values():
        sp.set_color(c_spine)
    # 默认改为 overlay：在真实画面上叠加追踪轨迹（用户要求「实际轨迹」）。
    # DIAG_PANEL3=traj 可退回眶内归一化轨迹；overlay 需要 source 可用。
    _panel3 = os.environ.get("DIAG_PANEL3", "overlay").strip().lower()

    if _panel3 == "overlay":
        ax_o.set_xticks([]); ax_o.set_yticks([])
        ov = render_overlay_focus(source, clip_name, tracks,
                                  primary=_primary)
        if ov is None:
            ov = render_overlay(source, clip_name, tracks)
        ax_o.set_title("③ 实际轨迹（实景叠加；蓝→黄 = 先→后）", color=fg,
                       fontsize=11.5, loc="left", pad=8)
        if ov is not None:
            ax_o.imshow(ov[:, :, ::-1])
        else:
            ax_o.text(0.5, 0.5, "无轨迹数据", transform=ax_o.transAxes,
                      ha="center", va="center", color=c_note, fontsize=10)
    else:
        tj = track_trajectory(clip_name, src_tag, method)
        ax_o.grid(True, alpha=0.35, lw=0.6, color=c_axis)
        if tj is not None:
            P, tt, _sd, spx, spy = tj
            ax_o.axhline(0, color=c_axis, lw=0.8, ls="--")
            ax_o.axvline(0, color=c_axis, lw=0.8, ls="--")
            fin = np.isfinite(P[:, 0]) & np.isfinite(P[:, 1])
            ax_o.plot(P[fin, 0], P[fin, 1], "-", color=c_sacc, lw=1.5,
                      alpha=0.9, zorder=4)
            _c = np.arange(P.shape[0])[fin]
            _sc = ax_o.scatter(P[fin, 0], P[fin, 1], c=_c, cmap="cool",
                               s=16, edgecolors="none", zorder=5)
            # 起终点标注
            _i0, _i1 = np.where(fin)[0][0], np.where(fin)[0][-1]
            ax_o.annotate("起", (P[_i0, 0], P[_i0, 1]),
                          textcoords="offset points", xytext=(6, 6),
                          color=c_l, fontsize=9)
            ax_o.annotate("终", (P[_i1, 0], P[_i1, 1]),
                          textcoords="offset points", xytext=(6, -12),
                          color=c_r, fontsize=9)
            # 按实际范围留 18% 余量；等比例保证轨迹形状不失真
            _x0, _x1 = float(P[fin, 0].min()), float(P[fin, 0].max())
            _y0, _y1 = float(P[fin, 1].min()), float(P[fin, 1].max())
            _mx = max(0.20, (_x1 - _x0) * 0.18)
            _my = max(0.20, (_y1 - _y0) * 0.18)
            ax_o.set_xlim(_x0 - _mx, _x1 + _mx)
            ax_o.set_ylim(_y0 - _my, _y1 + _my)
            ax_o.set_aspect("equal", adjustable="datalim")
            cb = fig.colorbar(_sc, ax=ax_o, fraction=0.030, pad=0.015)
            cb.set_label("帧号", color=fg, fontsize=8)
            cb.ax.tick_params(colors=fg, labelsize=7)
            ax_o.set_title(
                f"③ 总体追踪轨迹（眶内，单位=眼角距%）   "
                f"跨度 x {spx:.1f}% / y {spy:.1f}%",
                color=fg, fontsize=11, loc="left", pad=8)
            ax_o.set_xlabel("眶内水平位移（%眼角距；右为正）", color=fg, fontsize=9)
            ax_o.set_ylabel("眶内垂直位移（%眼角距；上为正）", color=fg, fontsize=9)
            # 判读提示：正常 VOR 甩头 15–20° 时，瞳孔应相对眼眶移动约 12–15% 眼角距
            ax_o.text(0.02, 0.02,
                      f"判读：正常甩头 15–20° 时眶内位移应达 12–15%\n"
                      f"本段跨度 {max(spx, spy):.1f}% → "
                      f"{'代偿充分' if max(spx, spy) >= 10 else '代偿不足'}",
                      transform=ax_o.transAxes, color=c_note,
                      fontsize=8, va="bottom")
            ax_o.tick_params(colors=fg, labelsize=8)
        else:
            ax_o.set_xticks([]); ax_o.set_yticks([])
            ax_o.text(0.5, 0.5, "无轨迹数据", transform=ax_o.transAxes,
                      ha="center", va="center", color=c_note, fontsize=10)
            ax_o.set_title("③ 总体追踪轨迹", color=fg, fontsize=11.5,
                           loc="left", pad=8)

    # 总标题
    # 姿态连续性检查：3D 求解偶尔会跳到另一个解分支，表现在**单帧**姿态突变。
    # 190fps 下即便 600°/s 的猛甩也只有 3.2°/帧，故 >4°/帧（≈760°/s）只能是跳变。
    # 这类片段会把「一帧跳 37°」当成真实位移，虚抬幅度与峰值速度，
    # 增益随之失去意义（病例13 RL_negative_p13_23：666°/s、60°、增益 0.04）。
    # 实测 24 段中跳变片段为 11.4/21.6°/帧，其余全部 ≤2.3°/帧，阈值区分很干净。
    _pose_jump = np.nan
    if geo is not None and "pose" in geo:
        _pp = geo["pose"]
        # 只在**实际用于出图的那个轴**上检查，且跟随头角估计方式：
        # 改用杠杆臂后 Euler 的那次 21.6° 跳变已不参与计算，
        # 若仍拿 Euler 列来判，会把已修好的片段继续误报。
        if s is not None and s.get("head_est") == "lever":
            _keys = ["yaw_lever_deg"]
        else:
            _keys = ["yaw_deg" if axis == "yaw" else "pitch_deg"]
        _js = []
        for _k in _keys:
            if _k in getattr(_pp, "columns", []):
                _a = _pp[_k].to_numpy(float)
                if np.isfinite(_a).sum() > 2:
                    _js.append(float(np.nanmax(np.abs(np.diff(_a)))))
        if _js:
            _pose_jump = max(_js)
    _jump_bad = bool(np.isfinite(_pose_jump) and _pose_jump > POSE_JUMP_THR)

    # 重投影误差偏高：说明 3D 人脸模型与该受试者匹配不佳，角度绝对值存疑。
    # 只作提示不阻断——病例13 有 4 段 RMSE≈24px 但姿态连续、峰值正常，仍可用。
    _rmse_med = np.nan
    if geo is not None and "pose" in geo and \
            "reproj_rmse" in getattr(geo["pose"], "columns", []):
        _rr = geo["pose"]["reproj_rmse"].to_numpy(float)
        if np.isfinite(_rr).any():
            _rmse_med = float(np.nanmedian(_rr))
    _rmse_bad = bool(np.isfinite(_rmse_med) and _rmse_med > RMSE_WARN_PX)

    # 方向偏差提示：实测幅度比与初始朝向强相关（r=+0.716）。
    # 初始 yaw 为正（RALP 平面）时残差被系统性放大（中位 1.75 倍），
    # 因此这类片段只用回归增益判读，不看绝对幅度。
    _dir_hint = ""
    if s is not None and s.get("head_est") == "lever":
        _dir_hint = ("    [i] 头角取杠杆臂估计"
                     "（3D 欧拉角与之差 >45%，已弃用）")
    elif _jump_bad:
        _dir_hint = (f"    [!] 姿态跳变 {_pose_jump:.1f}°/帧"
                     f"（≈{_pose_jump * float(fps):.0f}°/s，生理不可能）")
    elif _rmse_bad:
        _dir_hint = f"    [!] 姿态拟合偏差 RMSE {_rmse_med:.0f}px，角度绝对值存疑"
    elif np.isfinite(_yaw0):
        if _yaw0 > 20:
            _dir_hint = "    [!] 初始右偏，幅度含系统放大（仅用回归增益）"
        elif _yaw0 < -20:
            _dir_hint = "    （初始左偏，幅度口径正常）"
    # 主指标用 Gv（速度域，临床标准）；Gp 与全程回归并列供对照
    if _eye_mode == "orbit":
        _g_txt = ("—（姿态跳变）" if _jump_bad else f"{gain:.2f}")
        _gain_txt = (f"增益 {_g_txt}（眶内位移口径, r={r:.2f}）  "
                     f"平面 {_dirplane[0]} ×{_dirplane[1]:.2f}")
    elif np.isfinite(_gv):
        _gain_txt = (f"Gv {_gv:.2f}（速度域·临床标准）  "
                     f"Gp {_gp:.2f}（位置域·辅助）  "
                     f"回归 {gain:.2f}（r={r:.2f}）")
    else:
        _gain_txt = f"增益 {gain:.2f}（回归斜率, r={r:.2f}）"
    sub = (f"{_gain_txt}    "
           f"头动峰 {head_peak:.0f} °/s    "
           f"幅 {np.nanmax(th)-np.nanmin(th):.0f}°"
           f"{_dir_hint}")
    fig.text(0.02, 0.988,
             f"{clip_name}    {CANAL_CN.get(canal, canal)}    [{method}]",
             color=fg, fontsize=14, ha="left", va="top")
    fig.text(0.02, 0.945, sub, color=c_note, fontsize=10, ha="left", va="top")

    ok = False
    try:
        fig.savefig(save_path, facecolor=bg, dpi=110)
        ok = True
    except Exception:
        pass
    plt.close(fig)

    return ok, {
        "clip_name": clip_name, "method": method, "canal": canal,
        "gain": gain, "r": r, "head_peak_dps": head_peak,
        "pose_jump_deg": _pose_jump,
        "pose_reliable": (not _jump_bad),
        "head_est": (s.get("head_est") if s is not None else None),
        "gv_velocity": _gv, "gp_position": _gp,
        "gv_win_start_ms": _gwin[0], "gv_win_end_ms": _gwin[1],
        # 三种增益口径并列：仅 gain(回归斜率) 用于判读。
        # 峰值比在 RALP(初始yaw+39°)系统性放大到1.75倍、LARP(-40°)正常,
        # 面积比同样受污染；斜率三平面极差最小(0.58)，且与 vHIT 的
        # regression gain 口径一致，故作为唯一判读指标。
        "gain_peak_ratio": (float(np.nanmax(np.abs(eye_pos)) /
                                   np.nanmax(np.abs(th)))
                            if np.isfinite(eye_pos).any() and
                            np.nanmax(np.abs(th)) > 0 else np.nan),
        "head_amp_deg": float(np.nanmax(th) - np.nanmin(th)),
        "eye_amp_deg": (float(np.nanmax(eye_pos) - np.nanmin(eye_pos))
                        if np.isfinite(eye_pos).any() else np.nan),
        "eye_amp_l": (float(np.nanmax(eye_pos_l) - np.nanmin(eye_pos_l))
                      if np.isfinite(eye_pos_l).any() else np.nan),
        "eye_amp_r": (float(np.nanmax(eye_pos_r) - np.nanmin(eye_pos_r))
                      if np.isfinite(eye_pos_r).any() else np.nan),
        # 双眼平均口径（额外曲线；验证集 r 0.37 vs 主角眼 0.25）
        "eye_amp_mean": _amp_mean,
        "gain_both_eye": _g_mean,
        "eye_primary": _primary,
        "eye_mode": _eye_mode,
        "yaw_init_deg": _yaw0,
        "eye_snr": eye_snr,
        "eye_peak_dps": float(np.nanmax(np.abs(eye_vel))),
        "n_frames": n,
    }


def make_diagnostic_full(source, clip_name, tracks, save_path, fps=190.0, geo=None,
                    times=None, smooth_win=9, src_tag="videos",
                    method="locotrack"):
    """诊断图（九联，**LEGACY — 已无调用入口，仅作留档**）。

    ⚠️ 当前主流程出的是**三联图** `make_diagnostic()`（速度 / 位置 / 眼区轨迹）。
       本函数是 2026-12 之前的九联版，`ALL_PRODUCTS` 里没有对应产物名，
       CLI 无法触达；保留只为对照旧图与论文历史版本。不要在新代码里调用。

    左列一条共享时间轴的故事线，右列辅助证据。

    左列（共享时间轴，回答「这次脉冲发生了什么」）：
      ① 速度      头速（左轴）vs 眼速（右轴），扫视高亮 + 峰速/潜伏期标注
      ② 运动速度  px/s 三线（头动 / 病人左眼 / 病人右眼，左轴）
                  + 扫视速度 °/s（黄色，右轴，头视为静止）
      ③ 位置      头角 vs 眼在眶内角 —— **扫视在这里是台阶，最可靠的判据**
      ④ 角度轨迹  θ_head vs θ_eye（几何口径，度）
      ⑤ 眼动残差  θ_head − θ_eye（几何口径；凸起 = 代偿不足）
    右列：⑥ 轨迹叠加（占 2 行）  ⑦ 角度配对（增益回归）  ⑧ 质量  ⑨ 扫视事件表

    注：曾试过在「去 VOR 残差」上判扫视，但增益<1 时残差主体是**眼位滑移**
    （代偿不足造成），与扫视同量级，反而更容易误判；故判定仍用眼在眶内角速度，
    幅度门限由位置台阶给出。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    setup_plot_font()

    s = build_diag_signals(clip_name, geo, fps) if geo else None
    gain = r = np.nan
    q = {"grade": "n/a", "reason": "无几何数据", "res_amp_deg": np.nan}
    if s is not None:
        # 不再二次平滑：th / te 的关键点已在 geometry_features 里平滑过
        # （与已验证口径一致）。额外做中值+均值滤波会削掉信号、拉低相关性。
        gain, r, _ = diag_gain(s)
        q = diag_quality(s, r)

    # 脉冲充分性（采集端指标，先算——它决定后面所有数字能不能引用）
    head_amp = head_peak = np.nan
    if s is not None:
        head_amp = float(np.nanmax(s["th"]) - np.nanmin(s["th"]))
        head_peak = float(np.nanmax(np.abs(s["vh"])))
    head_grade = head_impulse_grade(head_peak, get_canal_of(clip_name))

    # 扫视事件与几何无关，独立计算；头动结束时刻用于 covert/overt 判定
    sv = saccade_velocity(clip_name, tracks, geo, fps, src_tag, smooth_win, method)
    noise = noise_obs = thr = alpha = np.nan
    events, sacc = [], "n/a"
    eye_snr_tmp = np.nan
    vd = resid = resid_pos = None
    t_hend = head_motion_end(s["t_ms"], s["vh"]) if s is not None else np.nan
    t_hon = head_motion_onset(s["t_ms"], s["vh"]) if s is not None else np.nan
    if sv is not None:
        noise = vel_noise_white(sv[1])
        noise_obs = vel_noise_floor(sv[1])
        _v0 = np.asarray(sv[1], float)
        if np.isfinite(_v0).any() and np.isfinite(noise) and noise > 1e-6:
            eye_snr_tmp = float(np.nanmax(np.abs(_v0)) / noise)
        # 判定仍用 vd（眼在眶内角速度）：位置台阶是最可靠的判据，
        # 去 VOR 残差在增益<1 时是「眼位滑移」而非扫视，不能作为判定基础
        # （见 desaccade() 的注释）。残差只用于出图辅助。
        vd = np.asarray(sv[1], float)
        events, sacc, thr = diag_saccades(sv[0], vd, sv[2],
                                          t_head_end=t_hend, t_head_onset=t_hon)
        if s is not None:
            _n = min(len(vd), len(s["vh"]))
            resid, alpha = desaccade(np.asarray(s["vh"], float)[:_n], vd[:_n])
            # 头动污染防护：事件若整个落在头速高位段内，很可能只是「眼随头动」
            flag_head_contaminated(events,
                                   np.asarray(sv[0], float)[:_n],
                                   np.asarray(s["vh"], float)[:_n])
            kinds = {e.get("kind") for e in events} - {"前脉冲", "n/a", "疑头动"}
            if not kinds:
                sacc = ("疑头动" if any(e.get("kind") == "疑头动" for e in events)
                        else sacc)
            elif len(kinds) == 1:
                sacc = kinds.pop()
            else:
                sacc = "covert+overt"
    else:
        sacc = "无眼角数据"

    fig = plt.figure(figsize=(15, 18.5), facecolor=BG)
    gs = fig.add_gridspec(5, 2, hspace=0.34, wspace=0.16,
                          left=0.062, right=0.975, top=0.895, bottom=0.055,
                          width_ratios=[1.18, 1])

    def sty(ax, title):
        ax.set_facecolor(BG)
        ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
        ax.tick_params(colors=FG, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(title, color=FG, fontsize=10.5, loc="left")

    t_axis = np.asarray(sv[0], float)[:len(vd)] if sv is not None else (
        np.asarray(s["t_ms"], float) if s is not None else None)

    def mark_events(ax, sig, label_peak=False, label_lat=False):
        """商业 vHIT 的呈现：扫视段橙色加粗 + 起止竖线 + 峰速/潜伏期标注。"""
        if sig is None or t_axis is None:
            return
        y = np.asarray(sig, float)
        n = min(len(t_axis), len(y))
        _lat_done = False
        _n_ev = sum(1 for x in events
                    if x.get("kind") in ("covert", "overt"))
        for e in events:
            if e.get("kind") not in ("covert", "overt"):
                continue
            a, b = e["start"], e["end"]
            m = (t_axis[:n] >= a) & (t_axis[:n] <= b)
            if m.any():
                ax.plot(t_axis[:n][m], y[:n][m], color=C_SACC, lw=2.8,
                        zorder=6, solid_capstyle="round")
            for x in (a, b):
                ax.axvline(x, color="#e8e8e8", lw=1.0, alpha=0.75, zorder=5)
            # 事件多时峰值标注会叠成一团（实测 3 段扫视时完全看不清），
            # 此时不标 —— 事件表里已有「峰值」列
            if label_peak and m.any() and _n_ev <= 2:
                seg = np.where(m, y[:n], np.nan)
                if np.isfinite(seg).any():
                    i = int(np.nanargmax(np.abs(seg)))
                    ax.annotate(f"{seg[i]:+.0f}", xy=(t_axis[i], seg[i]),
                                xytext=(0, 9 if seg[i] > 0 else -15),
                                textcoords="offset points", ha="center",
                                color=C_SACC, fontsize=9, fontweight="bold")
            if label_lat and np.isfinite(t_hon) and not _lat_done:
                # 多段扫视时每段都标会叠成一团，只标第一段的潜伏期
                ax.annotate(f"潜伏 {a - t_hon:.0f}ms", xy=(a, 0), xytext=(4, 12),
                            textcoords="offset points", ha="left",
                            color="#a8a8a8", fontsize=8,
                            bbox=dict(facecolor=BG, edgecolor="none",
                                      alpha=0.8, pad=1.0))
                _lat_done = True

    def no_corner(ax, msg="无眼角数据 → 该曲线不可用\n（需 -m mediapipe 或 -m locotrack）"):
        ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center",
                fontsize=8.5, color=C_SACC,
                bbox=dict(facecolor=BG, edgecolor=C_SACC, alpha=0.85, pad=4))

    # ══ 左列：共享时间轴的故事线 ══════════════════════════════════
    # ① 速度：头速（左轴）vs 眼速（右轴）
    # **必须双 y 轴**：头速与眼速量级差可达 3–10 倍（增益低或脉冲强时），
    # 共轴会把眼速压成贴零的直线，扫视尖峰完全看不见
    # （实测 RL_negative_p3_12：头速 844 °/s vs 眼速 249 °/s）。
    ax1 = fig.add_subplot(gs[0, 0])
    sty(ax1, "① 速度  头速（左轴）vs 眼速（右轴）")
    h_head = h_eye = None
    if s is not None:
        h_head, = ax1.plot(t_axis, np.asarray(s["vh"], float)[:len(t_axis)],
                           color=C_HEAD, lw=1.9, label="头速（左轴）", zorder=3)
        ax1.set_ylabel("头速 (°/s)", color=C_HEAD, fontsize=9)
        ax1.tick_params(axis="y", colors=C_HEAD)
        ax1.axhline(0, color="#888", lw=0.8, ls="--")
    if sv is not None:
        ax1b = ax1.twinx()
        h_eye, = ax1b.plot(t_axis, vd, color=C_EYE, lw=1.5, alpha=0.95,
                           label="眼速（右轴）", zorder=2)
        ax1b.set_ylabel("眼速 (°/s)", color=C_EYE, fontsize=9)
        ax1b.tick_params(axis="y", colors=C_EYE)
        ax1b.set_facecolor("none")
        for sp in ax1b.spines.values():
            sp.set_color(GRID)
        ax1b.axhline(0, color="#888", lw=0.8, ls="--")
        mark_events(ax1b, vd, label_peak=True, label_lat=True)
    else:
        no_corner(ax1)
        ax1.set_ylabel("速度 (°/s)", color=FG, fontsize=9)
    _hs = [h for h in (h_head, h_eye) if h is not None]
    if _hs:
        ax1.legend(handles=_hs, labels=[h.get_label() for h in _hs],
                   facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8.5,
                   loc="upper right")

    # ② 运动速度（px/s 三线，左轴）+ 扫视速度（°/s，右轴）
    # 与 ① 的分工：① 是**角度域**的头眼对比（deg/s，看增益关系与扫视潜伏期）；
    # ② 是**原始像素域**（px/s，看双眼是否共轭、头眼是否同步）
    #    + 扫视速度曲线（°/s，看扫视波形本身）。
    # ② 不重复标事件高亮——高亮与潜伏期标注留在 ①，避免两个面板各标一遍。
    ax_v = fig.add_subplot(gs[1, 0])
    sty(ax_v, "② 运动速度（px/s）+ 扫视速度（°/s，头视为静止）")
    _drew_v = False
    _canal_v = get_canal_of(clip_name)
    _side_v = "left" if str(_canal_v)[:1].upper() == "L" else "right"
    for _key, (_label, _color) in VELOCITY_STYLE.items():
        _P = tracks.get(_key)
        if _P is None:
            continue
        _r = _signed_velocity(_P, fps, smooth_win)
        if _r is None:
            continue
        _, _v, _, _ = _r
        _tt = np.arange(len(_v)) / float(fps or 1.0) * 1000.0
        ax_v.plot(_tt, _v, color=_color, lw=1.5,
                  label=f"{_label}（峰 {np.nanmax(np.abs(_v)):.0f}）")
        _drew_v = True
    if _drew_v:
        ax_v.axhline(0, color="#888", lw=0.8, ls="--")
        ax_v.set_ylabel("速度 (px/s)", color=FG, fontsize=9)
    else:
        ax_v.text(0.5, 0.5, "无速度数据", transform=ax_v.transAxes,
                  ha="center", va="center", color="#b9b9bd", fontsize=9)
        ax_v.set_ylabel("速度 (px/s)", color=FG, fontsize=9)
    h_sacc = None
    if sv is not None:
        ax_vb = ax_v.twinx()
        h_sacc, = ax_vb.plot(t_axis, vd, color=C_SACC, lw=1.8, zorder=4,
                             label=f"扫视速度（峰 {np.nanmax(np.abs(vd)):.0f} °/s）")
        ax_vb.set_ylabel("眼速 (°/s)", color=C_SACC, fontsize=9)
        ax_vb.tick_params(axis="y", colors=C_SACC)
        ax_vb.set_facecolor("none")
        for sp in ax_vb.spines.values():
            sp.set_color(GRID)
        ax_vb.axhline(0, color="#888", lw=0.8, ls="--")
    elif _drew_v:
        ax_v.text(0.5, 0.08, "无眼角数据 → 扫视速度不可用（需 -m mediapipe 或 -m locotrack）",
                  transform=ax_v.transAxes, ha="center", va="bottom",
                  fontsize=8.5, color=C_SACC,
                  bbox=dict(facecolor=BG, edgecolor=C_SACC, alpha=0.85, pad=4))
    # 图例：px 三线右上、扫视速度右下
    _h2, _l2 = ax_v.get_legend_handles_labels()
    if _h2:
        _lg2 = ax_v.legend(_h2, _l2, facecolor=BG, edgecolor=GRID, labelcolor=FG,
                           fontsize=8.5, loc="upper right")
        ax_v.add_artist(_lg2)
    if h_sacc is not None:
        ax_vb.legend([h_sacc], [h_sacc.get_label()], facecolor=BG, edgecolor=GRID,
                     labelcolor=FG, fontsize=8.5, loc="lower right")

    # ③ 位置：头角 vs 眼在眶内角（扫视在这里是台阶，最可靠的判据）
    ax3p = fig.add_subplot(gs[2, 0])
    sty(ax3p, "③ 位置  头角 vs 眼在眶内角（扫视 = 台阶）")
    if s is not None:
        ax3p.plot(np.asarray(s["t_ms"], float), s["th"] - s["th0"],
                  color=C_HEAD, lw=1.9, label="头角", zorder=3)
    if sv is not None:
        pos_plot = np.asarray(sv[2], float)[:len(t_axis)]
        ax3p.plot(t_axis, pos_plot, color=C_EYE, lw=1.3, alpha=0.9,
                  label="眼在眶内角", zorder=2)
        mark_events(ax3p, pos_plot)
        if np.isfinite(gain):
            ax3p.text(0.025, 0.88, f"增益 {gain:.2f}", transform=ax3p.transAxes,
                      ha="left", va="top", color="#d8d8d8", fontsize=10,
                      fontweight="bold",
                      bbox=dict(facecolor=BG, edgecolor="none",
                                alpha=0.75, pad=2.0))
    else:
        no_corner(ax3p)
    if s is not None or sv is not None:
        ax3p.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8.5,
                    loc="lower right")
    ax3p.set_ylabel("位置 (°)", color=FG, fontsize=9)

    # ④ 角度轨迹：几何口径的原始角度（未去基线），看头眼是否同相
    ax_th = fig.add_subplot(gs[3, 0])
    sty(ax_th, "④ 角度轨迹  θ_head vs θ_eye（几何口径，度）")
    if s is not None:
        _tm = np.asarray(s["t_ms"], float)
        ax_th.plot(_tm, s["th"] - s["th0"], color=C_HEAD, lw=1.9, label="θ_head")
        ax_th.plot(_tm, s["te"] - s["te0"], color=C_EYE, lw=1.6, label="θ_eye")
        ax_th.axhline(0, color="#888", lw=0.8, ls="--")
        if np.isfinite(t_hon):
            ax_th.axvline(t_hon, color="#9aa0a6", lw=1.0, ls=":", alpha=0.9)
        if np.isfinite(t_hend):
            ax_th.axvline(t_hend, color=C_HEAD, lw=1.0, ls="--", alpha=0.7)
        ax_th.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8.5,
                     loc="upper right")
    else:
        ax_th.text(0.5, 0.5, "无几何数据", transform=ax_th.transAxes,
                   ha="center", va="center", color="#b9b9bd", fontsize=9)
    ax_th.set_ylabel("角度 (°)", color=FG, fontsize=9)

    # ⑤ 眼动残差（几何口径）
    ax4 = fig.add_subplot(gs[4, 0])
    sty(ax4, "⑤ 眼动残差 θ_head−θ_eye（几何口径；凸起 = 代偿不足）")
    if s is not None:
        res = (s["th"] - s["th0"]) - (s["te"] - s["te0"])
        ax4.plot(np.asarray(s["t_ms"], float), res, color=C_RES, lw=1.8)
        ax4.axvline(0, color="#888", lw=1, ls="--")
        if np.isfinite(t_hon):
            ax4.axvline(t_hon, color="#9aa0a6", lw=1.0, ls=":", alpha=0.9)
        if np.isfinite(t_hend):
            ax4.axvline(t_hend, color=C_HEAD, lw=1.0, ls="--", alpha=0.8)
            ax4.text(t_hend, ax4.get_ylim()[1] * 0.97, " 头动结束", color=C_HEAD,
                     fontsize=8, va="top",
                     bbox=dict(facecolor=BG, edgecolor="none", alpha=0.8, pad=1.5))
        for e in events:
            if e.get("kind") in ("covert", "overt"):
                ax4.axvspan(e["start"], e["end"], color=C_SACC, alpha=0.28)
    ax4.set_xlabel("时间 (ms)", color=FG, fontsize=9)
    ax4.set_ylabel("残差 (°)", color=FG, fontsize=9)

    # ══ 右列：辅助证据 ════════════════════════════════════════════
    # ⑥ 轨迹叠加（占 2 行：人脸背景 + 三条轨迹）
    ax0 = fig.add_subplot(gs[0:2, 1])
    sty(ax0, f"⑥ 轨迹叠加（{method}；首帧背景，浅→深 = 早→晚）")
    ov = render_overlay(source, clip_name, tracks)
    if ov is not None:
        ax0.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB))
    ax0.set_xticks([]); ax0.set_yticks([])

    # ⑦ 增益回归
    ax5 = fig.add_subplot(gs[2, 1])
    sty(ax5, "⑦ 角度配对  θ_eye vs θ_head（斜率 = 增益）")
    if s is not None:
        w = (s["t_ms"] >= -50) & (s["t_ms"] <= 300)
        x = (s["th"][w] - s["th0"]); y = (s["te"][w] - s["te0"])
        gd = np.isfinite(x) & np.isfinite(y)
        ax5.scatter(x[gd], y[gd], s=9, c=C_EYE, alpha=0.55, edgecolors="none")
        if gd.sum() > 2 and np.isfinite(gain):
            lo = min(x[gd].min(), y[gd].min()); hi = max(x[gd].max(), y[gd].max())
            ax5.plot([lo, hi], [lo, hi], color="#888", lw=1.2, ls="--",
                     label="恒等 gain=1")
            ax5.plot([lo, hi], [gain * lo, gain * hi], color=C_HEAD, lw=2.0,
                     label=f"回归 gain={gain:.2f}")
            ax5.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8.5,
                       loc="upper left")
    ax5.set_xlabel("头动角 (°)", color=FG, fontsize=9)
    ax5.set_ylabel("眼动角 (°)", color=FG, fontsize=9)

    # ⑧ 质量：3D 头姿可用性 + 重投影误差
    ax_q = fig.add_subplot(gs[3, 1])
    sty(ax_q, "⑧ 质量  3D 头姿可用（绿）/ 重投影误差（红）")
    if s is not None:
        # 用阶梯线而不是填充：ok 恒为 1 时填充会占满整格、把误差线盖住
        _tmq = np.asarray(s["t_ms"], float)
        ax_q.step(_tmq, np.asarray(s["ok"], float), where="mid",
                  color=C_EYE, lw=1.2, alpha=0.9, label="pose 可用 (0/1)")
        _rn = np.asarray(s["rmse"], float)
        if np.isfinite(_rn).any():
            _rmax = float(np.nanmax(_rn))
            ax_q.plot(_tmq, _rn / (_rmax if _rmax > 0 else 1.0),
                      color=C_RES, lw=1.3, alpha=0.95, zorder=3,
                      label=f"重投影误差（归一，峰 {_rmax:.0f}px）")
        ax_q.set_ylim(-0.05, 1.12)
        ax_q.axvline(0, color="#888", lw=1, ls="--")
        if np.isfinite(t_hend):
            ax_q.axvline(t_hend, color=C_HEAD, lw=1.0, ls="--", alpha=0.6)
        ax_q.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8.5,
                    loc="upper right")
    else:
        ax_q.text(0.5, 0.5, "无几何数据", transform=ax_q.transAxes,
                  ha="center", va="center", color="#b9b9bd", fontsize=9)
    ax_q.set_ylabel("可用 / 误差(归一)", color=FG, fontsize=9)

    # ⑨ 扫视事件表
    ax6 = fig.add_subplot(gs[4, 1])
    sty(ax6, (f"⑨ 扫视事件（阈 {thr:.0f} °/s · 8–200 ms · 位移 ≥1°）"
              if np.isfinite(thr) else "⑨ 扫视事件"))
    ax6.set_xticks([]); ax6.set_yticks([])
    if events:
        rows = [("潜伏期", "时长", "幅度", "峰值", "类型")]
        for e in events:
            lat = (f"{e['start'] - t_hon:.0f}" if np.isfinite(t_hon) else "—")
            rows.append((lat, f"{e['dur']:.0f}", f"{e['amp']:+.1f}°",
                         f"{e['peak']:.0f}", e.get("kind", "n/a")))
        tab = ax6.table(cellText=rows[1:], colLabels=rows[0],
                        loc="upper center", cellLoc="center", colLoc="center",
                        bbox=[0.02, 0.05, 0.96, 0.82])
        tab.auto_set_font_size(False)
        tab.set_fontsize(9)
        tab.scale(1.0, 1.30)
        for (rw, _c), cell in tab.get_celld().items():
            cell.set_edgecolor(GRID)
            cell.set_facecolor("#1f232a" if rw % 2 else "#191c22")
            _k = rows[rw][-1] if rw and rw < len(rows) else ""
            cell.set_text_props(
                color=("#e0574a" if _k == "疑头动" else C_SACC) if rw else "#b9b9bd")
    else:
        ax6.text(0.5, 0.5, ("无眼角数据 → 无法判定" if sv is None else
                           f"未检出扫视（阈 {thr:.0f} °/s）"
                           if np.isfinite(thr) else "未检出扫视"),
                 transform=ax6.transAxes, ha="center", va="center",
                 color="#b9b9bd", fontsize=9.5)


    canal = get_canal_of(clip_name)
    head = (f"{clip_name}    {CANAL_CN.get(canal, canal)}"
            f"    [特征方法：{method}]")
    n_post = sum(1 for e in events if e.get("kind") in ("covert", "overt"))
    n_pre = sum(1 for e in events if e.get("kind") == "前脉冲")
    sacc_txt = (f"扫视 {sacc}（{n_post} 段"
                + (f" + 前脉冲 {n_pre} 段" if n_pre else "")
                + (f"，阈 {thr:.0f}°/s，起伏 ±{noise_obs:.0f}" if np.isfinite(noise) else "")
                + "）")
    hend_txt = (f"头动结束 {t_hend:.0f}ms   " if np.isfinite(t_hend) else "")
    rel, rel_why = clip_reliability(head_grade, r, eye_snr_tmp,
                                    _head_peak_min(canal))
    if s is not None:
        sub = (f"增益 {gain:.2f}（回归斜率, r={r:.2f}）    "
               f"脉冲 {head_grade}（峰 {head_peak:.0f} °/s，幅 {head_amp:.0f}°）   "
               f"质量 {q['grade']}（{q['reason']}）   {hend_txt}{sacc_txt}")
        sub2 = (f"可信度 {rel}（{rel_why}）"
                f"    [θ_eye 信号源：几何/MediaPipe，与 -m 所选方法无关]")
    else:
        sub = f"缺少几何数据：请先跑 extract_features.py -m mediapipe   {sacc_txt}"
        sub2 = f"可信度 {rel}（{rel_why}）"
    fig.suptitle(head, color=FG, fontsize=15, y=0.978, x=0.06, ha="left")
    fig.text(0.06, 0.951, sub, color="#b9b9bd", fontsize=10.5, ha="left")
    fig.text(0.06, 0.927, sub2, fontsize=10,
             color=(C_RES if rel == "poor" else (C_HEAD if rel == "fair" else "#7fbf9a")),
             ha="left")

    ok = False
    try:
        fig.savefig(save_path, facecolor=BG, dpi=105)
        ok = True
    except Exception as exc:                                  # noqa: BLE001
        log(f"  [警告] 诊断图写入失败: {exc}")
    plt.close(fig)
    # ── 汇总表用的数值（头动幅度/峰速、扫视峰速与段数）──────────
    eye_peak = eye_noise = eye_noise_obs = eye_snr = np.nan
    sacc_amp = sacc_peak = np.nan
    sacc_n = sum(1 for e in events if e.get("kind") in ("covert", "overt"))
    sacc_pre_n = sum(1 for e in events if e.get("kind") == "前脉冲")
    sacc_doubt_n = sum(1 for e in events if e.get("kind") == "疑头动")
    if sv is not None:
        _v = np.asarray(sv[1], float)
        if np.isfinite(_v).any():
            eye_peak = float(np.nanmax(np.abs(_v)))
            eye_noise = vel_noise_white(_v)
            eye_noise_obs = vel_noise_floor(_v)
            if np.isfinite(eye_noise) and eye_noise > 1e-6:
                eye_snr = eye_peak / eye_noise
    if events:
        amps = [abs(e["amp"]) for e in events if np.isfinite(e["amp"])]
        sacc_amp = float(np.max(amps)) if amps else np.nan
        sacc_peak = float(np.max([e["peak"] for e in events]))
    # ② 面板三条 px 速度线的峰值（图上直接标注的就是这三个数）
    px_peak = {}
    for _k in ("nose", "left", "right"):
        _P = tracks.get(_k)
        _r2 = _signed_velocity(_P, fps, smooth_win) if _P is not None else None
        px_peak[_k] = (float(np.nanmax(np.abs(_r2[1])))
                       if _r2 is not None and np.isfinite(_r2[1]).any() else np.nan)
    # ⑧ 面板的重投影误差
    rmse_med = (float(np.nanmedian(s["rmse"]))
                if s is not None and np.isfinite(s["rmse"]).any() else np.nan)
    rmse_peak = (float(np.nanmax(s["rmse"]))
                 if s is not None and np.isfinite(s["rmse"]).any() else np.nan)

    rel, rel_why = clip_reliability(head_grade, r, eye_snr,
                                    _head_peak_min(canal))

    return ok, {"clip_name": clip_name, "method": method,
                "canal": get_canal_of(clip_name),
                "gain": gain, "r": r, **q, "saccade": sacc,
                "head_amp_deg": head_amp, "head_peak_dps": head_peak,
                "head_end_ms": t_hend, "head_onset_ms": t_hon, "head_grade": head_grade,
                "reliability": rel, "reliability_reason": rel_why,
                "eye_peak_dps": eye_peak, "eye_noise_dps": eye_noise,
                "eye_noise_obs_dps": eye_noise_obs,
                "eye_snr": eye_snr, "sacc_thr_dps": thr,
                "sacc_n": sacc_n, "sacc_pre_n": sacc_pre_n,
                "sacc_doubt_n": sacc_doubt_n, "sacc_amp_deg": sacc_amp,
                "sacc_peak_dps": sacc_peak,
                "sacc_latency_ms": (min(e["start"] for e in events
                                        if e.get("kind") in ("covert", "overt")) - t_hon
                                    if any(e.get("kind") in ("covert", "overt")
                                           for e in events) and np.isfinite(t_hon)
                                    else np.nan),
                "nose_peak_pxps": px_peak["nose"],
                "left_peak_pxps": px_peak["left"],
                "right_peak_pxps": px_peak["right"],
                "reproj_rmse_med_px": rmse_med,
                "reproj_rmse_max_px": rmse_peak,
                "n_frames": int(len(s["th"])) if s is not None else 0,
                # 下划线开头：不进汇总表，由主流程单独写成事件明细 CSV
                "_events": [{"latency_ms": (e["start"] - t_hon
                                            if np.isfinite(t_hon) else np.nan),
                             "start_ms": e["start"], "end_ms": e["end"],
                             "dur_ms": e["dur"], "amp_deg": e["amp"],
                             "peak_dps": e["peak"], "kind": e.get("kind", "")}
                            for e in events]}


# ── 轨迹平滑 ──────────────────────────────────────────────────────
def smooth_track(seq, win):
    if win is None or win <= 1 or not seq:
        return seq
    n = len(seq)
    arr = np.full((n, 2), np.nan, dtype=float)
    for i, p in enumerate(seq):
        if is_valid_point(p):
            arr[i, 0], arr[i, 1] = float(p[0]), float(p[1])
    if not np.isfinite(arr).any():
        return seq
    sm = pd.DataFrame(arr).rolling(win, center=True, min_periods=1).mean().values
    return [[float(sm[i, 0]), float(sm[i, 1])] if is_valid_point(seq[i]) else seq[i]
            for i in range(n)]


def interpolate_sequence(seq):
    """把 None / 无效点线性插值补上（仅用于可视化）"""
    if not seq:
        return seq
    n = len(seq)
    arr = np.full((n, 2), np.nan)
    for i, p in enumerate(seq):
        if is_valid_point(p):
            arr[i, 0], arr[i, 1] = p[0], p[1]
    ok = np.isfinite(arr).all(axis=1)
    if not ok.any():
        return seq
    idx = np.arange(n)
    for c in (0, 1):
        arr[~ok, c] = np.interp(idx[~ok], idx[ok], arr[ok, c])
    return [[float(arr[i, 0]), float(arr[i, 1])] for i in range(n)]


def load_meta(features_dir):
    """读 _meta.csv（提取时写入）-> {clip: {fps, width, height, n_frames}}"""
    path = os.path.join(features_dir, "_meta.csv")
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        out[str(r["clip_name"])] = {
            "fps": float(r.get("fps", 0) or 0),
            "width": int(r.get("width", 0) or 0),
            "height": int(r.get("height", 0) or 0),
            "n_frames": int(r.get("n_frames", 0) or 0),
        }
    return out


# ── 主流程 ────────────────────────────────────────────────────────
def process(features_dir, method, products, out_root, clips=None, source="videos",
            scc_mode=False, sample_n=0, gif_frames=MAX_GIF_FRAMES,
            strip_format="auto", velocity_smooth=9, track_smooth=9, pkg_tag=None,
            patients=None):
    nose_data, leye_data, reye_data, quality_data, clip_meta = load_features(features_dir)
    if not nose_data or not leye_data or not reye_data:
        log(f"  [{method}] 特征不全，跳过（需要 head/left_eye/right_eye 三个 CSV）")
        return None

    src_dirs = SOURCE_DIRS.get(source, SOURCE_DIRS["videos"])
    meta_map = load_meta(features_dir)
    fps_fallback = load_fps_map() if source != "photos" else {}

    common = sorted(set(nose_data) & set(leye_data) & set(reye_data))
    if patients:
        want = {str(p) for p in patients}
        common = [c for c in common if patient_of(c) in want]
    if clips:
        want = {c.strip() for c in clips.split(",") if c.strip()}
        common = [c for c in common if c in want]
    if scc_mode:
        groups = defaultdict(list)
        for c in common:
            groups[get_scc_label(c)].append(c)
        picked = []
        for s in SCC_LIST:
            cs = groups.get(s, [])
            neg = [c for c in cs if "negative" in c.lower()][:1]
            pos = [c for c in cs if "positive" in c.lower()][:1]
            picked += neg + pos
        common = picked
    elif sample_n > 0:
        common = random.sample(common, min(sample_n, len(common)))

    if not common:
        log(f"  [{method}] 无匹配片段")
        return None

    stamp = run_package.timestamp()
    # 打包名：<时间戳>_<描述>。单方法时描述=数据源（photos/videos/combined）；
    # 一次跑多个方法时追加方法名，否则三个方法的目录名会完全一样、无法分辨。
    out = run_package.make_package(out_root, pkg_tag or source, when=stamp)
    dirs = {p: os.path.join(out, p) for p in products}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    log(f"\n[{method}] {len(common)} 个片段  产物 {sorted(products)} → {out}")
    cnt = dict.fromkeys(products, 0)
    diag_rows = []
    _t0 = time.time()
    _n_ok = 0
    for _i, clip in enumerate(common, 1):
        src = get_frame_source(*src_dirs, clip_name=clip)
        if src is None:
            log(f"  [{_i}/{len(common)}] {clip}: 找不到数据源，跳过")
            continue
        tracks = {
            "nose": interpolate_sequence(nose_data.get(clip, [])),
            "left": interpolate_sequence(leye_data.get(clip, [])),
            "right": interpolate_sequence(reye_data.get(clip, [])),
        }
        if not tracks["nose"] or any(len(v) == 0 for v in tracks.values()):
            src.close()
            continue
        if track_smooth and track_smooth > 1:
            tracks = {k: smooth_track(v, track_smooth) for k, v in tracks.items()}

        safe = clip.replace("/", "_").replace(" ", "_")
        try:
            if "strip" in products:
                if make_strip(src, clip, tracks,
                              os.path.join(dirs["strip"], f"{safe}_strip.jpg"),
                              fmt=strip_format):
                    cnt["strip"] += 1
            if "overlay" in products:
                if make_overlay(src, clip, tracks,
                                os.path.join(dirs["overlay"], f"{safe}_overlay.jpg")):
                    cnt["overlay"] += 1
            if "gif" in products:
                if make_gif(src, clip, tracks,
                            os.path.join(dirs["gif"], f"{safe}.gif"),
                            max_frames=gif_frames):
                    cnt["gif"] += 1
            if "velocity" in products:
                fps_v = (meta_map.get(clip, {}).get("fps")
                         or fps_fallback.get(clip)
                         or (PHOTO_FPS if source == "photos" else 190.0))
                if make_velocity_plot(clip, tracks,
                                      os.path.join(dirs["velocity"], f"{safe}_velocity.png"),
                                      fps=float(fps_v), smooth_win=velocity_smooth,
                                      geo=load_geometry(clip, source, method), source=source,
                                      method=method):
                    cnt["velocity"] += 1
            if "diagnostic" in products:
                fps_v = (meta_map.get(clip, {}).get("fps")
                         or fps_fallback.get(clip)
                         or (PHOTO_FPS if source == "photos" else 190.0))
                geo = load_geometry(clip, source, method)
                ok_d, diag_m = make_diagnostic(
                    src, clip, tracks,
                    os.path.join(dirs["diagnostic"], f"{safe}_diagnostic.png"),
                    fps=float(fps_v), geo=geo, src_tag=source, smooth_win=velocity_smooth,
                    method=method)
                if ok_d:
                    cnt["diagnostic"] += 1
                if diag_m.get("clip_name") is None:
                    diag_m["clip_name"] = clip
                diag_rows.append(diag_m)
        finally:
            src.close()

        # 逐片段进度：产物耗时长（gif/strip 要读全帧），没有这行就完全不知道跑到哪
        _n_ok += 1
        _el = time.time() - _t0
        _eta = _el / _i * (len(common) - _i)
        log(f"  [{_i}/{len(common)} {_i / len(common) * 100:.0f}%] {clip}  "
            f"已用 {_el:.0f}s  预计剩余 {_eta:.0f}s")

    log(f"\n  [{method}] 完成 —— " +
        "  ".join(f"{p}:{cnt[p]}" for p in products))

    # 诊断产物额外落两张表：逐片段汇总 + 逐扫视事件明细
    if diag_rows:
        # 事件明细：一段扫视一行，便于统计潜伏期分布 / 按类型筛选
        ev_rows = []
        for _r in diag_rows:
            for _e in _r.get("_events", []):
                ev_rows.append({"clip_name": _r.get("clip_name"),
                                "method": _r.get("method"),
                                "canal": _r.get("canal"), **_e})
        dfd = pd.DataFrame([{k: v for k, v in _r.items()
                             if not k.startswith("_")} for _r in diag_rows])
        dfd.to_csv(os.path.join(out, "diagnostic_summary.csv"),
                   index=False, encoding="utf-8-sig")
        if ev_rows:
            pd.DataFrame(ev_rows).to_csv(
                os.path.join(out, "diagnostic_events.csv"),
                index=False, encoding="utf-8-sig")
            log(f"      事件明细 → diagnostic_events.csv（{len(ev_rows)} 行）")
        g = dfd["gain"].dropna()
        if len(g):
            log(f"      诊断增益 中位 {g.median():.3f}  "
                f"IQR [{g.quantile(.25):.3f}, {g.quantile(.75):.3f}]  "
                f"（n={len(g)}）")
        log(f"      诊断汇总 → diagnostic_summary.csv")

    # ── info.txt：说明用了哪版特征、什么模式 ──────────────────────
    if scc_mode:
        mode_desc = "按 SCC 方向抽样（每方向正负各 1 个）"
    elif sample_n > 0:
        mode_desc = f"随机抽样 {sample_n} 个"
    elif clips:
        mode_desc = "指定片段"
    else:
        mode_desc = "全部样本"

    _feat_ver = "(本次未记录)"
    _man = _load_feature_manifest(features_dir)
    if _man:
        _feat_ver = (f"{_man.get('method', method)}  "
                     f"（提取于 {_man.get('time', '?')}，"
                     f"数据源 {_man.get('source', '?')}，"
                     f"{_man.get('n_clips', '?')} 个片段）")

    run_package.write_info(
        out,
        f"轨迹可视化 · {method}",
        params={
            "脚本": "visualize_features.py",
            "特征版本 --method": method,
            "特征目录": os.path.relpath(features_dir, ROOT),
            "数据源 --source": source,
            "病人筛选 -P": patients or "全部",
            "生成的产物 --products": sorted(products),
            "片段数": len(common),
            "处理模式": mode_desc,
            "轨迹平滑 --smooth": track_smooth,
            "速度平滑 --velocity-smooth": velocity_smooth,
            "GIF 帧数上限": gif_frames or "全部",
            "strip 格式": strip_format,
        },
        sections=[
            ("产物统计", {f"{p}": f"{cnt[p]} 个" for p in products}),
            ("片段选取", run_package.summarize_selection(common, mode_desc)),
            ("特征来源", [
                f"版本: {_feat_ver}",
                "说明: 本次可视化所用的特征文件（left_eye/right_eye/head 三 CSV）",
                "      与上面的「特征版本」一一对应；换特征版本结果会不同。",
            ]),
            ("产物说明", [
                "strip    : 全帧横向拼接，看整段走势",
                "overlay  : 轨迹叠加在首帧背景，看空间形状",
                "gif      : 动图，看动态过程",
                "velocity : 速度曲线（px/s，未归一化）",
                "diagnostic: 九联诊断图（全量版，含角度轨迹与质量面板）"
                " + 增益回归 + 质量）；增益为回归斜率口径，另出 diagnostic_summary.csv",
            ]),
        ],
        extra=[
            "图例: 鼻尖 = 该片段 SCC 方向色；病人左眼 = 绿色；病人右眼 = 红色（按病人自身视角，非图像方位）",
        ],
    )
    log(f"  输出: {out}")
    return out


def _load_feature_manifest(features_dir):
    """从特征打包目录的 info.txt 里粗略提取版本信息（存在才返回）。"""
    path = os.path.join(features_dir, "info.txt")
    if not os.path.exists(path):
        return None
    try:
        txt = open(path, encoding="utf-8").read()
    except OSError:
        return None
    info = {}
    for line in txt.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k == "方法 --method":
            info["method"] = v
        elif k == "数据源 --source":
            info["source"] = v
        elif k == "生成时间":
            info["time"] = v
        elif k == "片段数":
            info.setdefault("n_clips", v)
    return info or None


def list_method_dirs(source):
    """列出 results/features/<source>/ 下所有含完整 3 个 CSV 的方法目录。

    只认「方法名」目录（如 mediapipe/），**跳过** <时间戳>_<方法> 形式的打包快照，
    否则 --method all 会把每次运行的快照也当成一版特征重复处理。
    """
    base = os.path.join(FEATURES_BASE, source)
    out = []
    if not os.path.isdir(base):
        return out
    for d in sorted(glob.glob(os.path.join(base, "*"))):
        name = os.path.basename(d)
        if _PACKAGE_RE.match(name):          # 时间戳打包快照 → 跳过
            continue
        if os.path.isdir(d) and all(
                os.path.exists(os.path.join(d, f))
                for f in ("left_eye.csv", "right_eye.csv", "head.csv")):
            out.append((name, d))
    return out


def _pkg_tag(args, method, multi):
    """打包目录的描述部分：<数据源>[_<方法>][_p8p9]"""
    parts = [args.source]
    if multi:
        parts.append(method)
    pats = [p.strip().lstrip("pP") for p in args.patient.split(",") if p.strip()]
    if pats:
        parts.append("p" + "p".join(pats))
    return "_".join(parts)


def main():
    ap = argparse.ArgumentParser(
        description="轨迹可视化（读 data/features/<source>/<method>/ 的特征文件）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  python visualize_features.py -m mediapipe
  python visualize_features.py -m cotracker_online -p strip,velocity
  python visualize_features.py -m all -s photos -c Z_LA_negative__g148
  python visualize_features.py --features-dir data/features/videos/mediapipe
""")
    ap.add_argument("-m", "--method", default="all",
                    help="特征方法名；all = 该数据源下全部已提取的方法（默认 all）")
    ap.add_argument("-s", "--source", default="videos",
                    choices=["photos", "videos", "combined"],
                    help="数据源类型（默认 videos；combined=图片+视频一起）")
    ap.add_argument("-p", "--products", default="strip,overlay,gif,velocity",
                    help=f"产物，逗号分隔：{','.join(ALL_PRODUCTS)}")
    ap.add_argument("-c", "--clips", default="",
                    help="逗号分隔片段名（只处理这些）")
    ap.add_argument("-n", "--sample", type=int, default=0,
                    help="随机抽 N 个片段（0=全部）")
    ap.add_argument("--mode", choices=["all", "scc"], default="all",
                    help="scc=按半规管方向各取正负 1 个")
    ap.add_argument("-P", "--patient", default="",
                    help="按病人号筛选，逗号分隔（如 8,9 或 p8,p9）；空=全部")
    ap.add_argument("--features-dir", default=None,
                    help="直接指定特征目录（覆盖 --method/--source）")
    ap.add_argument("-o", "--out-dir", default=None, help="输出根目录")
    ap.add_argument("--gif-frames", type=int, default=MAX_GIF_FRAMES,
                    help="GIF 最多帧数（0=全部）")
    ap.add_argument("--strip-format", choices=["auto", "jpg", "png"], default="auto")
    ap.add_argument("--smooth", type=int, default=9,
                    help="轨迹平滑窗口，1=不平滑")
    ap.add_argument("--velocity-smooth", type=int, default=9,
                    help="速度曲线平滑窗口")
    args = ap.parse_args()

    products = tuple(p.strip() for p in args.products.split(",") if p.strip())
    bad = [p for p in products if p not in ALL_PRODUCTS]
    if bad:
        raise SystemExit(f"未知产物 {bad}，可选 {ALL_PRODUCTS}")

    patients = [p.strip().lstrip("pP") for p in args.patient.split(",") if p.strip()]
    if patients:
        log(f"病人筛选: {patients}")

    if args.features_dir:
        targets = [(os.path.basename(args.features_dir.rstrip("/\\")),
                    args.features_dir)]
    elif args.method == "all":
        targets = list_method_dirs(args.source)
        if not targets:
            log(f"  [警告] data/features/{args.source}/ 下没有已提取的特征")
    else:
        targets = [(args.method,
                    os.path.join(FEATURES_BASE, args.source, args.method))]

    out_root = args.out_dir or VISUAL_BASE
    log(f"数据源: {args.source}   特征根: {os.path.join(FEATURES_BASE, args.source)}")
    log(f"可视化输出: {out_root}")
    log(f"产物: {list(products)}")

    outs = []
    multi = len(targets) > 1
    for name, d in targets:
        if not os.path.isdir(d):
            log(f"  [{name}] 特征目录不存在: {d}")
            continue
        r = process(d, name, products, out_root, clips=args.clips,
                    source=args.source, scc_mode=(args.mode == "scc"),
                    sample_n=args.sample, gif_frames=max(0, args.gif_frames),
                    strip_format=args.strip_format,
                    velocity_smooth=max(1, args.velocity_smooth),
                    track_smooth=max(1, args.smooth),
                    pkg_tag=_pkg_tag(args, name, multi),
                    patients=patients or None)
        if r:
            outs.append(r)

    log("\n全部完成：")
    for o in outs:
        log(f"  {o}")
    log("\n图例: 鼻尖=SCC方向色  病人左眼=绿色  病人右眼=红色（病人视角，非图像视角）")


if __name__ == "__main__":
    main()
